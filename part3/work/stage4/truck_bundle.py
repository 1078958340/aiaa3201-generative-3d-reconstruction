"""Build independent GPU training and held-out evaluation inputs for Truck."""

import argparse
import hashlib
import io
import math
import shutil
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import pycolmap

from truck_prepare import FORMAL, PROTOCOL_PATH, TRUCK_ROOT, image_names, read_frame, score_overlap
from common import check_sha256, read_json, sha256, write_json
from inputs import check_projection, parameter_hash, rotation_from_quaternion, slerp

SOURCE_ID = "truck-colmap-sparse"
REFERENCE_ID = "truck-author-sfm"


def as_png(jpeg):
    return Path(jpeg).with_suffix(".png").name


def homogeneous(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, translation
    return matrix


def camera_record(c2w, size, intrinsics):
    fx, fy, cx, cy = intrinsics
    return {
        "size": size,
        "world_to_camera": np.linalg.inv(c2w).tolist(),
        "camera_to_world": c2w.tolist(),
        "center_world": c2w[:3, 3].tolist(),
        "forward_world": c2w[:3, 2].tolist(),
        "K_gsplat": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
        "K_i3dgs": [[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]],
    }


def midpoint_cameras(anchors, quats, means, intrinsics, split, config):
    visible = {name: check_projection(cam, means, config) for name, cam in anchors.items()}
    selection = config["view_selection"]
    fraction = selection["fraction"]
    candidates = []
    for pair in split["registered_pairs"]:
        left, right = as_png(pair["left"]), as_png(pair["right"])
        centre_left, centre_right = [np.asarray(anchors[name]["center_world"]) for name in (left, right)]
        center = (1 - fraction) * centre_left + fraction * centre_right
        rotation = rotation_from_quaternion(slerp(quats[left], quats[right], fraction))
        camera = camera_record(homogeneous(rotation, center), config["size"], intrinsics)
        shared = np.intersect1d(visible[left], visible[right], assume_unique=True).size
        overlap = shared / min(visible[left].size, visible[right].size)
        camera.update({
            "anchors": [left, right], "reference": left, "fraction": fraction,
            "interpolation": "camera-to-world center lerp and shortest-arc quaternion slerp",
            "frame_gap": int(Path(right).stem) - int(Path(left).stem),
            "shared_frustum_centers": shared, "shared_fraction_of_smaller_frustum": overlap,
            "sift_mutual_matches": pair["mutual_matches"], "sift_fundamental_inliers": pair["inliers"],
            "supported": overlap >= selection["min_anchor_frustum_overlap"]
                         and pair["inliers"] >= selection["min_sift_fundamental_inliers"],
        })
        try:
            check_projection(camera, means, config)
        except ValueError:
            camera["projected_centers"] = {"inside_image": 0}
        candidates.append(camera)

    remaining = [camera for camera in candidates if camera["projected_centers"]["inside_image"]]
    if len(remaining) < selection["views_per_round"]:
        raise ValueError("Too few Truck midpoints project the sparse point cloud")
    chosen = {}

    def frame_midpoint(camera):
        return sum(int(Path(name).stem) for name in camera["anchors"]) / 2

    def priority(camera):
        separation = min((abs(frame_midpoint(camera) - frame_midpoint(other))
                          for other in chosen.values()), default=0)
        return (not camera["supported"], -camera["frame_gap"], -separation,
                -camera["sift_fundamental_inliers"], camera["anchors"])

    for index in range(selection["views_per_round"]):
        selected = min(remaining, key=priority)
        chosen[f"v{index + 1:02d}"] = selected
        remaining.remove(selected)
    return {
        "scene": config["scene"], "part2_run": SOURCE_ID, "size": config["size"],
        "convention": "World-to-camera in normalized COLMAP coordinates, x right, y down, z forward",
        "selection": selection, "estimated_training": anchors, "candidate_midpoints": candidates, "targets": chosen,
    }


def training_seed(points, origin, scale, config, spec):
    means = np.ascontiguousarray((np.stack([p.xyz for p in points]) - origin) * scale, dtype=np.float32)
    colors = np.stack([p.color for p in points]).astype(np.float32) / 255
    if not np.isfinite(means).all():
        raise ValueError("Nonfinite COLMAP points")
    tree = cv2.flann_Index(means, {"algorithm": 1, "trees": 1})
    _, distances_squared = tree.knnSearch(means, 4, params={"checks": -1})
    sigma = np.sqrt(np.maximum(distances_squared[:, 1:].mean(axis=1), 0))
    sigma = sigma.clip(spec["initial_min_scale"], spec["initial_max_scale"])
    opacity = spec["initial_opacity"]
    count = len(points)
    quats = np.zeros((count, 4), dtype=np.float32)
    quats[:, 0] = 1
    return {
        "means": means, "log_scales": np.repeat(np.log(sigma)[:, None], 3, axis=1),
        "quats_wxyz": quats, "opacity_logits": np.full(count, math.log(opacity / (1 - opacity)), dtype=np.float32),
        "sh0": ((colors - 0.5) / 0.28209479177387814)[:, None],
        "shN": np.zeros((count, (config["sh_degree"] + 1)**2 - 1, 3), dtype=np.float32),
    }


def make_train(local, stage4, formal):
    split_file = local / "frozen/split.json"
    split = read_json(split_file)
    sfm = read_json(local / "sfm/report.json")
    check_sha256(split_file, sfm["split_sha256"])
    spec = stage4["truck"]
    for name, digest in sfm["model_sha256"].items():
        check_sha256(local / "sfm/model" / name, digest)
    model = pycolmap.Reconstruction(str(local / "sfm/model"))
    names = [as_png(name) for name in sfm["registered"]]
    registered = {as_png(image.name): image for image in model.images.values() if image.has_pose}
    if set(registered) != set(names) or not set(names) <= set(split["sparse_images_sha256"]):
        raise ValueError("COLMAP cameras differ from the frozen train-only list")
    pose = {name: registered[name].cam_from_world().inverse() for name in names}
    centers = np.stack([cam.translation for cam in pose.values()])
    origin = centers.mean(axis=0)
    scale = spec["normalized_camera_median_radius"] / np.median(np.linalg.norm(centers - origin, axis=1))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid normalization for the training camera positions")
    camera = next(iter(model.cameras.values()))
    if camera.model != pycolmap.CameraModelId.PINHOLE or [camera.width, camera.height] != split["source_size"]:
        raise ValueError("Estimated intrinsics do not match the frozen SfM resolution")
    sx, sy = spec["size"][0] / camera.width, spec["size"][1] / camera.height
    intrinsics = (camera.params * [sx, sy, sx, sy]).tolist()
    if min(intrinsics[:2]) <= 0 or not np.isfinite(intrinsics).all():
        raise ValueError("Invalid estimated Truck focal length")
    anchors = {name: camera_record(homogeneous(cam.rotation.matrix(), (cam.translation - origin) * scale),
                                   spec["size"], intrinsics) for name, cam in pose.items()}
    quats = {name: np.roll(cam.rotation.quat, 1) for name, cam in pose.items()}
    config = {
        **{name: formal[name] for name in ("sh_degree", "view_selection", "raster", "difix", "training", "budget")},
        "scene": "Truck", "part2_run": SOURCE_ID, "run_id": spec["run_id"],
        "size": spec["size"], "num_gaussians": model.num_points3D(),
        "input_plan_sha256": sha256(split_file), "formal_protocol_sha256": stage4["formal_protocol_sha256"],
        "stage4_protocol_sha256": sha256(PROTOCOL_PATH),
        "training_images_sha256": {name: split["sparse_images_sha256"][name] for name in names},
        "seed_source": {"sfm_model_sha256": sfm["model_sha256"], "sfm_report_sha256": sha256(local / "sfm/report.json"),
                        "colmap_world_origin": origin.tolist(), "scale_normalized_per_colmap": float(scale)},
        "warmup": {"steps": spec["warmup_steps"], "learning_rates": spec["warmup_lr"]},
    }
    config["training"] = {**config["training"], "allow_partial_cycle": True}
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    sift = cv2.SIFT_create()
    features = {name: sift.detectAndCompute(cv2.imread(str(local / "frozen/images" / name), cv2.IMREAD_GRAYSCALE), None)
                for name in names}
    pairs = []
    for left, right in zip(names, names[1:]):
        mutual, inliers = score_overlap(features[left], features[right])
        pairs.append({"left": Path(left).with_suffix(".jpg").name, "right": Path(right).with_suffix(".jpg").name,
                      "mutual_matches": mutual, "inliers": inliers})
    split["registered_pairs"] = pairs
    seed = training_seed([model.points3D[i] for i in sorted(model.points3D)], origin, scale, config, spec)
    cameras = midpoint_cameras(anchors, quats, seed["means"], intrinsics, split, config)
    if (local / "train").exists():
        raise FileExistsError(local / "train")
    with TemporaryDirectory(prefix=".truck-train-", dir=local) as directory:
        work = Path(directory) / "train"
        (work / "images").mkdir(parents=True)
        for name, digest in config["training_images_sha256"].items():
            source = local / "frozen/images" / name
            check_sha256(source, digest)
            shutil.copyfile(source, work / "images" / name)
        write_json(work / "cameras.json", cameras)
        np.savez_compressed(work / "seed.npz", **seed)
        config["seed_sha256"] = sha256(work / "seed.npz")
        config["initial_parameter_sha256"] = parameter_hash(seed, config)
        config["cameras_sha256"] = sha256(work / "cameras.json")
        write_json(work / "config.json", config)
        work.rename(local / "train")
    for name, cam in cameras["targets"].items():
        print(f"TRUCK_TARGET {name} anchors={','.join(cam['anchors'])} "
              f"overlap={cam['shared_fraction_of_smaller_frustum']:.3f} "
              f"inliers={cam['sift_fundamental_inliers']} supported={cam['supported']}")


def author_calibration(camera_bytes, poses_bytes, split):
    count, camera_id, model, width, height, fx, fy, cx, cy = struct.unpack("<QiiQQ4d", camera_bytes)
    if count != 1 or model != 1 or [(width + 1) // 2, (height + 1) // 2] != split["source_size"]:
        raise ValueError("Expected the released undistorted Truck PINHOLE camera and half-resolution JPEGs")
    sx, sy = split["size"][0] / width, split["size"][1] / height
    intrinsics = [fx * sx, fy * sy, cx * sx - 0.5, cy * sy - 0.5]
    stream = io.BytesIO(poses_bytes)
    image_count, = struct.unpack("<Q", stream.read(8))
    poses = {}
    for _ in range(image_count):
        _, *values, per_image_camera = struct.unpack("<i7di", stream.read(64))
        filename = bytearray()
        for char in iter(lambda: stream.read(1), b""):
            if char == b"\0":
                break
            filename.extend(char)
        else:
            raise ValueError("Unterminated reference camera filename")
        name = filename.decode("ascii")
        if per_image_camera != camera_id or name in poses:
            raise ValueError(f"Unexpected reference camera for {name}")
        xy_tracks, = struct.unpack("<Q", stream.read(8))
        stream.seek(xy_tracks * 24, io.SEEK_CUR)
        q = np.asarray(values[:4])
        if not np.isfinite(values).all() or not math.isclose(np.linalg.norm(q), 1, abs_tol=1e-6):
            raise ValueError(f"Invalid reference pose for {name}")
        poses[name] = np.linalg.inv(homogeneous(rotation_from_quaternion(q / np.linalg.norm(q)), values[4:]))
    if stream.tell() != len(poses_bytes) or set(poses) != set(split["train"]) | set(split["test"]):
        raise ValueError("The released Truck camera list changed")
    return intrinsics, poses


def make_eval(local, archive_path, formal):
    if (local / "eval").exists():
        raise FileExistsError(local / "eval")
    split_file = local / "frozen/split.json"
    split = read_json(split_file)
    check_sha256(archive_path, split["source_sha256"])
    cameras = read_json(local / "train/cameras.json")
    train = read_json(local / "train/config.json")
    check_sha256(local / "train/cameras.json", train["cameras_sha256"])
    sfm = read_json(local / "sfm/report.json")
    alignment_names = sfm["registered"]
    if list(cameras["estimated_training"]) != [as_png(name) for name in alignment_names]:
        raise ValueError("Truck evaluation alignment disagrees with the registered frozen training anchors")

    with ZipFile(archive_path) as archive, TemporaryDirectory(prefix=".truck-eval-", dir=local) as directory:
        work = Path(directory) / "eval"
        (work / "images").mkdir(parents=True)
        image_names(archive, len(split["train"]) + len(split["test"]))
        names = ["cameras.bin", "images.bin"]
        camera_data, image_data = [archive.read(TRUCK_ROOT + "sparse/0/" + name) for name in names]
        intrinsics, reference = author_calibration(camera_data, image_data, split)
        estimated = np.asarray([cameras["estimated_training"][as_png(n)]["center_world"] for n in alignment_names])
        published = np.stack([reference[n][:3, 3] for n in alignment_names])
        if np.linalg.matrix_rank(estimated - estimated.mean(axis=0)) < 2:
            raise ValueError("Truck training centers do not constrain a similarity")
        reference_radius = float(np.median(np.linalg.norm(published - published.mean(axis=0), axis=1)))
        threshold = 0.1 * reference_radius
        options = pycolmap.RANSACOptions(max_error=threshold, min_inlier_ratio=0.5, max_num_trials=10000,
                                         random_seed=0)
        robust = pycolmap.estimate_sim3d_robust(estimated, published, options)
        if robust is None:
            raise ValueError("Truck Sim(3) estimation failed on the registered training anchors")
        fitted = robust["tgt_from_src"]
        scale = float(np.asarray(fitted.scale).item())
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid Truck evaluation scale")
        rotation = fitted.rotation.matrix()
        translation = fitted.translation
        size = train["size"]
        aligned = estimated @ rotation.T * scale + translation
        errors = np.linalg.norm(aligned - published, axis=1)
        inliers = errors <= threshold
        if inliers.sum() != robust["num_inliers"] or inliers.sum() < len(alignment_names) / 2:
            raise ValueError("Truck robust evaluation fit has too few consistent training anchors")
        angles = []
        for name in alignment_names:
            predicted = rotation @ np.asarray(cameras["estimated_training"][as_png(name)]["camera_to_world"])[:3, :3]
            delta = predicted.T @ reference[name][:3, :3]
            angles.append(float(np.degrees(np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1)))))
        source_hashes = {name: hashlib.sha256(data).hexdigest()
                         for name, data in zip(names, [camera_data, image_data], strict=True)}
        alignment = {
            "method": "LO-RANSAC Sim(3), registered training camera centers only", "alignment_images": alignment_names,
            "threshold_reference_units": threshold, "reference_camera_median_radius": reference_radius,
            "robust_options": options.todict(),
            "inlier_images": [name for name, accepted in zip(alignment_names, inliers, strict=True) if accepted],
            "outlier_images": [name for name, accepted in zip(alignment_names, inliers, strict=True) if not accepted],
            "estimated_training_centers": estimated.tolist(), "reference_training_centers": published.tolist(),
            "model_to_reference": {"scale": scale, "rotation": rotation.tolist(), "translation": translation.tolist()},
            "reference_centers_rmse": float(np.sqrt(np.mean(errors**2))),
            "reference_centers_rmse_over_camera_radius": float(np.sqrt(np.mean(errors**2)) / reference_radius),
            "inlier_center_rmse": float(np.sqrt(np.mean(errors[inliers]**2))),
            "inlier_center_rmse_over_camera_radius": float(np.sqrt(np.mean(errors[inliers]**2)) / reference_radius),
            "reference_centers_residual_per_anchor": list(map(float, errors)),
            "orientation_error_per_anchor_degrees": angles,
            "reference_sha256": source_hashes, "split_sha256": sha256(split_file),
        }
        write_json(work / "alignment.json", alignment)
        hashes, test_poses = {}, {}
        for name in split["test"]:
            png = as_png(name)
            camera = reference[name]
            c2w = homogeneous(rotation.T @ camera[:3, :3], rotation.T @ (camera[:3, 3] - translation) / scale)
            test_poses[png] = np.linalg.inv(c2w).tolist()
            image, _ = read_frame(archive, name, size, split["source_size"])
            image.save(work / "images" / png, compress_level=3)
            hashes[png] = sha256(work / "images" / png)
        if set(hashes.values()) & set(train["training_images_sha256"].values()):
            raise ValueError("Duplicate pixels across the Truck train and test lists")
        write_json(work / "config.json", {
            "scene": "Truck", "size": size, "part2_run": SOURCE_ID, "part2_eval": REFERENCE_ID,
            "plan_sha256": sha256(split_file), "alignment_sha256": sha256(work / "alignment.json"),
            "reference_sha256": source_hashes, "intrinsics_i3dgs": intrinsics,
            "cameras_world_to_model_camera": test_poses, "test_images_sha256": hashes, "settings": formal["evaluation"],
        })
        work.rename(local / "eval")
    print(f"TRUCK_EVAL_INPUTS_OK test={len(hashes)} alignment_inliers={len(alignment['inlier_images'])}/"
          f"{len(alignment_names)} inlier_center_rmse={alignment['inlier_center_rmse']:.5f} "
          f"all_anchor_center_rmse={alignment['reference_centers_rmse']:.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "eval"))
    parser.add_argument("local", type=Path)
    parser.add_argument("archive", type=Path, nargs="?")
    args = parser.parse_args()
    protocol = read_json(PROTOCOL_PATH)
    check_sha256(FORMAL / "protocol.json", protocol["formal_protocol_sha256"])
    formal = read_json(FORMAL / "protocol.json")
    if args.stage == "train":
        make_train(args.local, protocol, formal)
    else:
        if args.archive is None:
            parser.error("eval requires the Truck source archive")
        make_eval(args.local, args.archive, formal)


if __name__ == "__main__":
    main()
