"""Prepare a training-only bundle and its separate Part 2 evaluation inputs."""

import argparse
import csv
import re
import shutil
import sys
import tarfile
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from common import HERE, METRICS, PILOT, artifact, check_run_id, check_sha256, read_json, sha256, write_json
from inputs import check_projection, load_cameras, open_image, parameter_hash, read_colmap, read_gaussians


PROJECT = HERE.parents[2]
PART2 = PROJECT / "work/part2/part2-formal-v1"
MODEL_FILES = ("hierarchy.ply", "metadata.json", "sparse/0/cameras.bin", "sparse/0/images.bin")
RUNNER_FILES = ("common.py", "run.sh", "round0.py", "training.py", "evaluate.py", "cuda_budget.py", "setup-eval.sh")

sys.path.insert(0, str(PART2))
from evaluate_dl3dv import align_run, load_reference, load_waymo_reference, to_model_camera


def frame_number(name):
    return int(re.fullmatch(r"(?:frame_)?(\d{5,6})\.png", name).group(1))


def copy_into(source, base, relative):
    destination = base / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def score_overlap(left, right):
    keys_left, desc_left = left
    keys_right, desc_right = right
    if desc_left is None or desc_right is None or min(len(desc_left), len(desc_right)) < 2:
        return 0, 0

    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def ratio_matches(source, target):
        return {a.queryIdx: a.trainIdx for a, b in matcher.knnMatch(source, target, k=2)
                if a.distance < 0.75 * b.distance}

    forward = ratio_matches(desc_left, desc_right)
    reverse = ratio_matches(desc_right, desc_left)
    mutual = [(a, b) for a, b in forward.items() if reverse.get(b) == a]
    if len(mutual) < 8:
        return len(mutual), 0
    a = np.float32([keys_left[i].pt for i, _ in mutual])
    b = np.float32([keys_right[i].pt for _, i in mutual])
    _, inlier_mask = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 1.5, 0.999)
    return len(mutual), int(inlier_mask.sum()) if inlier_mask is not None else 0


def plan_views(config, metadata, colmap, means, training_path):
    names = list(config["training_images_sha256"])
    selection = config["view_selection"]
    cv2.setRNGSeed(0)
    sift = cv2.SIFT_create()
    features = {}
    for name in names:
        image = open_image(training_path / name, config["size"])
        features[name] = sift.detectAndCompute(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY), None)

    anchors, visible, candidates = {}, {}, []
    for left, right in zip(names, names[1:]):
        pair = {"anchors": [left, right], "fraction": selection["fraction"], "reference": left}
        cameras, camera = load_cameras(metadata, colmap, {**config, "virtual": pair})
        if not anchors:
            anchors = {name: cameras[name] for name in names}
            visible = {name: check_projection(cam, means, config) for name, cam in anchors.items()}

        shared_count = np.intersect1d(visible[left], visible[right], assume_unique=True).size
        fraction_shared = shared_count / min(visible[left].size, visible[right].size)
        mutual, inliers = score_overlap(features[left], features[right])
        try:
            check_projection(camera, means, config)
        except ValueError:
            camera["projected_centers"] = {"inside_image": 0}

        camera.update({
            "frame_gap": frame_number(right) - frame_number(left),
            "shared_frustum_centers": shared_count,
            "shared_fraction_of_smaller_frustum": fraction_shared,
            "sift_mutual_matches": mutual,
            "sift_fundamental_inliers": inliers,
            "supported": inliers >= selection["min_sift_fundamental_inliers"]
                         and fraction_shared >= selection["min_anchor_frustum_overlap"],
        })
        candidates.append(camera)

    remaining = [cam for cam in candidates if cam["projected_centers"]["inside_image"]]
    count = selection["views_per_round"]
    if len(remaining) < count:
        raise ValueError(f"{config['scene']}: too few midpoint cameras project the initialized model")
    chosen = []

    def midpoint(cam):
        return sum(frame_number(name) for name in cam["anchors"]) / 2

    def priority(cam):
        separation = min((abs(midpoint(cam) - midpoint(other)) for other in chosen), default=0)
        return not cam["supported"], -cam["frame_gap"], -separation, -cam["sift_fundamental_inliers"], cam["anchors"]

    for _ in range(count):
        camera = min(remaining, key=priority)
        chosen.append(camera)
        remaining.remove(camera)
    return {
        "convention": "world-to-camera in model coordinates, x right, y down, z forward",
        "scene": config["scene"], "part2_run": config["part2_run"], "size": config["size"],
        "selection": selection, "sift": {"opencv": cv2.__version__, "seed": 0, "ratio": 0.75,
                                         "ransac_threshold_pixels": 1.5, "ransac_confidence": 0.999},
        "estimated_training": anchors,
        "candidate_midpoints": candidates,
        "targets": {f"v{i:02d}": camera for i, camera in enumerate(chosen, 1)},
    }


def load_training(scene, sparse, protocol, spec):
    plan_path = PART2 / "input_plan.json"
    plan_hash = protocol["input_plan_sha256"]
    check_sha256(plan_path, plan_hash)
    check_sha256(sparse / "input_plan.json", plan_hash)
    plan = read_json(plan_path)["scenes"][scene]
    split = PROJECT / "splits/part1" / scene
    split_test = (split / "test.txt").read_text(encoding="utf-8").splitlines()
    split_train = set((split / "train.txt").read_text(encoding="utf-8").splitlines())

    metadata = read_json(sparse / "model/metadata.json")
    names = sorted((k["info"]["name"] for k in metadata["keyframes"]), key=frame_number)
    if (
        len(set(names)) != spec["anchor_count"] or not set(names) <= set(plan["sparse"]) & split_train
        or set(names) & set(split_test) or set(plan["full"]) & set(split_test)
        or len(set(split_test)) != spec["test_count"] or split_test != plan["test"]
        or plan["resolution"] != spec["size"]
    ):
        raise ValueError(f"{scene}: fixed input plan or camera allowlist disagrees")

    source = sparse / "model"
    check_sha256(source / "hierarchy.ply", spec["model_sha256"])
    hashes = {f"model/{name}": sha256(source / name) for name in MODEL_FILES}
    config = {
        "scene": scene, "part2_run": spec["part2_run"], "input_plan_sha256": plan_hash,
        "protocol_sha256": sha256(HERE / "protocol.json"), "size": spec["size"],
        "num_gaussians": spec["num_gaussians"], "sh_degree": protocol["sh_degree"],
        "training_images_sha256": {name: plan["image_sha256"][name] for name in names},
        "source_files_sha256": hashes, "view_selection": protocol["view_selection"],
        "raster": protocol["raster"], "difix": protocol["difix"], "training": protocol["training"],
        "budget": protocol["budget"], "num_neighbors_for_hierarchy": metadata["config"]["num_neighbors_for_hierarchy"],
    }
    train_images = PROJECT / "data/processed/part1" / scene / "train/images"
    for name, checksum in config["training_images_sha256"].items():
        check_sha256(train_images / name, checksum)

    arrays, counts = read_gaussians(source / "hierarchy.ply", config, config["num_neighbors_for_hierarchy"])
    colmap = read_colmap(source / "sparse/0", len(names))
    cameras = plan_views(config, metadata, colmap, arrays["means"], train_images)
    config["initial_parameter_sha256"] = parameter_hash(arrays, config)
    config["gaussians_per_saved_keyframe"] = dict(zip((k["info"]["name"] for k in metadata["keyframes"]),
                                                      counts, strict=True))
    return plan, config, train_images, cameras


def load_evaluation(scene, sparse, archived, plan, spec, protocol):
    alignment_path = archived / "alignment.json"
    check_sha256(alignment_path, spec["alignment_sha256"])
    reference = PROJECT / "data/reference/part1" / scene
    processed = PROJECT / "data/processed/part1" / scene
    baseline_summary = read_json(archived / "summary.json")
    aligned = read_json(alignment_path)
    if (
        aligned["scene"] != scene or aligned["test_count"] != spec["test_count"]
        or aligned["input_plan_sha256"] != protocol["input_plan_sha256"]
        or not aligned["runs"]["sparse"]["run"].endswith(f"/sparse/{spec['part2_run']}")
        or baseline_summary["lpips_vgg16_sha256"] != protocol["evaluation"]["vgg_sha256"]
    ):
        raise ValueError(f"{scene}: archived evaluation does not match the Sparse reconstruction")
    for name, digest in aligned["reference_sha256"].items():
        check_sha256((processed if name == "preprocessing.json" else reference) / name, digest)

    names = plan["test"]
    if scene == "Waymo-405841":
        reference_poses, intrinsics, _ = load_waymo_reference(reference, processed / "preprocessing.json",
                                                               spec["size"], plan["full"] + names)
    else:
        reference_poses, intrinsics = load_reference(reference, spec["size"])
    _, _, recalculated = align_run(sparse, scene, "sparse", plan, protocol["input_plan_sha256"], reference_poses)
    fixed = aligned["runs"]["sparse"]["model_to_reference"]
    for key, value in fixed.items():
        if not np.allclose(recalculated["model_to_reference"][key], value, atol=1e-9, rtol=1e-8):
            raise ValueError(f"{scene}: recomputed Sim(3) differs for {key}")
    similarity = (fixed["scale"], np.asarray(fixed["rotation"]), np.asarray(fixed["translation"]))
    evaluation_cameras = {
        name: np.linalg.inv(to_model_camera(reference_poses[name], similarity)).tolist() for name in names
    }
    csv_path = archived / "sparse-per-view.csv"
    with csv_path.open(encoding="utf-8", newline="") as stream:
        archived_scores = list(csv.DictReader(stream))
    if [row["image"] for row in archived_scores] != names or set(archived_scores[0]) != {"image", *METRICS}:
        raise ValueError("Archived per-view rows differ from the fixed test list or columns")

    eval_images = processed / "test/images"
    images, baseline = {}, {}
    for name in names:
        path = eval_images / name
        check_sha256(path, plan["image_sha256"][name])
        open_image(path, spec["size"])
        images[name] = plan["image_sha256"][name]
        baseline_image = archived / "sparse" / name
        open_image(baseline_image, spec["size"])
        baseline[name] = sha256(baseline_image)
    return {
        "scene": scene, "size": spec["size"], "part2_eval": spec["part2_eval"], "part2_run": spec["part2_run"],
        "plan_sha256": protocol["input_plan_sha256"], "alignment_sha256": spec["alignment_sha256"],
        "reference_sha256": aligned["reference_sha256"], "part2_eval_script_sha256": aligned["evaluation_script_sha256"],
        "model_to_reference": fixed, "intrinsics_i3dgs": intrinsics, "cameras_world_to_model_camera": evaluation_cameras,
        "test_images_sha256": images, "part2_render_sha256": baseline, "part2_scores_sha256": sha256(csv_path),
        "settings": protocol["evaluation"],
    }, eval_images


def pack(bundle, output):
    with tarfile.open(output, "w:gz", compresslevel=3) as tar:
        for path in sorted(bundle.rglob("*")):
            if path.is_file():
                tar.add(path, arcname=path.relative_to(bundle).as_posix(), recursive=False)


def manifest(bundle, files: Iterable[Path]):
    return "".join(f"{sha256(path)}  {path.relative_to(bundle).as_posix()}\n" for path in sorted(files))


def prepare_scene(scene, protocol, run_id, inspect):
    spec = protocol["scenes"][scene]
    check_run_id(run_id)
    archive = PROJECT / "runs/part2" / scene
    sparse = archive / "sparse" / spec["part2_run"]
    archived = archive / "eval" / spec["part2_eval"]
    plan, config, train_images, cameras = load_training(scene, sparse, protocol, spec)
    config["run_id"] = run_id
    for pair in cameras["candidate_midpoints"]:
        chosen = any(pair is selected for selected in cameras["targets"].values())
        print(f"{scene} {'SELECT' if chosen else '      '} {' '.join(pair['anchors'])} "
              f"gap={pair['frame_gap']} inliers={pair['sift_fundamental_inliers']} "
              f"overlap={pair['shared_fraction_of_smaller_frustum']:.3f} "
              f"midpoint_centers={pair['projected_centers']['inside_image']} supported={pair['supported']}")
    evaluate, eval_images = load_evaluation(scene, sparse, archived, plan, spec, protocol)
    if inspect:
        return

    run = PROJECT / "runs/part3" / run_id
    temporary_root = PROJECT / "tmp/part3"
    temporary_root.mkdir(parents=True, exist_ok=True)
    upload = temporary_root / f"{run_id}-inputs.tar.gz"
    run.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{run_id}-", dir=temporary_root) as scratch:
        bundle = Path(scratch) / "bundle"
        bundle.mkdir()
        for name in RUNNER_FILES:
            copy_into(HERE / name, bundle, name)
        for name in ("inputs.py", "pilot.py"):
            copy_into(PILOT / name, bundle, name)
        for name in config["source_files_sha256"]:
            copy_into(sparse / name, bundle / "train", name)
        for name in config["training_images_sha256"]:
            copy_into(train_images / name, bundle / "train", f"images/{name}")
        write_json(bundle / "train/cameras.json", cameras)
        config["cameras_sha256"] = sha256(bundle / "train/cameras.json")
        write_json(bundle / "train/config.json", config)
        for name in evaluate["test_images_sha256"]:
            copy_into(eval_images / name, bundle / "eval", f"images/{name}")
            copy_into(archived / "sparse" / name, bundle / "eval", f"part2-render/{name}")
        copy_into(archived / "sparse-per-view.csv", bundle / "eval", "part2-per-view.csv")
        write_json(bundle / "eval/config.json", evaluate)
        copy_into(HERE / "protocol.json", bundle, "protocol.json")
        files = [path for path in bundle.rglob("*") if path.is_file()]
        manifest_path = bundle / "SHA256SUMS"
        manifest_path.write_text(manifest(bundle, files), encoding="ascii", newline="\n")

        local = run / "local"
        local_manifest = local / "SHA256SUMS"
        if local_manifest.is_file() and sha256(local_manifest) != sha256(manifest_path):
            raise ValueError("Run ID already belongs to a different input bundle; pass --run-id for a new run")
        if not upload.is_file():
            output = Path(scratch) / upload.name
            pack(bundle, output)
            output.replace(upload)
        else:
            with tarfile.open(upload, "r:gz") as tar:
                if tar.extractfile("SHA256SUMS").read() != manifest_path.read_bytes():
                    raise ValueError(f"Existing upload belongs to different bundle contents: {upload}")
        for name in ("train/config.json", "train/cameras.json", "eval/config.json", "protocol.json", "SHA256SUMS"):
            copy_into(bundle / name, local, name)
        write_json(local / "prep.json", {
            "run_id": run_id, "scene": scene, "status": "passed",
            "input_bundle": artifact(PROJECT, upload),
            "training_anchors": len(config["training_images_sha256"]), "fixed_tests": len(evaluate["test_images_sha256"]),
        })
    checksum = upload.with_name(upload.name + ".sha256")
    checksum.write_text(f"{sha256(upload)}  {upload.name}\n", encoding="ascii", newline="\n")
    print(f"LOCAL_OK {run_id} gaussians={config['num_gaussians']} "
          f"anchors={spec['anchor_count']} test={spec['test_count']} bundle={upload}")


def main():
    protocol = read_json(HERE / "protocol.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=tuple(protocol["scenes"]))
    parser.add_argument("--run-id")
    parser.add_argument("--inspect", action="store_true", help="Check fixed inputs and print the selected cameras")
    args = parser.parse_args()
    prepare_scene(args.scene, protocol, args.run_id or protocol["scenes"][args.scene]["run_id"], args.inspect)


if __name__ == "__main__":
    main()
