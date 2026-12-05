"""Read the pinned i3dgs archive and its estimated training cameras."""

import hashlib
import json
import math
import re
import struct

import numpy as np
from PIL import Image


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, document):
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def check_sha256(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def open_image(path, size, mode="RGB"):
    with Image.open(path) as source:
        if source.format != "PNG" or source.mode != mode or source.size != tuple(size):
            raise ValueError(f"Expected {size} {mode} PNG: {path} ({source.size}, {source.mode})")
        return source.copy()


def parameter_shapes(config):
    n = config["num_gaussians"]
    bands = (config["sh_degree"] + 1) ** 2
    return {
        "means": (n, 3), "log_scales": (n, 3), "quats_wxyz": (n, 4),
        "opacity_logits": (n,), "sh0": (n, 1, 3), "shN": (n, bands - 1, 3),
    }


def check_parameters(arrays, config):
    shapes = parameter_shapes(config)
    if arrays.keys() != shapes.keys():
        raise ValueError(f"Unexpected Gaussian parameters: {list(arrays)}")
    for name, shape in shapes.items():
        array = arrays[name]
        if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError(f"Invalid {name}: expected finite float32 {shape}, got {array.dtype} {array.shape}")
    with np.errstate(over="ignore", under="ignore"):
        scales = np.exp(arrays["log_scales"])
    if not np.isfinite(scales).all() or scales.min() <= 0:
        raise ValueError("Activated scales must be finite and positive")
    norm = np.linalg.norm(arrays["quats_wxyz"], axis=1)
    if not np.isfinite(norm).all() or norm.min() <= 1e-8:
        raise ValueError("Quaternion norms must be finite and nonzero")


def parameter_hash(arrays, config):
    check_parameters(arrays, config)
    digest = hashlib.sha256()
    for name in parameter_shapes(config):
        digest.update(name.encode("ascii") + b"\0")
        digest.update(arrays[name].astype("<f4", copy=False).tobytes())
    return digest.hexdigest()


def read_gaussians(path, config, neighbors):
    n = config["num_gaussians"]
    rest = parameter_shapes(config)["shN"][1]
    dc_fields = [f"f_dc_{index}" for index in range(3)]
    rest_fields = [f"f_rest_{index}" for index in range(3 * rest)]
    scale_fields = [f"scale_{index}" for index in range(3)]
    rotation_fields = [f"rot_{index}" for index in range(4)]
    geometry = ["x", "y", "z"]
    children = [f"child_{index}" for index in range(neighbors)]
    hierarchy = ["kf_id", *children, "parent", "id_in_hierarchy"]
    expected = {name: "float" for name in geometry + dc_fields + rest_fields + ["opacity"] + scale_fields + rotation_fields}
    expected.update({name: "int32" for name in hierarchy})

    fields = {}
    with path.open("rb") as stream:
        if stream.readline().strip() != b"ply" or stream.readline().strip() != b"format binary_little_endian 1.0":
            raise ValueError(f"Unexpected PLY format: {path}")
        elements = []
        for raw in iter(stream.readline, b""):
            line = raw.decode("ascii").strip()
            if line == "end_header":
                break
            if line.startswith("comment "):
                continue
            if line.startswith("element "):
                elements.append(line)
                continue
            tag, kind, name = line.split()
            if tag != "property" or name in fields:
                raise ValueError(f"Unexpected PLY header line: {line}")
            fields[name] = kind
        else:
            raise ValueError(f"Missing PLY header terminator: {path}")
        if elements != [f"element vertex {n}"] or fields != expected:
            raise ValueError(f"Unexpected PLY vertex schema: {path}")
        types = {"float": "<f4", "int32": "<i4"}
        dtype = np.dtype([(name, types[kind]) for name, kind in fields.items()])
        if path.stat().st_size - stream.tell() != n * dtype.itemsize:
            raise ValueError(f"Unexpected PLY payload size: {path}")
        rows = np.fromfile(stream, dtype=dtype, count=n)

    if (rows["parent"] != -1).any() or any((rows[key] != -1).any() for key in children):
        raise ValueError("The pilot expects the flat hierarchy in run.fwuHtW")
    if not np.array_equal(rows["id_in_hierarchy"], np.arange(n)):
        raise ValueError("Unexpected hierarchy node IDs")
    counts = np.bincount(rows["kf_id"], minlength=len(config["training_images_sha256"]))
    if len(counts) != len(config["training_images_sha256"]) or not (counts > 0).all():
        raise ValueError("Unexpected keyframe IDs in the hierarchy")
    arrays = {
        "means": np.column_stack([rows[key] for key in geometry]),
        "log_scales": np.column_stack([rows[key] for key in scale_fields]),
        "quats_wxyz": np.column_stack([rows[key] for key in rotation_fields]),
        "opacity_logits": rows["opacity"].copy(),
        "sh0": np.column_stack([rows[key] for key in dc_fields]).reshape(n, 1, 3),
        # i3dgs hierarchy_io.py stores this archive as consecutive RGB triplets per SH coefficient.
        "shN": np.column_stack([rows[key] for key in rest_fields]).reshape(n, rest, 3),
    }
    check_parameters(arrays, config)
    return arrays, counts.tolist()


def read_colmap(folder, expected_count):
    cameras, images = {}, {}
    with (folder / "cameras.bin").open("rb") as stream:
        count, = struct.unpack("<Q", stream.read(8))
        if count != expected_count:
            raise ValueError(f"Unexpected COLMAP camera count: {count}")
        for _ in range(count):
            camera_id, model, width, height = struct.unpack("<iiQQ", stream.read(24))
            if model != 0 or camera_id in cameras:
                raise ValueError("Expected unique COLMAP SIMPLE_PINHOLE cameras")
            cameras[camera_id] = (width, height), struct.unpack("<3d", stream.read(24))
        if stream.read(1):
            raise ValueError("Unexpected extra bytes in cameras.bin")
    with (folder / "images.bin").open("rb") as stream:
        count, = struct.unpack("<Q", stream.read(8))
        if count != expected_count:
            raise ValueError(f"Unexpected COLMAP image count: {count}")
        for _ in range(count):
            image_id, *pose, camera_id = struct.unpack("<i7di", stream.read(64))
            name = bytearray()
            for char in iter(lambda: stream.read(1), b""):
                if char == b"\0":
                    break
                name += char
            else:
                raise ValueError("Unterminated COLMAP image name")
            name = name.decode("ascii")
            n_points, = struct.unpack("<Q", stream.read(8))
            if n_points or name in images or image_id != camera_id:
                raise ValueError(f"Unexpected COLMAP image record: {name}")
            images[name] = cameras[camera_id], np.asarray(pose)
        if stream.read(1):
            raise ValueError("Unexpected extra bytes in images.bin")
    return images


def rotation_from_quaternion(quat):
    w, x, y, z = quat
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
        [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
        [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
    ])


def slerp(left, right, fraction):
    dot = left @ right
    if dot < 0:
        right, dot = -right, -dot
    if dot > 0.9995:
        blended = (1 - fraction) * left + fraction * right
        return blended / np.linalg.norm(blended)
    angle = math.acos(np.clip(dot, -1, 1))
    return (math.sin((1 - fraction) * angle) * left + math.sin(fraction * angle) * right) / math.sin(angle)


def camera_record(pose, size, focal, cx, cy):
    inverse = np.linalg.inv(pose)
    return {
        "size": list(size),
        "world_to_camera": pose.tolist(),
        "camera_to_world": inverse.tolist(),
        "center_world": inverse[:3, 3].tolist(),
        "forward_world": inverse[:3, 2].tolist(),
        "K_i3dgs": [[focal, 0, cx], [0, focal, cy], [0, 0, 1]],
        # The i3dgs rasterizer samples integer pixel centers. gsplat samples at x+0.5, y+0.5.
        "K_gsplat": [[focal, 0, cx + 0.5], [0, focal, cy + 0.5], [0, 0, 1]],
    }


def load_cameras(metadata, colmap, config):
    size = tuple(config["size"])
    model = metadata["config"]
    if (model["width"], model["height"]) != size or model["sh_degree"] != config["sh_degree"]:
        raise ValueError("Archived resolution or SH degree does not match the config")
    expected = config["training_images_sha256"]
    if metadata["num keyframes"] != len(expected) or set(colmap) != set(expected):
        raise ValueError("The saved estimated camera sets do not match the training allowlist")

    cameras, quats = {}, {}
    for row in metadata["keyframes"]:
        name = row["info"]["name"]
        if name not in expected or name in cameras or row["info"]["is_test"]:
            raise ValueError(f"Unexpected training camera: {name}")
        pose = np.asarray(row["Rt"], dtype=np.float64)
        if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.array_equal(pose[3], [0, 0, 0, 1]):
            raise ValueError(f"Invalid homogeneous pose: {name}")
        rotation = pose[:3, :3]
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5) or np.linalg.det(rotation) <= 0:
            raise ValueError(f"Invalid rotation: {name}")

        (colmap_size, (focal, cx, cy)), colmap_pose = colmap[name]
        expected_k = [model["f"], (size[0] - 1) / 2, (size[1] - 1) / 2]
        if colmap_size != size or focal <= 0 or row["f"] != model["f"] or list((focal, cx, cy)) != expected_k:
            raise ValueError(f"Unexpected camera intrinsics: {name}")
        quat, translation = colmap_pose[:4], colmap_pose[4:]
        norm = np.linalg.norm(quat)
        if not math.isclose(norm, 1, abs_tol=1e-5):
            raise ValueError(f"Invalid COLMAP quaternion: {name}")
        quat = quat / norm
        reconstructed = np.column_stack([rotation_from_quaternion(quat), translation])
        error = float(np.abs(reconstructed - pose[:3]).max())
        if error > 1e-5:
            raise ValueError(f"Metadata and COLMAP world-to-camera poses disagree: {name} ({error:g})")
        quats[name] = quat * [1, -1, -1, -1]
        cameras[name] = camera_record(pose, size, focal, cx, cy)
        cameras[name]["colmap_world_to_camera_max_abs_error"] = error
    if set(cameras) != set(expected):
        raise ValueError("The metadata omits a required training camera")

    spec = config["virtual"]
    left, right = spec["anchors"]
    fraction = spec["fraction"]
    if left == right or not 0 < fraction < 1 or spec["reference"] not in (left, right):
        raise ValueError("The virtual camera requires two anchors, an interior fraction and a reference anchor")
    left_center = np.asarray(cameras[left]["center_world"])
    right_center = np.asarray(cameras[right]["center_world"])
    c2w = np.eye(4)
    c2w[:3, 3] = (1 - fraction) * left_center + fraction * right_center
    c2w[:3, :3] = rotation_from_quaternion(slerp(quats[left], quats[right], fraction))
    k = cameras[left]["K_i3dgs"]
    virtual = camera_record(np.linalg.inv(c2w), size, k[0][0], k[0][2], k[1][2])
    virtual.update(spec)
    virtual["interpolation"] = "camera-to-world center lerp and shortest-arc quaternion slerp"
    virtual["anchor_baseline_model_units"] = float(np.linalg.norm(right_center - left_center))
    virtual["anchor_angle_degrees"] = math.degrees(2 * math.acos(np.clip(abs(quats[left] @ quats[right]), 0, 1)))
    return cameras, virtual


def check_projection(camera, means, config):
    pose = np.asarray(camera["world_to_camera"])
    k = np.asarray(camera["K_gsplat"])
    view = means @ pose[:3, :3].T + pose[:3, 3]
    z = view[:, 2]
    front = (z > config["raster"]["near_plane"]) & (z < config["raster"]["far_plane"])
    indices = np.flatnonzero(front)
    uv = (view[indices] @ k.T)[:, :2] / z[indices, None]
    width, height = camera["size"]
    inside = ((uv >= 0) & (uv < [width, height])).all(axis=1)
    if not inside.any():
        raise ValueError("No Gaussian center projects into the camera image")
    camera["projected_centers"] = {
        "inside_clip_depth": int(front.sum()),
        "inside_image": int(inside.sum()),
        "median_in_frame_depth": float(np.median(z[indices[inside]])),
    }
    return indices[inside]


def inspect_bundle(root, config):
    for name, expected_hash in config["source_files_sha256"].items():
        check_sha256(root / name, expected_hash)
    for name, expected_hash in config["training_images_sha256"].items():
        if not re.fullmatch(r"frame_\d{5}\.png", name):
            raise ValueError(f"Unexpected training filename: {name}")
        path = root / "train" / name
        check_sha256(path, expected_hash)
        open_image(path, config["size"])

    model = root / "model"
    meta = read_json(model / "metadata.json")
    colmap = read_colmap(model / "sparse/0", len(config["training_images_sha256"]))
    cameras, virtual = load_cameras(meta, colmap, config)
    arrays, gaussian_counts = read_gaussians(model / "hierarchy.ply", config, meta["config"]["num_neighbors_for_hierarchy"])
    visible = {name: check_projection(cam, arrays["means"], config) for name, cam in cameras.items()}
    check_projection(virtual, arrays["means"], config)
    left, right = [visible[name] for name in virtual["anchors"]]
    shared = np.intersect1d(left, right).size
    virtual["anchor_frustum_overlap"] = {
        "shared_centers": shared,
        "fraction_of_smaller_frustum": shared / min(left.size, right.size),
    }
    document = {
        "scene": config["scene"],
        "part2_run": config["part2_run"],
        "convention": "OpenCV-style world-to-camera, x right, y down, z forward",
        "estimated_training": cameras,
        "virtual": virtual,
    }
    stats = {
        "total_nodes": config["num_gaussians"],
        "leaf_nodes": config["num_gaussians"],
        "gaussians_per_keyframe": dict(zip(cameras, gaussian_counts, strict=True)),
        "sh_degree": config["sh_degree"],
        "sh_layout": "coefficient-major RGB",
        "parameter_sha256": parameter_hash(arrays, config),
        "parameters": {
            name: {"shape": list(value.shape), "min": float(value.min()), "max": float(value.max())}
            for name, value in arrays.items()
        },
    }
    opacity = arrays["opacity_logits"].astype(np.float64)
    with np.errstate(over="ignore"):
        activated = 1 / (1 + np.exp(-opacity))
    stats["activation_ranges"] = {
        "exp_scale": [float(value) for value in (np.exp(arrays["log_scales"].min()), np.exp(arrays["log_scales"].max()))],
        "sigmoid_opacity": [float(activated.min()), float(activated.max())],
        "quaternion_l2_before_normalization": [float(value) for value in
                                               np.quantile(np.linalg.norm(arrays["quats_wxyz"], axis=1), [0, 1])],
    }
    return arrays, document, stats


def rgb_error(left, right):
    difference = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    mse = float(np.square(difference).mean())
    return {
        "mae_8bit": float(np.abs(difference).mean()),
        "psnr_db": 10 * math.log10(255 ** 2 / mse) if mse else None,
    }


def write_checkpoint(path, arrays, config, model_round, parent_sha, config_sha, cameras_sha):
    header = {
        "format": "part3.gsplat.npz.v1",
        "model_round": model_round,
        "parent_checkpoint_sha256": parent_sha,
        "config_sha256": config_sha,
        "cameras_sha256": cameras_sha,
        "parameter_sha256": parameter_hash(arrays, config),
    }
    np.savez(path, metadata=np.asarray(json.dumps(header)), **arrays)
    return {"path": f"round{model_round}/{path.name}", "sha256": sha256(path), **header}


def read_checkpoint(path, record, config):
    check_sha256(path, record["sha256"])
    with np.load(path, allow_pickle=False) as saved:
        expected_keys = {"metadata", *parameter_shapes(config)}
        if set(saved.files) != expected_keys:
            raise ValueError(f"Unexpected checkpoint contents: {path}")
        metadata = json.loads(saved["metadata"].item())
        arrays = {name: saved[name] for name in parameter_shapes(config)}
    expected = {key: value for key, value in record.items() if key not in ("path", "sha256")}
    if metadata != expected or metadata["format"] != "part3.gsplat.npz.v1":
        raise ValueError(f"Checkpoint metadata mismatch: {path}")
    if parameter_hash(arrays, config) != metadata["parameter_sha256"]:
        raise ValueError(f"Checkpoint parameter hash mismatch: {path}")
    return arrays
