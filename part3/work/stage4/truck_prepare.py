"""Freeze the Truck split and estimate sparse cameras and points on the local CPU."""

import argparse
import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
FORMAL = HERE.parent / "formal-v1"
sys.path.insert(0, str(FORMAL))
from common import check_sha256, read_json, sha256, write_json
from truck_source import AUTHOR_URL, MIRROR_URL

TRUCK_ROOT = "tandt/truck/"
PROTOCOL_PATH = HERE / "protocol-stage4.json"


def image_names(archive, count):
    expected = [f"{i:06d}.jpg" for i in range(1, count + 1)]
    actual = sorted(entry.removeprefix(TRUCK_ROOT + "images/") for entry in archive.namelist()
                    if entry.startswith(TRUCK_ROOT + "images/") and entry.endswith(".jpg"))
    if actual != expected:
        raise ValueError("The released Truck frame list has changed")
    return actual


def read_frame(archive, name, size, source_size=None):
    with Image.open(io.BytesIO(archive.read(TRUCK_ROOT + "images/" + name))) as image:
        original = list(image.size)
        if source_size is not None and original != source_size:
            raise ValueError(f"Unexpected original size for {name}: {original}")
        return image.convert("RGB").resize(tuple(size), Image.Resampling.LANCZOS), original


def score_overlap(left, right):
    keys_left, descriptors_left = left
    keys_right, descriptors_right = right
    if descriptors_left is None or descriptors_right is None or min(len(descriptors_left), len(descriptors_right)) < 2:
        return 0, 0

    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def ratio_matches(source, target):
        return {a.queryIdx: a.trainIdx for a, b in matcher.knnMatch(source, target, k=2)
                if a.distance < 0.75 * b.distance}

    forward = ratio_matches(descriptors_left, descriptors_right)
    reverse = ratio_matches(descriptors_right, descriptors_left)
    mutual = [(a, b) for a, b in forward.items() if reverse.get(b) == a]
    if len(mutual) < 8:
        return len(mutual), 0
    a = np.float32([keys_left[i].pt for i, _ in mutual])
    b = np.float32([keys_right[i].pt for _, i in mutual])
    _, mask = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 1.5, 0.999)
    return len(mutual), int(mask.sum()) if mask is not None else 0


def choose_sparse(archive, source, eligible, spec):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    sift = cv2.SIFT_create()
    features, overlaps, candidates = {}, {}, []
    indices = sorted(source.index(name) for name in eligible)
    with Image.open(io.BytesIO(archive.read(TRUCK_ROOT + "images/" + eligible[0]))) as image:
        source_size = list(image.size)

    for count in spec["anchor_candidates"]:
        chosen = [source[min(indices, key=lambda i: (abs(i - target), i))]
                  for target in np.linspace(indices[0], indices[-1], count)]
        if len(set(chosen)) != count:
            raise ValueError("Uniform sampling selected a repeated training frame")
        for name in chosen:
            if name not in features:
                image, _ = read_frame(archive, name, spec["size"], source_size)
                features[name] = sift.detectAndCompute(np.asarray(image.convert("L")), None)

        pairs = []
        for left, right in zip(chosen, chosen[1:]):
            key = (left, right)
            if key not in overlaps:
                overlaps[key] = score_overlap(features[left], features[right])
            mutual, inliers = overlaps[key]
            pairs.append({"left": left, "right": right, "mutual_matches": mutual, "inliers": inliers})
        weakest = min(pair["inliers"] for pair in pairs)
        supported = sum(pair["inliers"] >= spec["min_adjacent_sift_inliers"] for pair in pairs)
        fraction = supported / len(pairs)
        candidates.append({"count": count, "images": chosen, "pairs": pairs, "min_inliers": weakest,
                           "supported_fraction": fraction})
        print(f"TRUCK_SAMPLE n={count} min_inliers={weakest} supported={supported}/{len(pairs)}", flush=True)
        for pair in pairs:
            if pair["inliers"] < spec["min_adjacent_sift_inliers"]:
                print(f"TRUCK_SAMPLE_GAP {pair['left']} {pair['right']} inliers={pair['inliers']}", flush=True)
        if fraction >= spec["min_adjacent_supported_fraction"]:
            return chosen, pairs, candidates, source_size
    raise ValueError("No sparse sampling candidate meets the training-only adjacent overlap requirement")


def freeze(archive_path, target):
    protocol = read_json(PROTOCOL_PATH)
    spec = protocol["truck"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        existing = read_json(target / "split.json")
        check_sha256(archive_path, existing["source_sha256"])
        check_sha256(PROTOCOL_PATH, existing["protocol_sha256"])
        for name, expected in existing["sparse_images_sha256"].items():
            check_sha256(target / "images" / name, expected)
        print(f"TRUCK_SPLIT_OK existing {target}")
        return

    with ZipFile(archive_path) as archive, TemporaryDirectory(prefix=".freeze-", dir=target.parent) as directory:
        work = Path(directory) / "frozen"
        (work / "images").mkdir(parents=True)
        (work / "sfm-images").mkdir()
        source = image_names(archive, spec["image_count"])
        test = source[spec["test_offset"]::spec["test_stride"]]
        excluded = set(test)
        train = [name for name in source if name not in excluded]
        sparse, pairs, candidates, source_size = choose_sparse(archive, source, train, spec)
        images, native = {}, {}
        for name in sparse:
            image, _ = read_frame(archive, name, spec["size"], source_size)
            path = work / "images" / Path(name).with_suffix(".png").name
            image.save(path, compress_level=3)
            images[path.name] = sha256(path)
            native_path = work / "sfm-images" / name
            native_path.write_bytes(archive.read(TRUCK_ROOT + "images/" + name))
            native[name] = sha256(native_path)
        for kind, names in (("train", train), ("test", test), ("sparse", sparse)):
            (work / f"{kind}.txt").write_text("".join(f"{name}\n" for name in names), encoding="ascii")
        report = {
            "run_id": spec["run_id"], "source": AUTHOR_URL, "download_mirror": MIRROR_URL,
            "source_sha256": sha256(archive_path), "protocol_sha256": sha256(PROTOCOL_PATH),
            "source_size": source_size, "size": spec["size"], "resize": "Pillow RGB Lanczos",
            "test": test, "train": train, "sparse": sparse, "sparse_images_sha256": images, "sfm_images_sha256": native,
            "candidate_sampling": candidates, "selected_pairs": pairs,
            "opencv_version": cv2.__version__, "sift_seed": 0, "sift_ratio": 0.75,
            "fundamental_ransac_threshold_pixels": 1.5, "fundamental_ransac_confidence": 0.999,
            "sampling": "Uniform source-index targets including first and last eligible train image; nearest eligible image, earlier on ties.",
        }
        write_json(work / "split.json", report)
        work.rename(target)
    print(f"TRUCK_SPLIT_OK train={len(train)} sparse={len(sparse)} test={len(test)} "
          f"size={spec['size']} source_size={source_size} sha256={sha256(target / 'split.json')}", flush=True)


def sfm(frozen, target):
    import pycolmap

    spec = read_json(PROTOCOL_PATH)["truck"]
    if pycolmap.__version__ != spec["colmap_version"] or pycolmap.has_cuda:
        raise ValueError("The frozen Truck workflow uses the CPU PyCOLMAP 3.13.0 wheel")
    split_path = frozen / "split.json"
    split = read_json(split_path)
    check_sha256(PROTOCOL_PATH, split["protocol_sha256"])
    images = frozen / "sfm-images"
    test_names = set(split["test"])
    train_names = list(split["sfm_images_sha256"])
    if set(train_names) & test_names or set(train_names) != {p.name for p in images.iterdir()}:
        raise ValueError("The COLMAP image directory disagrees with the training-only manifest")
    for name, expected in split["sfm_images_sha256"].items():
        check_sha256(images / name, expected)
    if target.exists():
        check_sha256(split_path, read_json(target / "report.json")["split_sha256"])
        print(f"TRUCK_SFM_OK existing {target}")
        return

    pycolmap.set_random_seed(spec["colmap_seed"])
    threads = spec["colmap_threads"]
    extractor = pycolmap.FeatureExtractionOptions(num_threads=threads, use_gpu=False)
    matcher = pycolmap.FeatureMatchingOptions(num_threads=threads, use_gpu=False, guided_matching=True)
    mapper = pycolmap.IncrementalPipelineOptions(
        num_threads=threads, random_seed=spec["colmap_seed"], ba_use_gpu=False,
        ba_refine_focal_length=True, ba_refine_principal_point=False, ba_refine_extra_params=False,
    )
    mapper.mapper.abs_pose_min_num_inliers = 20
    mapper.mapper.abs_pose_min_inlier_ratio = 0.2
    with TemporaryDirectory(prefix=".sfm-", dir=target.parent) as directory:
        work = Path(directory) / "sfm"
        components = work / "components"
        components.mkdir(parents=True)
        database = str(work / "database.db")
        started = perf_counter()
        pycolmap.extract_features(database, str(images), image_names=train_names,
                                 camera_mode=pycolmap.CameraMode.SINGLE, camera_model="PINHOLE",
                                 extraction_options=extractor, device=pycolmap.Device.cpu)
        extraction_seconds = perf_counter() - started
        matching_started = perf_counter()
        pycolmap.match_exhaustive(database, matching_options=matcher, device=pycolmap.Device.cpu)
        matching_seconds = perf_counter() - matching_started
        mapping_started = perf_counter()
        models = pycolmap.incremental_mapping(database, str(images), str(components), mapper)
        mapping_seconds = perf_counter() - mapping_started
        if not models:
            raise RuntimeError("COLMAP found no sparse reconstruction")
        index, model = max(models.items(), key=lambda pair: (pair[1].num_reg_images(), pair[1].num_points3D(), -pair[0]))
        registered = sorted(image.name for image in model.images.values() if image.has_pose)
        missing = sorted(set(train_names) - set(registered))
        print(f"TRUCK_SFM_COVERAGE {len(registered)}/{len(train_names)} points={model.num_points3D()} "
              f"missing={','.join(missing)}", flush=True)
        slots = [int(Path(name).stem) for name in [train_names[0], *registered, train_names[-1]]]
        max_gap = max(right - left for left, right in zip(slots, slots[1:]))
        coverage = len(registered) / len(train_names)
        if (set(registered) - set(train_names) or coverage < spec["min_colmap_registration_fraction"] or
            max_gap > spec["max_unregistered_gap_source_frames"] or model.num_points3D() < spec["min_colmap_points"]):
            raise RuntimeError(f"Truck SfM coverage is below the frozen criterion: {coverage:.3f}, max gap {max_gap}")
        if model.num_cameras() != 1:
            raise RuntimeError("Expected one shared camera estimated from the sparse training images")
        output_model = work / "model"
        output_model.mkdir()
        model.write(str(output_model))
        model_files = {p.name: sha256(p) for p in sorted(output_model.glob("*.bin"))}
        report = {
            "status": "passed", "split_sha256": sha256(split_path), "pycolmap": pycolmap.__version__,
            "seconds": perf_counter() - started,
            "phase_seconds": {"extraction": extraction_seconds, "matching": matching_seconds, "mapping": mapping_seconds},
            "model_id": index, "component_counts": {i: m.num_reg_images() for i, m in models.items()},
            "registered": registered, "missing": missing, "registration_fraction": coverage,
            "max_gap_source_frames": max_gap, "points": model.num_points3D(), "model_sha256": model_files,
            "camera_model": "PINHOLE", "camera_mode": "SINGLE", "sift": extractor.todict(),
            "matching": matcher.todict(), "mapper": mapper.todict(), "seed": spec["colmap_seed"],
        }
        write_json(work / "report.json", json.loads(json.dumps(report, default=str)))
        work.rename(target)
    print(f"TRUCK_SFM_OK anchors={len(registered)} points={report['points']} seconds={report['seconds']:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "sfm"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.source, args.destination)
    else:
        sfm(args.source, args.destination)


if __name__ == "__main__":
    main()
