"""Validate archived inputs locally and assemble the single-scene upload."""

import argparse
import re
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from inputs import check_sha256, inspect_bundle, open_image, read_json, sha256, write_json


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
FILES = ("config.json", "inputs.py", "pilot.py", "run.sh", "prepare.py", "verify.py", "README.md")


def check_fixed_plan(archive, config):
    plan_path = archive / "input_plan.json"
    check_sha256(plan_path, config["input_plan_sha256"])
    scene = config["scene"]
    plan = read_json(plan_path)["scenes"][scene]
    split = PROJECT / "splits/part1" / scene
    test = (split / "test.txt").read_text(encoding="utf-8").splitlines()
    train = set((split / "train.txt").read_text(encoding="utf-8").splitlines())
    if test != plan["test"] or plan["resolution"] != config["size"]:
        raise ValueError("The archive and fixed split disagree")
    hashes = config["training_images_sha256"]
    if not set(hashes) <= (train & set(plan["sparse"])) or set(hashes) & set(test):
        raise ValueError("An estimated camera is outside the fixed sparse training set")
    if hashes != {name: plan["image_sha256"][name] for name in hashes}:
        raise ValueError("Image hashes differ from the fixed plan")
    return len(test)


def measure_overlap(bundle, config):
    cv2.setRNGSeed(0)
    anchors = config["virtual"]["anchors"]
    sift = cv2.SIFT_create()
    features = []
    for name in anchors:
        image = open_image(bundle / "train" / name, config["size"])
        gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
        features.append(sift.detectAndCompute(gray, None))
    (keys_left, desc_left), (keys_right, desc_right) = features
    if desc_left is None or desc_right is None:
        raise ValueError("No SIFT descriptors in one of the two anchor images")
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    ratio, threshold = 0.75, 1.5

    def ratio_matches(source, target):
        return {
            first.queryIdx: first.trainIdx for first, second in matcher.knnMatch(source, target, k=2)
            if first.distance < ratio * second.distance
        }

    forward = ratio_matches(desc_left, desc_right)
    reverse = ratio_matches(desc_right, desc_left)
    mutual = [(left, right) for left, right in forward.items() if reverse.get(right) == left]
    if len(mutual) < 8:
        raise ValueError("Too few mutual SIFT matches to check anchor overlap")
    left_points = np.float32([keys_left[left].pt for left, _ in mutual])
    right_points = np.float32([keys_right[right].pt for _, right in mutual])
    _, mask = cv2.findFundamentalMat(left_points, right_points, cv2.FM_RANSAC, threshold, 0.999)
    inliers = int(mask.sum()) if mask is not None else 0
    if inliers < 8:
        raise ValueError("The selected training images do not have enough geometric matches")
    return {
        "anchors": anchors,
        "opencv_version": cv2.__version__,
        "sift_ratio": ratio,
        "ransac_threshold_pixels": threshold,
        "mutual_matches": len(mutual),
        "fundamental_matrix_inliers": inliers,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    args = parser.parse_args()
    if not re.fullmatch(r"dl3dv2-pilot-[A-Za-z0-9-]+", args.run_id):
        parser.error("Use a run ID beginning with dl3dv2-pilot-")

    config = read_json(HERE / "config.json")
    scene = config["scene"]
    archive = PROJECT / "runs/part2" / scene / "sparse" / config["part2_run"]
    test_count = check_fixed_plan(archive, config)
    training = PROJECT / "data/processed/part1" / scene / "train/images"
    local_run = PROJECT / "runs/part3" / args.run_id
    local_run.mkdir(parents=True, exist_ok=True)
    temp_root = PROJECT / "tmp/part3"
    temp_root.mkdir(parents=True, exist_ok=True)
    upload = temp_root / f"{args.run_id}-inputs.tar.gz"
    with TemporaryDirectory(prefix=f".{args.run_id}-", dir=temp_root) as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        for name in FILES:
            shutil.copyfile(HERE / name, bundle / name)
        for name in config["source_files_sha256"]:
            target = bundle / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(archive / name, target)
        (bundle / "train").mkdir()
        for name in config["training_images_sha256"]:
            shutil.copyfile(training / name, bundle / "train" / name)

        _, cameras, gaussians = inspect_bundle(bundle, config)
        overlap = measure_overlap(bundle, config)
        report = {
            "status": "passed",
            "run_id": args.run_id,
            "config_sha256": sha256(bundle / "config.json"),
            "plan_sha256": config["input_plan_sha256"],
            "training_images": list(cameras["estimated_training"]),
            "fixed_test_count": test_count,
            "source_files_sha256": config["source_files_sha256"],
            "training_images_sha256": config["training_images_sha256"],
            "cameras": cameras,
            "gaussians": gaussians,
            "anchor_image_overlap": overlap,
        }
        report_path = bundle / "local-inputs.json"
        write_json(report_path, report)
        staged_upload = Path(temporary) / upload.name
        with tarfile.open(staged_upload, "w:gz") as tar:
            for path in sorted(bundle.rglob("*")):
                if path.is_file():
                    tar.add(path, arcname=path.relative_to(bundle).as_posix(), recursive=False)
        staged_upload.replace(upload)
        report_path.replace(local_run / report_path.name)
    checksum = upload.with_name(upload.name + ".sha256")
    checksum.write_text(f"{sha256(upload)}  {upload.name}\n", encoding="ascii")
    print(f"LOCAL_OK gaussians={gaussians['leaf_nodes']} cameras={len(report['training_images'])} "
          f"overlap={overlap['fundamental_matrix_inliers']}/{overlap['mutual_matches']}")
    print(f"Upload: {upload}")
    print(f"Local validation: {local_run / 'local-inputs.json'}")


if __name__ == "__main__":
    main()
