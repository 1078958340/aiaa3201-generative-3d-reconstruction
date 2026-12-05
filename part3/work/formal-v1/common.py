"""Shared paths, artifact checks and checkpoint loading for formal Part 3 runs."""

import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = HERE if (HERE / "inputs.py").is_file() else HERE.parent / "dl3dv2-pilot"
if str(PILOT) not in sys.path:
    sys.path.append(str(PILOT))

from inputs import check_sha256, read_checkpoint, read_json, sha256, write_json


METRICS = ("psnr_db", "ssim", "lpips_vgg")


def check_run_id(run_id):
    if not re.fullmatch(r"[a-z0-9]+-formal-[a-z0-9-]+", run_id):
        raise ValueError(f"Invalid formal run ID: {run_id}")


def artifact(base, path):
    return {"path": path.relative_to(base).as_posix(), "sha256": sha256(path)}


def stage_artifact(stage, out, path):
    return {"path": f"{stage}/{path.relative_to(out).as_posix()}", "sha256": sha256(path)}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verified_artifact(base, record):
    path = base / record["path"]
    if not path.resolve().is_relative_to(base.resolve()):
        raise ValueError(f"Artifact points outside run: {path}")
    check_sha256(path, record["sha256"])
    return path


def checkpoint_for(run, train, model_round):
    config_path = train / "config.json"
    config = read_json(config_path)
    report = read_json(run / f"round{model_round}/report.json")
    cameras = run / "round0/cameras.json"
    check_sha256(cameras, config["cameras_sha256"])
    parent = None
    if model_round:
        prior_report = read_json(run / f"round{model_round - 1}/report.json")
        parent = verified_artifact(run, prior_report["checkpoint"])
    record = report["checkpoint"]
    expected = (
        run.name, config["scene"], f"round{model_round}/checkpoint.npz", model_round,
        config["cameras_sha256"], sha256(config_path), sha256(parent) if parent else None,
    )
    actual = (
        report["run_id"], report["scene"], record["path"], record["model_round"], record["cameras_sha256"],
        record["config_sha256"], record["parent_checkpoint_sha256"],
    )
    if actual != expected:
        raise ValueError(f"Checkpoint lineage disagrees: {actual}")
    path = verified_artifact(run, record)
    return read_checkpoint(path, record, config), record


def safe_value(value):
    return str(value) if value in (float("inf"), -float("inf")) else value


def score_difference(a, b):
    return 0.0 if a == b else abs(a - b)
