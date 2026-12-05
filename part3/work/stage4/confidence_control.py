"""Replay the two formal supervision images and estimate per-view confidence."""

import math
import shutil
from time import perf_counter

import gsplat
import numpy as np
import torch
from PIL import Image

from common import check_sha256, read_json, sha256, stage_artifact, verified_artifact, write_csv, write_json
from cuda_budget import finish_gpu, start_gpu
from inputs import open_image, read_checkpoint, rgb_error, write_checkpoint
from optimize_control import optimize_control
from pilot import cuda_parameters, parameter_changes, save_comparison
from training import Difix, resynthesize


def replay_with_right_reference(number, project, train, out, archived, cameras, config, policy):
    stage = f"round{number}"
    formal = read_json(archived / stage / "report.json")
    raw_parent = read_json(archived / f"round{number - 1}/report.json")["checkpoint"]
    if formal["input_checkpoint"] != raw_parent or list(formal["generation"]) != list(cameras["targets"]):
        raise ValueError("The archived fixed-weight generation has different inputs")
    restores = Difix(project, config["difix"], config["size"])
    images, weights, generation, comparisons, rows = {}, {}, {}, [], []
    for name, camera in cameras["targets"].items():
        left, right = camera["anchors"]
        fixed = formal["generation"][name]
        if fixed["anchors"] != [left, right] or fixed["reference_name"] != left or camera["reference"] != left:
            raise ValueError(f"{stage}/{name} does not have the archived earlier-anchor supervision")
        folder = out / "generated" / name
        folder.mkdir(parents=True)
        for filename in ("raw.png", "raw-alpha.png", "reference.png", "repaired.png"):
            source = verified_artifact(archived, fixed["artifacts"][filename])
            if source != archived / stage / "generated" / name / filename:
                raise ValueError("The archived generated image is outside the expected stage")
            shutil.copyfile(source, folder / filename)
        check_sha256(folder / "reference.png", config["training_images_sha256"][left])
        right_path = train / "images" / right
        check_sha256(right_path, config["training_images_sha256"][right])
        shutil.copyfile(right_path, folder / "right-reference.png")
        raw = open_image(folder / "raw.png", config["size"])
        earlier = open_image(folder / "reference.png", config["size"])
        later = open_image(folder / "right-reference.png", config["size"])
        left_repair = open_image(folder / "repaired.png", config["size"])
        right_repair, seconds = restores.restore(raw, later)
        right_repair.save(folder / "right-repaired.png")
        error = rgb_error(left_repair, right_repair)
        d = error["mae_8bit"] / 255
        weight = max(policy["weight_floor"], config["training"]["pseudo_weight"] *
                     math.exp(-d / policy["delta_scale_rgb_01"]))
        difference = np.abs(np.asarray(left_repair, dtype=np.int16) - np.asarray(right_repair, dtype=np.int16))
        visual = Image.fromarray(np.rint(np.clip(3 * difference.mean(axis=2), 0, 255)).astype(np.uint8))
        visual.save(folder / "repair-difference.png")
        weights[name] = weight
        images[name] = {filename: stage_artifact(stage, out, folder / filename) for filename in (
            "raw.png", "raw-alpha.png", "reference.png", "repaired.png", "right-reference.png",
            "right-repaired.png", "repair-difference.png",
        )}
        generation[name] = {
            "anchors": [left, right], "reference_name": left, "right_reference_name": right,
            "render_statistics": fixed["render_statistics"], "repair_vs_raw": fixed["repair_vs_raw"],
            "archived_left_inference_seconds": fixed["inference_seconds"], "right_inference_seconds": seconds,
            "left_vs_right_repair": error, "weight": weight, "artifacts": images[name],
        }
        rows.append({
            "target": name, "left_anchor": left, "right_anchor": right, "mae_8bit": error["mae_8bit"],
            "normalized_mae": d, "weight": weight, "supervision_sha256": images[name]["repaired.png"]["sha256"],
            "raw_checkpoint_sha256": raw_parent["sha256"], "right_inference_seconds": seconds,
        })
        comparisons.append([
            (f"{name}  Raw", raw), (f"{left}  Left reference", earlier), ("Left repair / supervision", left_repair),
            (f"{right}  Right reference", later), ("Right repair", right_repair),
            (f"RGB difference x3  weight {weight:.3f}", visual.convert("RGB")),
        ])
        print(f"CONFIDENCE {stage} {name} left={left} right={right} mae8={error['mae_8bit']:.5f} w={weight:.8f}")

    del restores
    torch.cuda.empty_cache()
    write_csv(out / "confidence.csv", rows)
    save_comparison(comparisons, out / "confidence.png")
    evidence = {
        "policy": policy, "archived_round": stage, "archived_run": archived.name, "raw_checkpoint": raw_parent,
        "weights": weights, "csv": stage_artifact(stage, out, out / "confidence.csv"),
        "comparison": stage_artifact(stage, out, out / "confidence.png"),
    }
    return weights, generation, evidence


def run_control(number, project, bundle, run, out, archived, load_checkpoint, protocol, *, confidence):
    stage = f"round{number}"
    train = bundle / "train"
    path = train / "config.json"
    config = read_json(path)
    spec = config["training"]
    torch.manual_seed(spec["seed"])
    np.random.seed(spec["seed"])
    gpu = start_gpu(config["budget"])
    started = perf_counter()
    before, parent = load_checkpoint(run, train, number - 1)
    camera_path = archived / "round0/cameras.json"
    check_sha256(camera_path, config["cameras_sha256"])
    cameras = read_json(camera_path)
    shutil.copyfile(camera_path, out / "cameras.json")
    if confidence:
        weights, generation, evidence = replay_with_right_reference(
            number, project, train, out, archived, cameras, config, protocol["confidence"],
        )
    else:
        weights, generation, evidence = {}, {}, None
    parameters = cuda_parameters(before)
    training = optimize_control(parameters, cameras, config, train, out, stage, spec, weights)
    trained = {name: p.detach().cpu().numpy() for name, p in parameters.items()}
    changes = parameter_changes(before, trained)
    if not any(group["changed_values"] for group in changes.values()):
        raise RuntimeError("Control update did not change the Gaussian parameters")
    del parameters
    checkpoint_path = out / "checkpoint.npz"
    record = write_checkpoint(checkpoint_path, trained, config, number, parent["sha256"],
                              sha256(path), config["cameras_sha256"])
    reloaded = read_checkpoint(checkpoint_path, record, config)
    if confidence:
        resynthesize(run, out, stage, reloaded, config, cameras, generation)

    report = {
        "status": "passed", "scene": config["scene"], "run_id": run.name, "model_round": number,
        "mode": "confidence" if confidence else "real_only", "config_sha256": sha256(path),
        "cameras": stage_artifact(stage, out, out / "cameras.json"),
        "input_checkpoint": parent, "checkpoint": record, "training": training,
        "parameter_changes": changes, "generation": generation, "confidence": evidence,
        "comparison": stage_artifact(stage, out, out / "generation.png") if confidence else None,
        "difix": {**config["difix"], "inference_steps": 1, "dtype": "float16"} if confidence else None,
        "gsplat": gsplat.__version__, "gpu": finish_gpu(gpu), "seconds": perf_counter() - started,
    }
    write_json(out / "report.json", report)
    print(f"R{number}_OK {run.name} mode={report['mode']} views={len(generation)} steps={training['steps']} "
          f"parent={parent['sha256']} ckpt={record['sha256']}")
