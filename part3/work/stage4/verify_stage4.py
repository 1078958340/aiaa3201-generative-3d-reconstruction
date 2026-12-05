"""Verify returned Stage 4 checkpoints, fixed-view scores, and supervision."""

import argparse
import math
import shutil
import sqlite3
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
RUNTIME = PROJECT / "tmp/part3/stage4/runtime"
sys.path.insert(0, str(RUNTIME))

from common import check_sha256, checkpoint_for, read_json, sha256, verified_artifact, write_csv
from driver import BranchCheckpoints
from inputs import open_image, rgb_error
from stage4_results import results
from verify import audit_eval, audit_update, csv_rows, passed, require

RUNS = PROJECT / "runs/part3"
OUT = PROJECT / "results/part3/stage4-20261205"


def evaluated(run, number, config, checkpoint, evaluation, truth, mode, training):
    report, rows = audit_eval(run, number, config, checkpoint, evaluation_path=evaluation,
                              truth_dir=truth, compare_part2_baseline=False)
    return {"run": run, "number": number, "eval": report, "rows": rows, "mode": mode, "training": training}


def verify_history(run, stage, report, config, cameras, weights, spec):
    training = report["training"]
    keys = ("steps", "seed", "learning_rates", "real_weight")
    require(all(training[key] == spec[key] for key in keys), f"{run.name}/{stage} optimization settings differ")
    require(training["optimizer"] == "Adam" and training["optimizer_initial_state"] == "empty",
            f"{run.name}/{stage} optimizer state differs")
    require(training["pseudo_weights"] == weights, f"{run.name}/{stage} actual supervision weights differ")
    steps = csv_rows(verified_artifact(run, training["training_log"]))
    require(len(steps) == spec["steps"], f"{run.name}/{stage} step count differs")
    real, pseudo = list(cameras["estimated_training"]), list(weights)
    for i, row in enumerate(steps):
        target = pseudo[i % len(pseudo)] if pseudo else ""
        row_expected = (i + 1, real[i % len(real)], target, spec["real_weight"], weights.get(target, 0.0))
        observed = (int(row["step"]), row["real_image"], row["pseudo_target"],
                    float(row["real_weight"]), float(row["pseudo_weight"]))
        require(observed == row_expected, f"{run.name}/{stage} schedule differs at step {i + 1}")
        loss = float(row["real_l1"])
        if pseudo:
            loss = (spec["real_weight"] * loss + weights[target] * float(row["pseudo_l1"])) / (
                spec["real_weight"] + weights[target]
            )
        else:
            require(not row["pseudo_l1"], f"{run.name}/{stage} unexpected pseudo loss")
        require(math.isclose(loss, float(row["loss"]), abs_tol=2e-7), f"{run.name}/{stage} loss weighting differs")
    gradients = list(training["first_step_gradient_l2"].values())
    require(all(math.isfinite(g) for g in gradients) and any(g > 0 for g in gradients), "Invalid first-step gradients")
    require(report["gpu"]["peak_reserved_bytes"] <= config["budget"]["max_torch_peak_reserved_gib"] * 1024**3,
            f"{run.name}/{stage} GPU budget exceeded")


def verify_parameter_changes(report, initial, updated):
    actual = {name: int(np.count_nonzero(initial[name] != updated[name])) for name in initial}
    expected = {name: stat["changed_values"] for name, stat in report["parameter_changes"].items()}
    require(actual == expected and any(actual.values()), "Saved checkpoint changes disagree with the update report")


def verify_previous_render(previous_run, previous_number, run, number, cameras, config):
    comparison = {}
    for name in cameras["targets"]:
        a = open_image(previous_run / f"round{previous_number}/generated" / name / "after-update.png", config["size"])
        b = open_image(run / f"round{number}/generated" / name / "raw.png", config["size"])
        comparison[name] = rgb_error(a, b)
        require(np.array_equal(np.asarray(a), np.asarray(b)), f"R{number}/{name} raw render differs from parent checkpoint preview")
    return comparison


def truck(protocol, r0_only):
    spec = protocol["truck"]
    run = RUNS / spec["run_id"]
    local = run / "local"
    split_file = local / "frozen/split.json"
    split = read_json(split_file)
    sfm = read_json(local / "sfm/report.json")
    train = local / "train"
    evaluation = local / "eval/config.json"
    truth = local / "eval/images"
    config = read_json(train / "config.json")
    align = read_json(local / "eval/alignment.json")
    check_sha256(split_file, config["input_plan_sha256"])
    check_sha256(split_file, sfm["split_sha256"])
    check_sha256(local / "eval/alignment.json", read_json(evaluation)["alignment_sha256"])
    check_sha256(train / "seed.npz", config["seed_sha256"])
    check_sha256(local / "sfm/report.json", config["seed_source"]["sfm_report_sha256"])
    check_sha256(HERE / "protocol-stage4.json", split["protocol_sha256"])
    for name, digest in sfm["model_sha256"].items():
        check_sha256(local / "sfm/model" / name, digest)

    database = (local / "sfm/database.db").resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(database, uri=True) as connection:
        db_images = [row[0] for row in connection.execute("SELECT name FROM images ORDER BY name")]
    names = sorted(split["train"] + split["test"])
    require(len(names) == spec["image_count"] and len(set(names)) == spec["image_count"], "Truck source list differs")
    require(split["test"] == names[spec["test_offset"]::spec["test_stride"]], "Truck holdout split differs")
    require(db_images == sorted(split["sparse"]) and set(db_images) <= set(split["train"]), "Truck COLMAP database saw a holdout")
    require(align["alignment_images"] == sfm["registered"], "Truck alignment used a different set of training anchors")
    require(set(align["inlier_images"]) | set(align["outlier_images"]) == set(sfm["registered"])
            and not set(align["inlier_images"]) & set(align["outlier_images"]), "Truck alignment inliers are inconsistent")
    require(list(config["training_images_sha256"]) == [Path(n).with_suffix(".png").name for n in sfm["registered"]],
            "Truck training images differ from the registered anchors")
    for name, digest in config["training_images_sha256"].items():
        check_sha256(train / "images" / name, digest)
        check_sha256(local / "frozen/images" / name, digest)
    cameras = read_json(train / "cameras.json")
    passed(run, "setup", "SETUP_OK")
    passed(run, "round0", "R0_OK")
    baseline = read_json(run / "round0/report.json")
    require(baseline["seed_sha256"] == config["seed_sha256"] and baseline["split_sha256"] == config["input_plan_sha256"],
            "Truck R0 imported a different sparse seed or split")
    initial, previous = checkpoint_for(run, train, 0)
    with np.load(train / "seed.npz", allow_pickle=False) as seed:
        verify_parameter_changes(baseline, seed, initial)
    verify_history(run, "round0", baseline, config, cameras, {}, {**config["training"], **config["warmup"]})
    tables = [evaluated(run, 0, config, previous, evaluation, truth, "truck", baseline)]
    audit = {"status": "passed", "through": "r0" if r0_only else "full", "run_id": run.name,
             "registered": len(sfm["registered"]), "points": sfm["points"], "sfm_seconds": sfm["seconds"],
             "normalized_reference_center_rmse": align["reference_centers_rmse_over_camera_radius"],
             "inlier_center_rmse": align["inlier_center_rmse"], "alignment_inliers": len(align["inlier_images"]),
             "alignment_outliers": len(align["outlier_images"]),
             "seed": config["seed_sha256"], "split": config["input_plan_sha256"], "fixed_tests": 32,
             "checkpoints": [previous["sha256"]], "same_target_reloads": {}}
    folder = OUT / "truck"
    if not r0_only:
        for number in (1, 2):
            stage = f"round{number}"
            passed(run, stage, f"R{number}_OK")
            updated, checkpoint = checkpoint_for(run, train, number)
            audit_update(run, number, config, cameras, initial, previous, updated)
            if number == 2:
                audit["same_target_reloads"]["r2"] = verify_previous_render(run, 1, run, 2, cameras, config)
            tables.append(evaluated(run, number, config, checkpoint, evaluation, truth, "truck",
                                    read_json(run / stage / "report.json")))
            audit["checkpoints"].append(checkpoint["sha256"])
            initial, previous = updated, checkpoint
        folder.mkdir(parents=True, exist_ok=True)
        for number in (1, 2):
            shutil.copyfile(run / f"round{number}/generation.png", folder / f"generation-r{number}.png")
    results(tables, truth, config["size"], folder, audit)
    print(f"TRUCK_AUDIT_OK {run.name} through={audit['through']} anchors={audit['registered']} test=32")


def formal_context(protocol):
    spec = protocol["dl3dv2"]
    run = RUNS / spec["formal_run"]
    train, evaluation = run / "local/train", run / "local/eval/config.json"
    truth = PROJECT / "data/processed/part1/DL3DV-2/test/images"
    check_sha256(train / "config.json", spec["training_config_sha256"])
    check_sha256(evaluation, spec["evaluation_config_sha256"])
    check_sha256(run / "round0/cameras.json", spec["r0_cameras_sha256"])
    config = read_json(train / "config.json")
    cameras = read_json(run / "round0/cameras.json")
    data = []
    for number in (0, 1, 2):
        stage = f"round{number}"
        passed(run, stage, f"R{number}_OK")
        arrays, checkpoint = checkpoint_for(run, train, number)
        require(checkpoint["sha256"] == spec["checkpoints_sha256"][stage], f"Formal {stage} hash differs")
        table = evaluated(run, number, config, checkpoint, evaluation, truth, "fixed",
                          read_json(run / stage / "report.json"))
        require(table["eval"]["count"] == 39, "Unexpected DL3DV-2 fixed test count")
        data.append((arrays, checkpoint, table))
    return run, train, config, cameras, evaluation, truth, data


def extension(protocol):
    archived, train, config, cameras, evaluation, truth, formal = formal_context(protocol)
    run = RUNS / protocol["dl3dv2"]["extension_run"]
    checkpoints = BranchCheckpoints(archived, run, 2)
    previous_run = archived
    initial, parent, _ = formal[2]
    tables = [{**row, "mode": "extension"} for _, _, row in formal]
    audit = {
        "status": "passed", "run_id": run.name, "forked_from": archived.name, "starting_round": 2,
        "fixed_tests": 39, "checkpoints": [item["sha256"] for _, item, _ in formal], "same_target_reloads": {},
    }
    folder = OUT / "dl3dv2-fourround"
    for number in (3, 4):
        stage = f"round{number}"
        passed(run, stage, f"R{number}_OK")
        updated, checkpoint = checkpoints(run, train, number)
        audit_update(run, number, config, cameras, initial, parent, updated)
        audit["same_target_reloads"][stage] = verify_previous_render(
            previous_run, number - 1, run, number, cameras, config,
        )
        tables.append(evaluated(run, number, config, checkpoint, evaluation, truth, "extension",
                                read_json(run / stage / "report.json")))
        audit["checkpoints"].append(checkpoint["sha256"])
        initial, parent, previous_run = updated, checkpoint, run
    results(tables, truth, config["size"], folder, audit, extension=True)
    for number in (3, 4):
        shutil.copyfile(run / f"round{number}/generation.png", folder / f"generation-r{number}.png")
    print(f"EXTENSION_AUDIT_OK {run.name} rounds=0-4 test=39")


def confidence_weights(run, stage, report, archived, cameras, config, settings):
    fixed = read_json(archived / stage / "report.json")
    proof = report["confidence"]
    require(proof["policy"] == settings and proof["raw_checkpoint"] == fixed["input_checkpoint"],
            "Confidence policy or source-render checkpoint differs")
    require(proof["archived_run"] == archived.name and proof["archived_round"] == stage, "Unexpected replay source")
    require(list(report["generation"]) == list(cameras["targets"]), "Confidence target cameras differ")
    weights, evidence = {}, []
    rows = csv_rows(verified_artifact(run, proof["csv"]))
    verified_artifact(run, proof["comparison"])
    for row, (name, camera) in zip(rows, cameras["targets"].items(), strict=True):
        view = report["generation"][name]
        left, right = camera["anchors"]
        require((row["target"], row["left_anchor"], row["right_anchor"]) == (name, left, right), "Confidence anchors differ")
        require(view["anchors"] == [left, right] and view["right_reference_name"] == right, "Wrong right reference")
        artifacts = {file: verified_artifact(run, record) for file, record in view["artifacts"].items()}
        for file in ("raw.png", "raw-alpha.png", "reference.png", "repaired.png"):
            original = verified_artifact(archived, fixed["generation"][name]["artifacts"][file])
            check_sha256(artifacts[file], sha256(original))
        check_sha256(artifacts["reference.png"], config["training_images_sha256"][left])
        check_sha256(artifacts["right-reference.png"], config["training_images_sha256"][right])
        a = open_image(artifacts["repaired.png"], config["size"])
        b = open_image(artifacts["right-repaired.png"], config["size"])
        error = rgb_error(a, b)
        d = error["mae_8bit"] / 255
        weight = max(settings["weight_floor"], config["training"]["pseudo_weight"] *
                     math.exp(-d / settings["delta_scale_rgb_01"]))
        require(error == view["left_vs_right_repair"] and math.isclose(d, float(row["normalized_mae"])),
                "Saved confidence disagreement does not match the recovered images")
        require(math.isclose(weight, view["weight"]) and math.isclose(weight, float(row["weight"])),
                "Saved confidence weight does not match the frozen formula")
        check_sha256(artifacts["repaired.png"], row["supervision_sha256"])
        require(row["raw_checkpoint_sha256"] == fixed["input_checkpoint"]["sha256"], "Wrong raw-image parent")
        weights[name] = weight
        evidence.append({"stage": stage, **row})
    require(weights == proof["weights"], "Confidence report weights differ")
    return weights, evidence


def controls(protocol):
    archived, train, config, cameras, evaluation, truth, formal = formal_context(protocol)
    spec = protocol["dl3dv2"]
    audit = {"status": "passed", "shared_r0": formal[0][1]["sha256"], "fixed_tests": 39,
             "fixed_baseline_run": archived.name, "runs": {}}
    tables = [item for _, _, item in formal]
    evidence = []
    folder = OUT / "dl3dv2-controls"
    folder.mkdir(parents=True, exist_ok=True)
    for mode in ("real", "confidence"):
        run = RUNS / spec[f"{mode}_run"]
        load = BranchCheckpoints(archived, run, 0)
        data, previous, baseline = formal[0]
        tables.append({**baseline, "mode": mode})
        audit["runs"][mode] = {"run_id": run.name, "checkpoints": [previous["sha256"]]}
        for number in (1, 2):
            stage = f"round{number}"
            passed(run, stage, f"R{number}_OK")
            report = read_json(run / stage / "report.json")
            require(report["input_checkpoint"] == previous, f"{mode}/{stage} did not branch from the expected checkpoint")
            updated, checkpoint = load(run, train, number)
            if mode == "confidence":
                weights, rows = confidence_weights(run, stage, report, archived, cameras, config, protocol["confidence"])
                evidence.extend(rows)
                shutil.copyfile(run / stage / "confidence.png", folder / f"confidence-r{number}.png")
                verified_artifact(run, report["comparison"])
            else:
                require(not report["generation"] and report["confidence"] is None, "The true-image control used generation")
                weights = {}
            verify_history(run, stage, report, config, cameras, weights, config["training"])
            verify_parameter_changes(report, data, updated)
            tables.append(evaluated(run, number, config, checkpoint, evaluation, truth, mode, report))
            audit["runs"][mode]["checkpoints"].append(checkpoint["sha256"])
            data, previous = updated, checkpoint
    results(tables, truth, config["size"], folder, audit, controls=True)
    write_csv(folder / "weights.csv", evidence)
    print("CONTROLS_AUDIT_OK arms=3 rounds=0-2 test=39 supervision_matches=4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("truck", "extension", "controls", "full"))
    parser.add_argument("--r0-only", action="store_true")
    args = parser.parse_args()
    if args.r0_only and args.experiment != "truck":
        parser.error("--r0-only is only available for the Truck checkpoint gate")
    check_sha256(HERE / "protocol-stage4.json", sha256(RUNTIME / "protocol-stage4.json"))
    protocol = read_json(HERE / "protocol-stage4.json")
    if args.experiment in ("truck", "full"):
        truck(protocol, args.r0_only)
    if args.experiment in ("extension", "full"):
        extension(protocol)
    if args.experiment in ("controls", "full"):
        controls(protocol)


if __name__ == "__main__":
    main()
