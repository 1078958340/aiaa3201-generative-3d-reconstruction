"""Audit returned Part 3 checkpoints, evaluation rows and same-view comparisons."""

import argparse
import csv
import math
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from common import (
    HERE, METRICS, check_run_id, check_sha256, checkpoint_for, read_json, safe_value,
    score_difference, sha256, verified_artifact, write_csv, write_json,
)
from inputs import open_image, rgb_error


PROJECT = HERE.parents[2]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def passed(run, stage, marker):
    require((run / f"{stage}.exit").read_text(encoding="ascii").strip() == "0", f"{stage} did not exit 0")
    log = (run / f"{stage}.log").read_text(encoding="utf-8").splitlines()
    require(any(line.startswith(marker + " ") for line in log), f"{stage} success marker is missing")


def check_error(record, current, before):
    actual = rgb_error(current, before)
    require(actual.keys() == record.keys(), "Image-difference fields disagree")
    for name, value in actual.items():
        equal = value is record[name] if value is None or record[name] is None else math.isclose(value, record[name])
        require(equal, f"Image-difference audit failed for {name}")


def audit_update(run, number, config, cameras, before_arrays, before_ckpt, arrays):
    stage = f"round{number}"
    report = read_json(run / stage / "report.json")
    require(report["status"] == "passed" and report["input_checkpoint"] == before_ckpt, f"{stage} used the wrong parent")
    require(verified_artifact(run, report["cameras"]) == run / stage / "cameras.json", "Unexpected round camera file")
    check_sha256(run / stage / "cameras.json", config["cameras_sha256"])
    generation = report["generation"]
    require(list(generation) == list(cameras["targets"]), f"{stage} used unexpected pseudo views")
    for name, view in generation.items():
        camera = cameras["targets"][name]
        require(view["anchors"] == camera["anchors"] and view["reference_name"] == camera["reference"],
                f"{stage}/{name} used the wrong anchors or reference")
        expected_files = {"raw.png", "raw-alpha.png", "reference.png", "repaired.png",
                          "after-update.png", "after-update-alpha.png"}
        require(set(view["artifacts"]) == expected_files, f"{stage}/{name} generated files are incomplete")
        files, images = {}, {}
        for filename, artifact in view["artifacts"].items():
            path = verified_artifact(run, artifact)
            require(path == run / stage / "generated" / name / filename, f"Unexpected generated path: {path}")
            files[filename] = path
            mode = "L" if filename.endswith("-alpha.png") else "RGB"
            images[filename] = open_image(path, config["size"], mode=mode)
        check_sha256(files["reference.png"], config["training_images_sha256"][camera["reference"]])
        check_error(view["repair_vs_raw"], images["repaired.png"], images["raw.png"])
        check_error(view["after_vs_before"], images["after-update.png"], images["raw.png"])
        check_error(view["after_vs_repaired"], images["after-update.png"], images["repaired.png"])
        if number == 2:
            first_raw = open_image(run / "round1/generated" / name / "raw.png", config["size"])
            check_error(view["r1_input_vs_r0_input"], images["raw.png"], first_raw)
            previous_update = open_image(run / "round1/generated" / name / "after-update.png", config["size"])
            view["r2_raw_vs_r1_after_update"] = rgb_error(images["raw.png"], previous_update)

    training = report["training"]
    spec = config["training"]
    require(all(training[key] == value for key, value in spec.items()), f"{stage} optimizer settings disagree")
    require(training["optimizer"] == "Adam" and training["optimizer_initial_state"] == "empty", "Unexpected optimizer")
    require(all(math.isfinite(value) and value > 0 for value in training["first_step_gradient_l2"].values()),
            f"{stage} invalid first-step gradients")
    history = csv_rows(verified_artifact(run, training["training_log"]))
    require(len(history) == spec["steps"], f"{stage} wrong step count")
    real, pseudo = list(cameras["estimated_training"]), list(cameras["targets"])
    for index, row in enumerate(history):
        require(
            (int(row["step"]), row["real_image"], row["pseudo_target"]) == (index + 1, real[index % len(real)],
                                                                           pseudo[index % len(pseudo)]),
            f"{stage} training sequence changed at step {index + 1}",
        )
        weights = spec["real_weight"], spec["pseudo_weight"]
        losses = float(row["real_l1"]), float(row["pseudo_l1"])
        mean = sum(weight * loss for weight, loss in zip(weights, losses, strict=True)) / sum(weights)
        require(math.isclose(mean, float(row["loss"]), abs_tol=2e-7), f"{stage} weighted loss is inconsistent")
    changed = {key: int(np.count_nonzero(data != before_arrays[key])) for key, data in arrays.items()}
    require(changed == {key: values["changed_values"] for key, values in report["parameter_changes"].items()},
            f"{stage} checkpoint changes differ from the report")
    require(any(changed.values()), f"{stage} checkpoint is unchanged")
    require(report["difix"]["pipeline_sha256"] == config["difix"]["pipeline_sha256"], "Unexpected Difix pipeline")
    require(report["gpu"]["peak_reserved_bytes"] <= config["budget"]["max_torch_peak_reserved_gib"] * 1024**3,
            f"{stage} exceeded the allocated GPU budget")
    verified_artifact(run, report["comparison"])
    return generation


def audit_eval(run, number, config, checkpoint):
    stage = f"eval{number}"
    passed(run, stage, f"EVAL{number}_OK")
    folder = run / stage
    evaluation_path = run / "local/eval/config.json"
    evaluation = read_json(evaluation_path)
    report = read_json(folder / "report.json")
    require(report["checkpoint"] == checkpoint and report["status"] == "passed", f"{stage} used an unexpected checkpoint")
    require(report["eval_config_sha256"] == sha256(evaluation_path), f"{stage} used an unexpected evaluation config")
    require(report["alignment_sha256"] == evaluation["alignment_sha256"], f"{stage} changed the fixed Sim(3)")
    rows_path = folder / "per-view.csv"
    check_sha256(rows_path, report["per_view_sha256"])
    rows = csv_rows(rows_path)
    truth_dir = PROJECT / "data/processed/part1" / config["scene"] / "test/images"
    names = list(evaluation["test_images_sha256"])
    require([row["image"] for row in rows] == names and len(rows) == report["count"],
            f"{stage} skipped, duplicated or reordered the fixed test frames")
    for subdir in ("render", "coverage"):
        require({path.name for path in (folder / subdir).iterdir()} == set(names), f"{stage} incomplete {subdir} files")
    size = config["size"]
    for row in rows:
        name = row["image"]
        truth_path = truth_dir / name
        check_sha256(truth_path, evaluation["test_images_sha256"][name])
        truth = open_image(truth_path, size)
        rendered = open_image(folder / "render" / name, size)
        pixel_error = rgb_error(rendered, truth)
        expected_psnr = pixel_error["psnr_db"] if pixel_error["psnr_db"] is not None else math.inf
        require(score_difference(expected_psnr, float(row["psnr_db"])) <= 1e-4, f"{stage}/{name} PSNR does not match RGB")
        mask = np.asarray(open_image(folder / "coverage" / name, size, mode="L"))
        require(np.isin(mask, [0, 255]).all(), f"{stage}/{name} coverage mask is not binary")
        coverage, black = float((mask > 0).mean()), not np.asarray(rendered).any()
        require(math.isclose(coverage, float(row["contributor_coverage"])) and int(black) == int(row["black_rgb"]),
                f"{stage}/{name} coverage or black-frame record differs")
        status = "black" if black else "weak_coverage" if coverage < evaluation["settings"]["weak_coverage_threshold"] else "ok"
        if row["error"]:
            require(black and coverage == 0, f"{stage}/{name} render-failure fallback is not black")
            status = "render_failure"
        require(status == row["status"], f"{stage}/{name} frame status mismatch")
        require(all(math.isfinite(float(row[metric])) for metric in ("ssim", "lpips_vgg")), f"{stage}/{name} invalid image score")
    counts = Counter(row["status"] for row in rows)
    require(all(report["counts"][status] == counts[status] for status in report["counts"]), f"{stage} counts differ")
    for metric in METRICS:
        mean = float(np.mean([float(row[metric]) for row in rows]))
        require(score_difference(mean, float(report["scores"][metric])) <= 1e-7, f"{stage} {metric} average disagrees")
    require(report["gpu"]["peak_reserved_bytes"] <= config["budget"]["max_torch_peak_reserved_gib"] * 1024**3,
            f"{stage} exceeded the allocated GPU budget")

    if number == 0:
        archived = PROJECT / "runs/part2" / config["scene"] / "eval" / evaluation["part2_eval"]
        check_sha256(archived / "alignment.json", evaluation["alignment_sha256"])
        check_sha256(archived / "sparse-per-view.csv", evaluation["part2_scores_sha256"])
        original = csv_rows(archived / "sparse-per-view.csv")
        deltas = csv_rows(folder / "vs-part2.csv")
        require(report["vs_part2"] == read_json(folder / "vs-part2.json"), f"{stage} inconsistent baseline gate")
        require(report["vs_part2"]["status"] == "passed", f"{stage} baseline comparison failed")
        tolerance = evaluation["settings"]["baseline_tolerances"]
        for row, archived_view, delta in zip(rows, original, deltas, strict=True):
            name = row["image"]
            require(name == archived_view["image"] == delta["image"], f"{stage} baseline list changed")
            path = archived / "sparse" / name
            check_sha256(path, evaluation["part2_render_sha256"][name])
            original_rgb = np.asarray(open_image(path, size), dtype=np.int16)
            new_rgb = np.asarray(open_image(folder / "render" / name, size), dtype=np.int16)
            mae = float(np.abs(original_rgb - new_rgb).mean())
            require(math.isclose(mae, float(delta["mae_8bit"])) and mae <= tolerance["mae_8bit"],
                    f"{stage}/{name} exceeds the RGB tolerance")
            require(original_rgb.any() == new_rgb.any(), f"{stage}/{name} black-frame identity changed")
            for metric in METRICS:
                actual = score_difference(float(row[metric]), float(archived_view[metric]))
                require(math.isclose(actual, float(delta[metric]), abs_tol=1e-8) and actual <= tolerance[metric],
                        f"{stage}/{name} exceeds the archived {metric} tolerance")
    return report, rows


def make_comparison(run, output, config, tables):
    by_model = [{row["image"]: row for row in rows} for rows in tables]
    names = list(by_model[0])

    def psnr(model, name):
        return float(by_model[model][name]["psnr_db"])

    def gain(name):
        a, b = psnr(0, name), psnr(2, name)
        return 0.0 if a == b else b - a

    good = [name for name in names if by_model[2][name]["status"] == "ok"]
    weak = [name for name in names if by_model[2][name]["status"] != "ok"]
    best = max(good or names, key=gain)
    worst_delta = min(names, key=gain)
    worst = min(weak or names, key=lambda name: psnr(2, name))
    selected = {}
    best_role = "Best change among usable R2 views" if good else "Best PSNR change with limited coverage"
    worst_role = "Largest PSNR decline" if gain(worst_delta) < 0 else "Smallest PSNR gain"
    for role, name in ((best_role, best), (worst_role, worst_delta),
                       ("Lowest PSNR among R2 failure or low-coverage views" if weak else "Lowest R2 PSNR", worst)):
        selected.setdefault(name, []).append(role)

    width, height = config["size"]
    scale = min(1.0, 400 / width)
    tile_width, tile_height = round(width * scale), round(height * scale)
    pad, caption_height = 8, 45
    sheet = Image.new("RGB", (4 * (tile_width + pad) + pad,
                              len(selected) * (tile_height + caption_height + pad) + pad), "#f4f4f4")
    draw = ImageDraw.Draw(sheet)
    truth_dir = PROJECT / "data/processed/part1" / config["scene"] / "test/images"
    cases = []
    for i, (name, roles) in enumerate(selected.items()):
        y = i * (tile_height + caption_height + pad) + pad
        captions = [f"{name} | Reference"]
        captions.extend(f"R{model} | {psnr(model, name):.2f} dB | {by_model[model][name]['status']}" for model in range(3))
        paths = [truth_dir / name, *(run / f"eval{model}/render" / name for model in range(3))]
        for j, (caption, path) in enumerate(zip(captions, paths, strict=True)):
            x = j * (tile_width + pad) + pad
            draw.text((x, y + 22), caption, fill="#202020")
            image = open_image(path, config["size"])
            if scale != 1:
                image = image.resize((tile_width, tile_height), Image.Resampling.LANCZOS)
            sheet.paste(image, (x, y + caption_height))
        draw.text((pad, y + 3), " / ".join(roles), fill="#202020")
        cases.append({
            "image": name, "selection": " / ".join(roles), "delta_psnr_r2_vs_r0": safe_value(gain(name)),
            "r0_psnr_db": safe_value(psnr(0, name)), "r1_psnr_db": safe_value(psnr(1, name)),
            "r2_psnr_db": safe_value(psnr(2, name)), "r2_status": by_model[2][name]["status"],
        })
    sheet.save(output / "same-view.png")
    write_csv(output / "examples.csv", cases)


def audit(run, through):
    config = read_json(run / "local/train/config.json")
    cameras = read_json(run / "local/train/cameras.json")
    check_sha256(run / "local/train/cameras.json", config["cameras_sha256"])
    passed(run, "round0", "R0_OK")
    arrays, ckpt = checkpoint_for(run, run / "local/train", 0)
    require(ckpt["parameter_sha256"] == config["initial_parameter_sha256"], "R0 changed the Sparse parameters")
    r0 = read_json(run / "round0/report.json")
    require(r0["source_files_sha256"] == config["source_files_sha256"] and r0["source_part2_run"] == config["part2_run"],
            "R0 source attribution changed")
    if through == "round0":
        print(f"AUDIT_OK {run.name} round0 ckpt={ckpt['sha256']}")
        return

    passed(run, "setup", "SETUP_OK")
    audit0, rows0 = audit_eval(run, 0, config, ckpt)
    summaries, tables, updates = [audit0], [rows0], {}
    if through == "full":
        for number in (1, 2):
            stage = f"round{number}"
            passed(run, stage, f"R{number}_OK")
            updated, next_ckpt = checkpoint_for(run, run / "local/train", number)
            updates[stage] = audit_update(run, number, config, cameras, arrays, ckpt, updated)
            evaluation, rows = audit_eval(run, number, config, next_ckpt)
            summaries.append(evaluation)
            tables.append(rows)
            arrays, ckpt = updated, next_ckpt

    output = PROJECT / "results/part3" / run.name
    output.mkdir(parents=True, exist_ok=True)
    prior_audit = output / "audit.json"
    if through == "eval0" and prior_audit.is_file() and read_json(prior_audit)["verified_through"] == "full":
        print(f"AUDIT_OK {run.name} eval0 rounds=1 n={len(rows0)} results={output}")
        return
    write_csv(output / "summary.csv", [
        {"scene": row["scene"], "round": row["model_round"], "fixed_test_count": row["count"],
         **row["scores"], **row["counts"], "checkpoint_sha256": row["checkpoint"]["sha256"]}
        for row in summaries
    ])
    write_csv(output / "per-view.csv", [
        {"scene": config["scene"], "round": number, **row}
        for number, rows in enumerate(tables) for row in rows
    ])
    if len(tables) == 3:
        make_comparison(run, output, config, tables)
        for number in (1, 2):
            file = run / f"round{number}/generation.png"
            shutil.copyfile(file, output / f"generation-r{number}.png")
    write_json(output / "audit.json", {"run_id": run.name, "verified_through": through,
                                     "evaluations": summaries, "updates": updates})
    print(f"AUDIT_OK {run.name} {through} rounds={len(tables)} n={len(rows0)} results={output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--through", choices=("round0", "eval0", "full"), default="full")
    args = parser.parse_args()
    check_run_id(args.run_id)
    audit(PROJECT / "runs/part3" / args.run_id, args.through)


if __name__ == "__main__":
    main()
