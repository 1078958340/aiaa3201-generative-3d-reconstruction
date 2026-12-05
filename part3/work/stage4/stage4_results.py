"""Summarize paired held-out views and render report contact sheets."""

import math
from statistics import fmean

from PIL import Image, ImageDraw

from common import METRICS, safe_value, write_csv, write_json
from inputs import open_image


def value_delta(current, previous):
    current, previous = float(current), float(previous)
    return 0.0 if current == previous else safe_value(current - previous)


def summarize(items):
    summaries, views, previous = [], [], {}
    for item in items:
        mode, number, report, rows = item["mode"], item["number"], item["eval"], item["rows"]
        earlier = previous.get(mode)
        round_report = item["training"]
        status_counts = report["counts"]
        summaries.append({
            "mode": mode, "run_id": item["run"].name, "model_round": number, "n_test": report["count"],
            **report["scores"],
            **{f"delta_{m}": value_delta(report["scores"][m], earlier["eval"]["scores"][m]) if earlier else ""
               for m in METRICS},
            "mean_contributor_coverage": fmean(float(row["contributor_coverage"]) for row in rows),
            "black": sum(int(row["black_rgb"]) for row in rows), "weak_nonblack": status_counts["weak_coverage"],
            "render_failure": status_counts["render_failure"],
            "round_seconds": round_report.get("seconds", ""), "eval_seconds": report["seconds"],
            "round_peak_reserved_gib": round_report.get("gpu", {}).get("peak_reserved_bytes", 0) / 1024**3
                                      if "gpu" in round_report else "",
        })
        prior_rows = {row["image"]: row for row in earlier["rows"]} if earlier else {}
        for row in rows:
            name = row["image"]
            before = prior_rows.get(name)
            views.append({
                "mode": mode, "run_id": item["run"].name, "model_round": number, **row,
                **{f"delta_{m}": value_delta(row[m], before[m]) if before else "" for m in METRICS},
            })
        previous[mode] = item
    return summaries, views


def select_cases(labels, before, after, *, extra=None):
    gains = {name: 0.0 if float(after[name]["psnr_db"]) == float(before[name]["psnr_db"])
             else float(after[name]["psnr_db"]) - float(before[name]["psnr_db"]) for name in after}
    valid = [name for name, change in gains.items() if math.isfinite(change)] or list(after)
    covers = {float(row["contributor_coverage"]) for row in after.values()}
    low_label = "Lowest final coverage" if len(covers) > 1 else "Lowest final PSNR"
    candidates = [
        (labels[0], max(valid, key=lambda name: (gains[name], name))),
        (labels[1], min(valid, key=lambda name: (gains[name], name))),
        (low_label, min(after, key=lambda name: (float(after[name]["contributor_coverage"]),
                                                              float(after[name]["psnr_db"]), name))),
    ]
    if extra is not None and extra in after:
        candidates.append(("Sparse anchor gap", extra))
    seen, unique = set(), []
    for reason, name in candidates:
        if name not in seen:
            unique.append({"image": name, "reason": reason, "psnr_delta_db": safe_value(gains[name])})
            seen.add(name)
    return unique


def render_examples(items, truth, size, output, *, extension=False, controls=False):
    if len(items) < 2:
        return
    if controls:
        baseline = next(item for item in items if item["mode"] == "fixed")
        fixed = next(item for item in items if item["mode"] == "fixed" and item["number"] == 2)
        gain_end = next(item for item in items if item["mode"] == "confidence" and item["number"] == 2)
        shown = [baseline] + [next(item for item in items if item["mode"] == mode and item["number"] == 2)
                              for mode in ("real", "fixed", "confidence")]
        columns = ["R0", "Real only R2", "Fixed repair R2", "Confidence R2"]
        gain_start = fixed
        labels = ("Largest gain vs fixed", "Largest drop vs fixed")
    else:
        shown = items
        columns = [f"R{item['number']}" for item in shown]
        gain_start = items[2] if extension else items[0]
        gain_end = items[-1]
        labels = ("Largest PSNR gain", "Lowest PSNR gain")

    def lookup(item):
        return {row["image"]: row for row in item["rows"]}

    before, after = lookup(gain_start), lookup(gain_end)
    cases = select_cases(labels, before, after, extra="frame_00153.png" if extension else None)
    write_csv(output / "examples.csv", cases)
    maps = [lookup(item) for item in shown]
    width = min(size[0], 320)
    height = round(size[1] * width / size[0])
    padding, header = 10, 44
    canvas = Image.new("RGB", (padding + (len(shown) + 1) * (width + padding),
                              padding + len(cases) * (height + header + padding)), "#f3f5f6")
    pen = ImageDraw.Draw(canvas)
    for index, case in enumerate(cases):
        image = case["image"]
        row = [(case["reason"], f"Reference  {image}", open_image(truth / image, size))]
        for item, column, values in zip(shown, columns, maps, strict=True):
            score = values[image]
            detail = f"{float(score['psnr_db']):.2f} dB   cover {float(score['contributor_coverage']):.0%}"
            image_file = item["run"] / f"eval{item['number']}/render" / image
            row.append((column, detail, open_image(image_file, size)))
        for j, (label, detail, pixels) in enumerate(row):
            x, y = padding + j * (width + padding), padding + index * (height + header + padding)
            pen.text((x, y + 2), label, fill="#17252e")
            pen.text((x, y + 19), detail, fill="#4e616c")
            canvas.paste(pixels.resize((width, height), Image.Resampling.LANCZOS), (x, y + header))
    canvas.save(output / "same-view.png")


def results(items, truth, size, output, audit, *, extension=False, controls=False):
    output.mkdir(parents=True, exist_ok=True)
    summary, views = summarize(items)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "per-view.csv", views)
    render_examples(items, truth, size, output, extension=extension, controls=controls)
    write_json(output / "audit.json", audit)
