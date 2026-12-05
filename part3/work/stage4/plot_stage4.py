"""Create the Truck alignment figure and metric curves for audited runs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from report_stage4 import PROJECT, STAGE4, csv_file, json_file, verified_folder

METRICS = (("psnr_db", "PSNR (dB) ↑"), ("ssim", "SSIM ↑"), ("lpips_vgg", "LPIPS-VGG ↓"))
BLUE, ORANGE, GRAY = "#235b7a", "#bc4f28", "#5e686d"


def truck_alignment():
    local = PROJECT / "runs/part3/truck-formal-20261205-02/local"
    spec = json_file(local / "eval/alignment.json")
    names = spec["alignment_images"]
    selected = set(spec["inlier_images"])
    inlier = np.array([name in selected for name in names])
    frames = [int(Path(name).stem) for name in names]
    reference = np.asarray(spec["reference_training_centers"])
    estimated = np.asarray(spec["estimated_training_centers"])
    align = spec["model_to_reference"]
    moved = estimated @ np.asarray(align["rotation"]).T * align["scale"] + align["translation"]
    center = reference.mean(axis=0)
    _, _, basis = np.linalg.svd(reference - center, full_matrices=False)
    ref_xy, est_xy = [(xyz - center) @ basis[:2].T for xyz in (reference, moved)]
    angles = np.asarray(spec["orientation_error_per_anchor_degrees"])

    fig, (trajectory, orientation) = plt.subplots(1, 2, figsize=(9.4, 4.3), layout="constrained")
    for index in np.flatnonzero(~inlier):
        pair = np.stack((ref_xy[index], est_xy[index]))
        trajectory.plot(*pair.T, color=ORANGE, alpha=0.17, linewidth=0.7, zorder=1)
    trajectory.scatter(*ref_xy.T, marker="o", facecolors="none", edgecolors=GRAY, s=25, alpha=0.7,
                       label="Author reference", zorder=2)
    trajectory.scatter(*est_xy[inlier].T, c=BLUE, s=14, label="Aligned inliers", zorder=3)
    trajectory.scatter(*est_xy[~inlier].T, c=ORANGE, marker="x", s=26, label="Aligned outliers", zorder=4)
    trajectory.set_title("Training camera centers", loc="left", weight="semibold")
    trajectory.set_xlabel("Trajectory-plane axis 1 (reference units)")
    trajectory.set_ylabel("Trajectory-plane axis 2 (reference units)")
    trajectory.set_aspect("equal", adjustable="datalim")
    trajectory.legend(loc="best", fontsize=8, frameon=False)

    stacks = ((inlier, BLUE, "o", f"Inliers ({inlier.sum()})"),
              (~inlier, ORANGE, "x", f"Outliers ({(~inlier).sum()})"))
    for mask, color, marker, label in stacks:
        orientation.scatter(np.asarray(frames)[mask], angles[mask], c=color, marker=marker, s=26, label=label)
    orientation.set_title("Orientation error after robust alignment", loc="left", weight="semibold")
    orientation.set_xlabel("Source frame")
    orientation.set_ylabel("Angle to author reference (°)")
    orientation.set_ylim(-7, 188)
    orientation.set_yticks([0, 45, 90, 135, 180])
    orientation.legend(loc="center right", fontsize=8, frameon=False)

    for panel in (trajectory, orientation):
        panel.grid(alpha=0.20, linewidth=0.6)
        panel.spines[["top", "right"]].set_visible(False)
    fig.savefig(STAGE4 / "truck-camera-alignment.png", dpi=200)
    plt.close(fig)


def metric_curves(directory, modes):
    rows = csv_file(directory / "summary.csv")
    series = {name: [r for r in rows if r["mode"] == name] for name, _, _ in modes}
    fig, panels = plt.subplots(1, 3, figsize=(9, 3.3), layout="constrained")
    fig.set_layout_engine("constrained", rect=(0, 0.09, 1, 1))
    ticks = sorted({int(r["model_round"]) for r in rows})
    for panel, (metric, title) in zip(panels, METRICS, strict=True):
        for mode, label, color in modes:
            series_rows = series[mode]
            panel.plot([int(r["model_round"]) for r in series_rows], [float(r[metric]) for r in series_rows],
                       color=color, linewidth=1.65, marker="o", markersize=4, label=label)
        panel.set_title(title, loc="left", weight="semibold")
        panel.set_xticks(ticks, [f"R{n}" for n in ticks])
        panel.ticklabel_format(axis="y", useOffset=False)
        panel.grid(alpha=0.2, linewidth=0.6)
        panel.spines[["top", "right"]].set_visible(False)
    if len(modes) > 1:
        handles, labels = panels[-1].get_legend_handles_labels()
        fig.legend(handles, labels, ncols=len(modes), loc="lower center", frameon=False)
    fig.savefig(directory / "metrics.png", dpi=200)
    plt.close(fig)


def main():
    STAGE4.mkdir(parents=True, exist_ok=True)
    truck_alignment()
    for name, modes in (
        ("truck", (("truck", "Truck", BLUE),)),
        ("dl3dv2-fourround", (("extension", "Fixed repair", BLUE),)),
        ("dl3dv2-controls", (("real", "Real only", GRAY), ("fixed", "Fixed repair", BLUE),
                            ("confidence", "Confidence", ORANGE))),
    ):
        folder, _ = verified_folder(name, full=name == "truck")
        if folder:
            metric_curves(folder, modes)
    print("PART3_PLOTS_READY")


if __name__ == "__main__":
    main()
