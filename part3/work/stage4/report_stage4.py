"""Assemble Part 3 report material from verified local experiment results."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
ROOT = PROJECT / "results/part3"
STAGE4 = ROOT / "stage4-20261205"
METRICS = ("psnr_db", "ssim", "lpips_vgg")


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_file(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metric_tuple(row):
    return tuple(float(row[metric]) for metric in METRICS)


def score_cells(row):
    p, s, l = metric_tuple(row)
    return f"{p:.3f} | {s:.5f} | {l:.5f}"


def mean_difference(after, before):
    return tuple(a - b if a != b else 0 for a, b in zip(metric_tuple(after), metric_tuple(before), strict=True))


def delta_cells(after, before):
    p, s, l = mean_difference(after, before)
    return f"{p:+.3f} | {s:+.5f} | {l:+.5f}"


def verified_folder(name, *, full=False):
    directory = STAGE4 / name
    audit_path = directory / "audit.json"
    if audit_path.exists():
        audit = json_file(audit_path)
        if audit["status"] == "passed" and (not full or audit.get("through") == "full"):
            return directory, audit
    return None, None


def paired_stats(rows, group, start, end):
    split = {(row["mode"], int(row["model_round"]), row["image"]): row for row in rows}
    images = [row["image"] for row in rows if (row["mode"], int(row["model_round"])) == end]
    output = []
    for image in images:
        a, b = split[(*start, image)], split[(*end, image)]
        output.append({"comparison": group, "image": image,
                       **{f"delta_{m}": value for m, value in zip(METRICS, mean_difference(b, a), strict=True)},
                       "status_before": a["status"], "status_after": b["status"],
                       "coverage_before": a["contributor_coverage"], "coverage_after": b["contributor_coverage"]})
    return output


def outcomes(pairs):
    changes = [row["delta_psnr_db"] for row in pairs]
    return sum(i > 0 for i in changes), sum(i < 0 for i in changes), sum(i == 0 for i in changes)


def results_table(rows):
    lines = [
        "| 轮次 | PSNR ↑ | SSIM ↑ | LPIPS（VGG）↓ | 平均覆盖 | 黑帧 | 非黑低覆盖 | 渲染失败 | 更新秒 | 评测秒 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        update = f"{float(r['round_seconds']):.2f}" if r["round_seconds"] else "—"
        lines.append(f"| R{r['model_round']} | {score_cells(r)} | {float(r['mean_contributor_coverage']):.1%} "
                     f"| {r['black']} | {r['weak_nonblack']} | {r['render_failure']} | {update} | {float(r['eval_seconds']):.2f} |")
    return lines


def deltas_table(rows):
    lines = [
        "| 相邻轮次 | Δ PSNR（dB） | Δ SSIM | Δ LPIPS（VGG） |",
        "|---|---:|---:|---:|",
    ]
    for a, b in zip(rows, rows[1:]):
        lines.append(f"| R{a['model_round']}→R{b['model_round']} | {delta_cells(b, a)} |")
    return lines


def print_case(case, result_rows, arm, final_number):
    matches = [row for row in result_rows if row["mode"] == arm and int(row["model_round"]) == final_number]
    row = next(row for row in matches if row["image"] == case["image"])
    return f"{case['image']}（终轮 {float(row['psnr_db']):.2f} dB，变化 {float(case['psnr_delta_db']):+.2f} dB）"



def write_handoff(truck, extension, controls):
    readings = {
        "truck": csv_file(truck / "summary.csv"),
        "extension": csv_file(extension / "summary.csv"),
        "controls": csv_file(controls / "summary.csv"),
    }
    truck_id = readings["truck"][-1]["run_id"]
    extension_id = readings["extension"][-1]["run_id"]
    index = {(row["mode"], int(row["model_round"])): row for row in readings["controls"]}
    fixed_id, real_id, confidence_id = [index[mode, 2]["run_id"] for mode in ("fixed", "real", "confidence")]
    all_phases = {
        truck_id: ("setup", "round0", "eval0", "round1", "eval1", "round2", "eval2"),
        extension_id: ("round3", "eval3", "round4", "eval4"),
        real_id: ("round1", "eval1", "round2", "eval2"),
        confidence_id: ("round1", "eval1", "round2", "eval2"),
    }
    checkpoints, views, exits = 0, 0, 0
    for run_id, phases in all_phases.items():
        run = PROJECT / "runs/part3" / run_id
        for phase in phases:
            value = (run / f"{phase}.exit").read_text(encoding="ascii").strip()
            if value != "0":
                raise ValueError(f"{run_id}/{phase} changed exit status")
            exits += 1
            if phase.startswith("eval"):
                views += json_file(run / phase / "report.json")["count"]
            elif phase.startswith("round"):
                checkpoints += 1
    t0, _, t2 = readings["truck"]
    e0, _, e2, _, e4 = readings["extension"]
    fixed_r2, real_r2, confidence_r2 = [index[mode, 2] for mode in ("fixed", "real", "confidence")]
    difference = mean_difference(confidence_r2, fixed_r2)

    def checkpoints_in(run_id, model_rounds):
        return " · ".join(
            f"[R{number}](../../../runs/part3/{run_id}/round{number}/checkpoint.npz)"
            for number in model_rounds
        )

    lines = [
        "# Part 3 第四阶段交回协调会话",
        "",
        f"D 盘已核验 {exits} 个新阶段退出 0、{checkpoints} 份新检查点、{views} 条新逐图评测。"
        "等待协调会话最终核验。",
        "",
        "| 实验 | 正式运行与日志 | 检查点 | 审核 |",
        "|---|---|---|---|",
        f"| Truck（32 图） | [{truck_id}](../../../runs/part3/{truck_id}/) | "
        f"{checkpoints_in(truck_id, (0, 1, 2))} | [审核](truck/audit.json) |",
        f"| DL3DV-2 四轮（39 图） | [{extension_id}](../../../runs/part3/{extension_id}/) | "
        f"{checkpoints_in(extension_id, (3, 4))} | [审核](dl3dv2-fourround/audit.json) |",
        f"| DL3DV-2 真图续训 | [{real_id}](../../../runs/part3/{real_id}/) | "
        f"{checkpoints_in(real_id, (1, 2))} | [三组审核](dl3dv2-controls/audit.json) |",
        f"| DL3DV-2 可信度加权 | [{confidence_id}](../../../runs/part3/{confidence_id}/) | "
        f"{checkpoints_in(confidence_id, (1, 2))} | [实际权重](dl3dv2-controls/weights.csv) |",
        f"| DL3DV-2 固定权重补图（复用） | [{fixed_id}](../../../runs/part3/{fixed_id}/) | "
        f"{checkpoints_in(fixed_id, (0, 1, 2))} | [第三阶段审核](../{fixed_id}/audit.json) |",
        "",
        "各运行目录保存每阶段的日志、退出码、评测渲染和覆盖图。Truck R0 使用已冻结的训练图和 COLMAP 点云。"
        "四轮实验继承正式 R2，真图与可信度实验继承正式 R0。"
        f" [Truck 划分](../../../runs/part3/{truck_id}/local/frozen/split.json) · "
        "[第四阶段配置](../../../work/part3/stage4/protocol-stage4.json)",
        "",
        f"- Truck R2 相对 R0 增加 {mean_difference(t2, t0)[0]:.3f} dB。"
        "训练相机的方向异常集中在 19 个锚点，两轮均保留完整测试表。 [定性图](truck/same-view.png)",
        f"- DL3DV-2 R4 相对 R2 增加 {mean_difference(e4, e2)[0]:.3f} dB，相对 R0 增加 "
        f"{mean_difference(e4, e0)[0]:.3f} dB。SSIM 在 R1 后逐轮回落。 [五轮对比](dl3dv2-fourround/same-view.png)",
        f"- 可信度组 R2 相对固定权重组的 Δ PSNR、Δ SSIM 和 Δ LPIPS 分别为 "
        f"{difference[0]:+.3f} dB、{difference[1]:+.5f}、{difference[2]:+.5f}。"
        f"同预算真图组的 PSNR 最高（{float(real_r2['psnr_db']):.3f} dB）。"
        "四张监督图的 SHA-256 与固定组一致，可信度权重集中在 0.10 左右。 [三组对照](dl3dv2-controls/summary.csv)",
        "- Waymo 同一批 15 张黑帧在各轮仍计入均值。 [第三阶段汇总](../formal-v1-20261205/README.md)",
        "",
        "最终复核入口在本机 Ubuntu WSL。",
        "",
        "~~~bash",
        "cd /path/to/part3-project",
        "python3 -B work/part3/stage4/verify_stage4.py full",
        "~~~",
        "",
        "[完整报告素材](README.md) · [逐图终轮差值](paired-final.csv) · "
        "[配置与复跑命令](../../../work/part3/stage4/README.md)",
    ]
    (STAGE4 / "HANDOFF.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate():
    STAGE4.mkdir(parents=True, exist_ok=True)
    formal = csv_file(ROOT / "formal-v1-20261205/summary.csv")
    by_scene = defaultdict(list)
    for row in formal:
        by_scene[row["scene"]].append(row)
    truck, truck_audit = verified_folder("truck", full=True)
    truck_r0, _ = verified_folder("truck")
    lines = [
        "# Part 3 报告素材",
        "",
        "指标基于固定测试视角的全图 8 位 RGB。覆盖指 i3dgs 栅格化时有高斯贡献的像素比例。"
        "低于 70% 的非黑帧标为低覆盖。黑帧、低覆盖帧和渲染失败都进入均值。",
        "",
        "## 方法",
        "",
        "从无位姿稀疏重建的高斯与训练相机起步。选取两组训练锚点，分别插值虚拟相机的中心和旋转。"
        "每轮用前一轮模型渲染两个虚拟视角，以相邻真图为参考做单步 Difix 修复，再在固定相机下继续优化高斯。"
        "评测渲染直接由更新后的高斯生成。 [Difix3D+，Wu 等，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Wu_DIFIX3D_Improving_3D_Reconstructions_with_Single-Step_Diffusion_Models_CVPR_2025_paper.html)",
        "",
        "可信度实验采用每图标量权重，将同一渲染的两次参考条件修复之差作为敏感度。"
        "课程列出的工作使用双向可信度融合支持伪视角监督，其后续版本名为 AdaGS。"
        " [课程所引版本](https://arxiv.org/abs/2602.21535v1) · [AdaGS 修订版](https://arxiv.org/abs/2602.21535v2)",
        "",
        "## 跨场景两轮结果",
        "",
        "| 场景 | 测试图 | R0 PSNR / SSIM / LPIPS | R2 PSNR / SSIM / LPIPS | Δ PSNR（dB） |",
        "|---|---:|---:|---:|---:|",
    ]
    for scene in ("DL3DV-2", "Re10k-1", "Waymo-405841"):
        a, _, b = by_scene[scene]
        p0, s0, l0 = metric_tuple(a)
        p2, s2, l2 = metric_tuple(b)
        n_test = a["fixed_test_count"]
        lines.append(f"| {scene} | {n_test} | {p0:.3f} / {s0:.5f} / {l0:.5f} "
                     f"| {p2:.3f} / {s2:.5f} / {l2:.5f} | {p2-p0:+.3f} |")
    if truck:
        a, _, b = csv_file(truck / "summary.csv")
        p0, s0, l0 = metric_tuple(a)
        p2, s2, l2 = metric_tuple(b)
        lines.append(f"| Truck（补充） | {a['n_test']} | {p0:.3f} / {s0:.5f} / {l0:.5f} "
                     f"| {p2:.3f} / {s2:.5f} / {l2:.5f} | {p2-p0:+.3f} |")
    lines += [
        "",
        "Waymo 每轮都将同一批 15 张黑帧和 4 张非黑低覆盖帧计分。已有训练相机只覆盖前 41 帧，"
        "两个补图机位也在该段。R2 的全图平均增益为 0.063 dB。后段视角仍缺少几何覆盖。"
        " [第三阶段表格、逐图证据及失败样图](../formal-v1-20261205/README.md)",
        "",
        "## Truck 补充场景",
        "",
    ]
    paired = []
    if truck:
        summary = csv_file(truck / "summary.csv")
        rows = csv_file(truck / "per-view.csv")
        pairs = paired_stats(rows, "truck_r2_minus_r0", ("truck", 0), ("truck", 2))
        paired.extend(pairs)
        up, down, tied = outcomes(pairs)
        alignment = PROJECT / "runs/part3" / truck_audit["run_id"] / "local/eval/alignment.json"
        train_alignment = json_file(alignment)
        flipped = {int(Path(name).stem) for name in train_alignment["outlier_images"]}
        anchors = [int(Path(name).stem) for name in train_alignment["alignment_images"]]
        groups = defaultdict(list)
        for row in rows:
            frame = int(Path(row["image"]).stem)
            neighbor = min(anchors, key=lambda index: (abs(frame - index), index))
            groups[(neighbor in flipped, int(row["model_round"]))].append(float(row["psnr_db"]))
        case_text = "、".join(print_case(case, rows, "truck", 2) for case in csv_file(truck / "examples.csv"))
        lines += [
            f"训练候选先冻结，再注册 {truck_audit['registered']} 张。COLMAP 得到 {truck_audit['points']:,} 个点，"
            f"耗时 {truck_audit['sfm_seconds']:.1f} 秒。稳健 Sim(3) 使用 {truck_audit['alignment_inliers']} 个一致训练锚点，"
            f"内点中心 RMSE 为 {truck_audit['inlier_center_rmse']:.5f} 个参考坐标单位。其余 "
            f"{truck_audit['alignment_outliers']} 个训练锚点的方向误差接近 180°。同一批 32 张测试图中有 {up} 张 PSNR 上升、"
            f"{down} 张下降、{tied} 张持平。对照样图为 {case_text}。",
            "",
            "按帧号最近的训练锚点做事后分组。"
            f"靠近方向异常锚点的 {len(groups[True, 0])} 张测试图，平均 PSNR 从 {fmean(groups[True, 0]):.4f} "
            f"变为 {fmean(groups[True, 2]):.4f} dB。其余 {len(groups[False, 0])} 张从 {fmean(groups[False, 0]):.4f} "
            f"升至 {fmean(groups[False, 2]):.4f} dB。"
            "三轮的贡献覆盖均为 100%。第 217 帧的车门徽标和窗框边缘略清晰。第 81 帧中的车体、地面和背景仍严重混叠，"
            "终轮 PSNR 仅 9.91 dB。覆盖率只计像素是否有高斯贡献，无法反映这些结构错位。",
            "",
            *results_table(summary),
            "",
            *deltas_table(summary),
            "",
            "[逐轮数据](truck/summary.csv) · [逐图数据](truck/per-view.csv) · [测试对比](truck/same-view.png) · "
            "[R1 补图](truck/generation-r1.png) · [R2 补图](truck/generation-r2.png) · [审核](truck/audit.json)",
        ]
    elif truck_r0:
        baseline = csv_file(truck_r0 / "summary.csv")
        lines.extend(["R0 已在本机核验，包含 32 张固定测试图。两轮更新及其逐图数据待回传。", "",
                      *results_table(baseline), "", "[R0 逐图数据](truck/per-view.csv) · [R0 审核](truck/audit.json)"])
    else:
        lines.extend(["本机完成 60/60 张训练图的 COLMAP 注册并冻结 32 张测试图。"
                      "稳健对齐得到 41 个一致训练锚点，另外 19 个的方向误差接近 180°。"
                      "GPU 检查点和新指标待回传。"])
    alignment_figure = STAGE4 / "truck-camera-alignment.png"
    if alignment_figure.is_file():
        lines.extend(["", "[Truck 训练相机中心与方向误差](truck-camera-alignment.png)"])
    lines += ["", "## DL3DV-2 四轮结果", ""]
    extension, _ = verified_folder("dl3dv2-fourround")
    if extension:
        summary = csv_file(extension / "summary.csv")
        rows = csv_file(extension / "per-view.csv")
        pairs = paired_stats(rows, "dl3dv2_r4_minus_r2", ("extension", 2), ("extension", 4))
        paired.extend(pairs)
        up, down, tied = outcomes(pairs)
        cases = csv_file(extension / "examples.csv")
        case_text = "、".join(print_case(case, rows, "extension", 4) for case in cases)
        gap = defaultdict(list)
        for row in rows:
            frame = int(Path(row["image"]).stem.split("_")[-1])
            if 92 < frame < 212:
                gap[int(row["model_round"])].append(float(row["psnr_db"]))
        lines += [
            f"从正式 R2 分支续跑两个闭环。R4 相对 R2 有 {up} 张 PSNR 上升、{down} 张下降、{tied} 张持平。"
            f"后两轮各增加 {float(summary[3]['delta_psnr_db']):.3f} 和 {float(summary[4]['delta_psnr_db']):.3f} dB，"
            "均值增益逐轮缩小。SSIM 在 R1 达到最高，随后三轮连续下降。LPIPS 每轮下降。",
            "",
            f"对照样图为 {case_text}。第 305 帧路面边缘的绿色模糊带变窄。第 169 帧的花盆支架仍粘连，"
            "路面亮斑在后两轮扩大。"
            f"锚点 92 与 212 之间的 {len(gap[0])} 张测试图从 R0 的 {fmean(gap[0]):.3f} "
            f"到 R4 的 {fmean(gap[4]):.3f} dB，该段收益有限。R0 的评测耗时有记录，"
            "原 Part 2 Sparse 重建耗时 74 秒。更新耗时含加载检查点、渲染、修复、训练与更新后渲染。",
            "",
            *results_table(summary),
            "",
            *deltas_table(summary),
            "",
            "[逐轮结果](dl3dv2-fourround/summary.csv) · [逐图结果](dl3dv2-fourround/per-view.csv) · "
            "[R0–R4 同机位](dl3dv2-fourround/same-view.png) · [R3 补图](dl3dv2-fourround/generation-r3.png) · "
            "[R4 补图](dl3dv2-fourround/generation-r4.png) · [审核](dl3dv2-fourround/audit.json)",
        ]
    else:
        lines.append("正式 R0–R2 的 39 张逐轮测试图已核验，R3 和 R4 待回传。 [正式逐图结果](../formal-v1-20261205/per-view.csv)")
    lines += ["", "## DL3DV-2 可信度对照", ""]
    controls, _ = verified_folder("dl3dv2-controls")
    if controls:
        summary = csv_file(controls / "summary.csv")
        rows = csv_file(controls / "per-view.csv")
        index = {(row["mode"], int(row["model_round"])): row for row in summary}
        lines += [
            "三组共享同一 R0、8 张真实锚点、每轮 120 步和 39 张测试图。每轮重置 Adam。"
            "两组补图的左参考修复监督逐字节一致，可信度组用右参考再次修复同一个原始渲染。"
            "令 d 为左右修复的全图 RGB MAE 除以 255，实际补图权重取 max(0.02, 0.2 exp(−d/0.08))。"
            "可信度组 R2 的监督来自固定组 R1 渲染，模型更新从可信度组自己的 R1 继续。",
            "",
            "| 训练设置 | 轮次 | 测试 PSNR ↑ | SSIM ↑ | LPIPS（VGG）↓ | 平均覆盖 | 黑帧 / 低覆盖 / 失败 | 更新秒 | 评测秒 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        display_names = {"real": "仅真图", "fixed": "固定权重补图", "confidence": "可信度加权"}
        for mode in ("real", "fixed", "confidence"):
            for number in (0, 1, 2):
                row = index[(mode, number)]
                update = f"{float(row['round_seconds']):.2f}" if row["round_seconds"] else "—"
                lines.append(f"| {display_names[mode]} | R{number} | {score_cells(row)} "
                             f"| {float(row['mean_contributor_coverage']):.1%} "
                             f"| {row['black']} / {row['weak_nonblack']} / {row['render_failure']} "
                             f"| {update} | {float(row['eval_seconds']):.2f} |")
        lines += ["", "| R2 对照 | Δ PSNR（dB） | Δ SSIM | Δ LPIPS（VGG） | PSNR 上升 / 下降 / 持平 |",
                  "|---|---:|---:|---:|---:|"]
        for treatment, baseline in (("fixed", "real"), ("confidence", "fixed"), ("confidence", "real")):
            pairs = paired_stats(rows, f"{treatment}_minus_{baseline}_r2", (baseline, 2), (treatment, 2))
            paired.extend(pairs)
            up, down, same = outcomes(pairs)
            lines.append(f"| {display_names[treatment]} vs {display_names[baseline]} | "
                         f"{delta_cells(index[treatment, 2], index[baseline, 2])} | {up} / {down} / {same} |")
        weights = csv_file(controls / "weights.csv")
        ranges = [float(row["weight"]) for row in weights]
        cases = csv_file(controls / "examples.csv")
        case_text = "、".join(print_case(case, rows, "confidence", 2) for case in cases)
        conf = index["confidence", 2]
        real = index["real", 2]
        fixed = index["fixed", 2]
        fixed_difference = mean_difference(conf, fixed)
        real_difference = mean_difference(conf, real)
        lines += [
            "",
            f"第二轮中，真图组的 PSNR 和 SSIM 最高。可信度组比固定权重组高 {fixed_difference[0]:.3f} dB，"
            f"比真图组低 {abs(real_difference[0]):.3f} dB。真图组和可信度组的 LPIPS 均约为 "
            f"{float(real['lpips_vgg']):.5f}。本次等步数对照支持继续训练本身带来的收益。"
            "补图组每步还要渲染一个虚拟视角，实测整轮更新耗时高于仅真图组。",
            "",
            f"四张补图的实际权重在 {min(ranges):.3f}–{max(ranges):.3f}，平均 {fmean(ranges):.4f}，"
            "约为固定权重 0.2 的一半。各张之间的权重差很小，整体降权与按图分配权重的作用在本设计中耦合。"
            "结论限于 DL3DV-2、两个机位和一次固定种子运行。",
            "",
            "第二轮的左右修复差异集中在花盆边缘、支架和路面接缝。"
            f"测试样图为 {case_text}，变化相对固定权重组 R2。"
            "第 161 帧的路面亮斑在可信度组减弱，花盆支架仍模糊。"
            "左右图差度量对参考条件的敏感性，几何效果由固定测试视角检查。",
            "",
            "[逐轮表](dl3dv2-controls/summary.csv) · [逐图表](dl3dv2-controls/per-view.csv) · "
            "[实际权重](dl3dv2-controls/weights.csv) · [测试样图](dl3dv2-controls/same-view.png) · "
            "[R1 左右修复](dl3dv2-controls/confidence-r1.png) · [R2 左右修复](dl3dv2-controls/confidence-r2.png) · "
            "[审核](dl3dv2-controls/audit.json)",
        ]
    else:
        lines.append("固定权重组已验收。真图续训和可信度加权两组待回传，右参考的修复结果和实际权重待核验。")
    lines += ["", "[第四阶段复跑命令和运行编号](../../../work/part3/stage4/README.md)"]
    if paired:
        write_csv(STAGE4 / "paired-final.csv", paired)
        lines.append("[固定视角的终轮指标差值](paired-final.csv)")
    metric_figures = [(name, name + "/metrics.png") for name in ("truck", "dl3dv2-fourround", "dl3dv2-controls")
                      if (STAGE4 / name / "metrics.png").is_file()]
    if metric_figures:
        labels = {"truck": "Truck 指标趋势", "dl3dv2-fourround": "DL3DV-2 四轮指标趋势",
                  "dl3dv2-controls": "DL3DV-2 对照指标趋势"}
        lines.append(" · ".join(f"[{labels[name]}]({path})" for name, path in metric_figures))
    (STAGE4 / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if truck and extension and controls:
        write_handoff(truck, extension, controls)
    print(f"PART3_REPORT_READY truck={bool(truck)} extension={bool(extension)} controls={bool(controls)}")


if __name__ == "__main__":
    generate()
