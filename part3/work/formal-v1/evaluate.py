"""Evaluate each checkpoint with the Part 2 rasterizer and fixed test cameras."""

import csv
import math
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from fused_ssim import fused_ssim
from PIL import Image

from common import (
    METRICS, check_sha256, checkpoint_for, read_json, safe_value, score_difference, sha256,
    write_csv, write_json,
)
from cuda_budget import finish_gpu, start_gpu
from inputs import open_image


class InvalidRaster(RuntimeError):
    """The rasterizer returned invalid pixels for a particular camera."""


class Part2Renderer:
    def __init__(self, arrays, intrinsics, size, sh_degree):
        self.width, self.height = size
        fx, fy, cx, cy = intrinsics
        self.tanx, self.tany = self.width / (2 * fx), self.height / (2 * fy)
        self.sh_degree = sh_degree

        # Preserves Part 2's getProjectionMatrix + set_reference_projection pixel convention.
        ndc_x, ndc_y = 2 * (cx + 0.5) / self.width - 1, 2 * (cy + 0.5) / self.height - 1
        near, far = 0.01, 10000.0
        self.projection = torch.tensor([
            [1 / self.tanx, 0, ndc_x, 0], [0, 1 / self.tany, ndc_y, 0],
            [0, 0, far / (far - near), -(far * near) / (far - near)], [0, 0, 1, 0],
        ], dtype=torch.float32, device="cuda").T.contiguous()

        # Every archived Sparse Gaussian is an active root/leaf. The hierarchy cut is empty.
        params = {name: torch.from_numpy(np.ascontiguousarray(value)).cuda() for name, value in arrays.items()}
        self.xyz, self.dc, self.sh = params["means"], params["sh0"], params["shN"]
        self.scales = params["log_scales"].exp()
        self.rotations = F.normalize(params["quats_wxyz"], dim=-1)
        self.opacity = params["opacity_logits"].sigmoid()[:, None]
        self.means2d, self.bg = torch.zeros_like(self.xyz), torch.zeros(3, device="cuda")

    def __call__(self, world_to_camera):
        view = torch.tensor(world_to_camera, dtype=torch.float32, device="cuda").T.contiguous()
        centre = -(view[:3, :3] @ view[3, :3])
        settings = GaussianRasterizationSettings(
            image_height=self.height, image_width=self.width, tanfovx=self.tanx, tanfovy=self.tany,
            bg=self.bg, scale_modifier=1.0, projmatrix=self.projection, sh_degree=self.sh_degree,
            campos=centre, prefiltered=False, debug=False,
        )
        rgb, _, contributor, _ = GaussianRasterizer(settings)(
            self.xyz, self.means2d, self.opacity, self.dc, self.sh, self.scales, self.rotations, view,
        )
        if rgb.shape != (3, self.height, self.width) or contributor.shape != (2, self.height, self.width):
            raise InvalidRaster(f"Unexpected raster buffers: {rgb.shape}, {contributor.shape}")
        if not torch.isfinite(rgb).all().item():
            raise InvalidRaster("Nonfinite RGB pixels")
        pixels = rgb.clamp(0, 1).mul(255).round().to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
        return pixels, (contributor[0] >= 0).cpu().numpy()


def score(pixels, truth, lpips_vgg):
    pred = (torch.from_numpy(pixels).to("cuda").permute(2, 0, 1)[None].float() / 255).contiguous()
    expected = (torch.from_numpy(truth).to("cuda").permute(2, 0, 1)[None].float() / 255).contiguous()
    psnr = 10 * torch.log10(1 / F.mse_loss(pred, expected)).item()
    ssim = fused_ssim(pred, expected, padding="same", train=False).item()
    perceptual = lpips_vgg(pred, expected, normalize=True).item()
    if math.isnan(psnr) or psnr == -math.inf or not math.isfinite(ssim) or not math.isfinite(perceptual):
        raise RuntimeError("Nonfinite full-image metric")
    return {"psnr_db": psnr, "ssim": ssim, "lpips_vgg": perceptual}


def baseline_comparison(eval_input, config, rows, out):
    source = eval_input / "part2-per-view.csv"
    check_sha256(source, config["part2_scores_sha256"])
    with source.open(encoding="utf-8", newline="") as stream:
        references = list(csv.DictReader(stream))

    deltas = []
    for row, archived in zip(rows, references, strict=True):
        name = row["image"]
        if name != archived["image"]:
            raise ValueError("Part 2 reference scores are out of test-list order")
        path = eval_input / "part2-render" / name
        check_sha256(path, config["part2_render_sha256"][name])
        before = np.array(open_image(path, config["size"]), dtype=np.int16)
        current = np.array(open_image(out / "render" / name, config["size"]), dtype=np.int16)
        mae = float(np.abs(current - before).mean())
        deltas.append({
            "image": name, "mae_8bit": mae, "exact_rgb": int(np.array_equal(current, before)),
            "part2_black": int(not before.any()), "r0_black": row["black_rgb"],
            **{metric: score_difference(row[metric], float(archived[metric])) for metric in METRICS},
        })

    tolerance = config["settings"]["baseline_tolerances"]
    largest = {key: max(row[key] for row in deltas) for key in tolerance}
    archive_black = sum(row["part2_black"] for row in deltas)
    r0_black = sum(row["r0_black"] for row in deltas)
    passes = (
        all(largest[key] <= tolerance[key] for key in tolerance)
        and not any(row["status"] == "render_failure" for row in rows)
        and all(row["part2_black"] == row["r0_black"] for row in deltas)
    )
    result = {
        "status": "passed" if passes else "failed",
        "matched_views": len(deltas), "identical_rgb_views": sum(row["exact_rgb"] for row in deltas),
        "part2_black": archive_black, "r0_black": r0_black, "tolerances": tolerance,
        "max_differences": {name: safe_value(value) for name, value in largest.items()},
    }
    write_csv(out / "vs-part2.csv", deltas)
    write_json(out / "vs-part2.json", result)
    return result


@torch.no_grad()
def evaluate(number, project, bundle, run, out):
    train, inputs = bundle / "train", bundle / "eval"
    train_config = read_json(train / "config.json")
    config = read_json(inputs / "config.json")
    if any(config[key] != train_config[key] for key in ("scene", "size", "part2_run")):
        raise ValueError("Evaluation inputs refer to a different Sparse run")
    names = list(config["test_images_sha256"])
    if names != list(config["cameras_world_to_model_camera"]):
        raise ValueError("Test poses are out of fixed test-list order")
    if set(names) & set(train_config["training_images_sha256"]):
        raise ValueError("An evaluation image is also present in the real training allowlist")

    settings = config["settings"]
    setup_path = project / "work/formal-v1-eval/verified.json"
    setup = read_json(setup_path)
    if (setup["i3dgs_source_sha256"], setup["vgg_sha256"]) != (settings["i3dgs_source_sha256"], settings["vgg_sha256"]):
        raise ValueError("Prepared evaluation dependencies differ from the formal protocol")
    vgg_weight = Path(torch.hub.get_dir()) / "checkpoints/vgg16-397923af.pth"
    check_sha256(vgg_weight, settings["vgg_sha256"])
    if version("lpips") != settings["lpips_version"] or version("scipy") != settings["scipy_version"]:
        raise RuntimeError("Evaluation wheel versions differ from the formal protocol")

    started = perf_counter()
    gpu = start_gpu(train_config["budget"])
    arrays, checkpoint = checkpoint_for(run, train, number)
    render = Part2Renderer(arrays, config["intrinsics_i3dgs"], config["size"], train_config["sh_degree"])
    perceptual = lpips.LPIPS(net="vgg", version="0.1", verbose=False).cuda().eval()
    (out / "render").mkdir()
    (out / "coverage").mkdir()
    rows = []
    width, height = config["size"]
    for index, name in enumerate(names, 1):
        path = inputs / "images" / name
        check_sha256(path, config["test_images_sha256"][name])
        truth = np.array(open_image(path, config["size"]), dtype=np.uint8)
        failure = ""
        try:
            pixels, contributor = render(config["cameras_world_to_model_camera"][name])
        except (InvalidRaster, torch.OutOfMemoryError) as err:
            torch.cuda.empty_cache()
            failure = " ".join(str(err).splitlines())
            pixels = np.zeros((height, width, 3), dtype=np.uint8)
            contributor = np.zeros((height, width), dtype=bool)

        Image.fromarray(pixels).save(out / "render" / name)
        Image.fromarray(contributor.astype(np.uint8) * 255).save(out / "coverage" / name)
        cover = float(contributor.mean())
        black = not pixels.any()
        if failure:
            status = "render_failure"
        elif black:
            status = "black"
        elif cover < settings["weak_coverage_threshold"]:
            status = "weak_coverage"
        else:
            status = "ok"
        rows.append({
            "image": name, **score(pixels, truth, perceptual), "status": status,
            "black_rgb": int(black), "contributor_coverage": cover, "error": failure,
        })
        if status != "ok" or index == len(names) or index % 10 == 0:
            print(f"EVAL{number} {index}/{len(names)} {name} {status} coverage={cover:.4f} {failure}".rstrip())

    write_csv(out / "per-view.csv", rows)
    report = {
        "status": "passed", "scene": config["scene"], "run_id": run.name, "model_round": number,
        "checkpoint": checkpoint, "count": len(rows), "part2_eval": config["part2_eval"],
        "alignment_sha256": config["alignment_sha256"], "eval_config_sha256": sha256(inputs / "config.json"),
        "vgg_sha256": settings["vgg_sha256"], "i3dgs_source_sha256": settings["i3dgs_source_sha256"],
        "metric_setup": "Full-frame 8-bit RGB PSNR; fused SSIM (same padding); LPIPS VGG v0.1 normalized from [0,1]",
        "coverage": "Share of pixels with a foremost contributing Gaussian in the Part 2 rasterizer",
        "counts": {status: sum(row["status"] == status for row in rows)
                   for status in ("ok", "weak_coverage", "black", "render_failure")},
        "scores": {metric: safe_value(float(np.mean([row[metric] for row in rows]))) for metric in METRICS},
        "per_view_sha256": sha256(out / "per-view.csv"),
        "gpu": finish_gpu(gpu), "seconds": perf_counter() - started,
    }
    if number == 0:
        gate = baseline_comparison(inputs, config, rows, out)
        report["status"] = gate["status"]
        report["vs_part2"] = gate
        largest = gate["max_differences"]
        print(f"PART2_MATCH {gate['status']} exact={gate['identical_rgb_views']}/{len(rows)} "
              f"max_mae8={largest['mae_8bit']} max_dpsnr={largest['psnr_db']} "
              f"max_dssim={largest['ssim']} max_dlpips={largest['lpips_vgg']} "
              f"black={gate['part2_black']}/{gate['r0_black']}")
    write_json(out / "report.json", report)
    if report["status"] != "passed":
        raise SystemExit("R0 did not reproduce the fixed Part 2 Sparse baseline; see vs-part2.csv")
    metrics = " ".join(f"{key}={value}" for key, value in report["scores"].items())
    print(f"EVAL{number}_OK {run.name} n={len(rows)} {metrics} "
          f"black={report['counts']['black']} weak={report['counts']['weak_coverage']} "
          f"failed={report['counts']['render_failure']}")


if __name__ == "__main__":
    evaluate(int(sys.argv[1]), *(Path(value) for value in sys.argv[2:]))
