"""Import, update and re-render the DL3DV-2 Sparse scene on the Part 3 GPU."""

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import gsplat
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from inputs import (
    check_sha256, inspect_bundle, open_image, read_checkpoint, read_json, rgb_error,
    sha256, write_checkpoint, write_json,
)


def cuda_parameters(arrays):
    return torch.nn.ParameterDict({
        name: torch.nn.Parameter(torch.from_numpy(value).cuda())
        for name, value in arrays.items()
    })


def cuda_camera(camera):
    view = torch.tensor(camera["world_to_camera"], dtype=torch.float32, device="cuda")
    intrinsics = torch.tensor(camera["K_gsplat"], dtype=torch.float32, device="cuda")
    return view[None], intrinsics[None], *camera["size"]


def rasterize(parameters, camera, config):
    view, intrinsics, width, height = camera
    rgb, alpha, _ = gsplat.rasterization(
        means=parameters["means"], quats=F.normalize(parameters["quats_wxyz"], dim=-1),
        scales=parameters["log_scales"].exp(), opacities=parameters["opacity_logits"].sigmoid(),
        colors=torch.cat((parameters["sh0"], parameters["shN"]), dim=1),
        viewmats=view, Ks=intrinsics, width=width, height=height,
        sh_degree=config["sh_degree"], **config["raster"],
    )
    if rgb.shape != (1, height, width, 3) or alpha.shape != (1, height, width, 1):
        raise RuntimeError(f"Unexpected gsplat RGB and alpha shapes: {rgb.shape}, {alpha.shape}")
    return rgb[0], alpha[0, :, :, 0]


def to_tensor(image):
    return torch.tensor(np.array(image), dtype=torch.float32, device="cuda").div_(255)


def to_image(tensor):
    return Image.fromarray(tensor.clamp(0, 1).mul(255).round().byte().cpu().numpy())


@torch.no_grad()
def render_pngs(parameters, camera, config, rgb_path, alpha_path):
    rgb, alpha = rasterize(parameters, cuda_camera(camera), config)
    if not torch.isfinite(rgb).all().item() or not torch.isfinite(alpha).all().item():
        raise RuntimeError("gsplat returned nonfinite RGB or alpha")
    coverage = (alpha >= config["sanity"]["alpha_threshold"]).float().mean().item()
    image = to_image(rgb)
    if coverage < config["sanity"]["min_alpha_coverage"] or not np.asarray(image).std():
        raise RuntimeError(f"Render has too little alpha coverage or constant RGB: {rgb_path.name}, {coverage:g}")
    image.save(rgb_path)
    to_image(alpha).save(alpha_path)
    return image, {"alpha_coverage": coverage, "mean_alpha": alpha.mean().item()}


def save_comparison(rows, destination):
    width, height = rows[0][0][1].size
    padding, label_height = 8, 24
    sheet = Image.new("RGB", (len(rows[0]) * (width + padding) + padding,
                              len(rows) * (height + label_height + padding) + padding), "#f4f4f4")
    draw = ImageDraw.Draw(sheet)
    for j, row in enumerate(rows):
        y = padding + j * (height + label_height + padding)
        for i, (label, image) in enumerate(row):
            x = padding + i * (width + padding)
            draw.text((x, y + 4), label, fill="#202020")
            sheet.paste(image, (x, y + label_height))
    sheet.save(destination)


def gradient_norms(parameters):
    norms = {}
    for name, value in parameters.items():
        if value.grad is None:
            raise RuntimeError(f"Missing gradient for {name}")
        norm = value.grad.norm().item()
        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError(f"Invalid gradient norm for {name}: {norm:g}")
        norms[name] = norm
    return norms


def parameter_changes(before, after):
    return {
        name: {
            "changed_values": int(np.count_nonzero(after[name] != value)),
            "mean_abs_change": float(np.abs(after[name] - value).mean()),
            "max_abs_change": float(np.abs(after[name] - value).max()),
        }
        for name, value in before.items()
    }


class Pilot:
    def __init__(self, project, bundle, run):
        self.project = project
        self.bundle = bundle
        self.run = run
        self.config = read_json(bundle / "config.json")
        self.config_sha = sha256(bundle / "config.json")
        self.scripts = {name: sha256(bundle / name) for name in ("inputs.py", "pilot.py", "run.sh")}
        self.size = self.config["size"]

    def training_path(self, name):
        path = self.bundle / "train" / name
        check_sha256(path, self.config["training_images_sha256"][name])
        return path

    def artifact(self, stage, path):
        return {"path": f"{stage}/{path.name}", "sha256": sha256(path)}

    def verified_path(self, record):
        path = self.run / record["path"]
        check_sha256(path, record["sha256"])
        return path

    def saved_report(self, stage):
        path = self.run / stage / "report.json"
        report = read_json(path)
        if (report["status"], report["stage"], report["run_id"], report["config_sha256"], report["scripts_sha256"]) != (
            "passed", stage, self.run.name, self.config_sha, self.scripts,
        ):
            raise ValueError(f"Incompatible stage report: {path}")
        return report

    def from_checkpoint(self, record, model_round, cameras_sha, parent_sha):
        expected = (f"round{model_round}/checkpoint.npz", model_round, self.config_sha, cameras_sha, parent_sha)
        actual = tuple(record[key] for key in (
            "path", "model_round", "config_sha256", "cameras_sha256", "parent_checkpoint_sha256",
        ))
        if actual != expected:
            raise ValueError(f"Checkpoint is not the expected round {model_round} model")
        return read_checkpoint(self.run / record["path"], record, self.config)

    def round0(self, out):
        config = self.config
        arrays, cameras, gaussians = inspect_bundle(self.bundle, config)
        local_path = self.bundle / "local-inputs.json"
        local = read_json(local_path)
        overlap = local["anchor_image_overlap"]
        if (local["status"] != "passed" or local["run_id"] != self.run.name or local["config_sha256"] != self.config_sha
                or gaussians["parameter_sha256"] != local["gaussians"]["parameter_sha256"]
                or overlap["anchors"] != cameras["virtual"]["anchors"] or overlap["fundamental_matrix_inliers"] < 8):
            raise ValueError("Local preflight report does not describe the staged inputs")
        cameras["virtual"]["anchor_image_overlap"] = overlap
        write_json(out / "cameras.json", cameras)
        manifest = self.artifact("round0", out / "cameras.json")
        checkpoint_path = out / "checkpoint.npz"
        checkpoint = write_checkpoint(checkpoint_path, arrays, config, 0, None, self.config_sha, manifest["sha256"])
        parameters = cuda_parameters(read_checkpoint(checkpoint_path, checkpoint, config))
        rows, views = [], {}
        real_cameras = cameras["estimated_training"]
        for name in config["virtual"]["anchors"]:
            stem = Path(name).stem
            truth_path = out / f"{stem}_real.png"
            rgb_path = out / f"{stem}_rgb.png"
            alpha_path = out / f"{stem}_alpha.png"
            shutil.copyfile(self.training_path(name), truth_path)
            truth = open_image(truth_path, self.size)
            rendered, coverage = render_pngs(parameters, real_cameras[name], config, rgb_path, alpha_path)
            error = rgb_error(rendered, truth)
            print(f"{name} round0 PSNR={error['psnr_db']} alpha_coverage={coverage['alpha_coverage']:.4f}")
            if error["psnr_db"] is not None and error["psnr_db"] < config["sanity"]["min_psnr_db"]:
                raise RuntimeError(f"Same-view import check failed for {name}; inspect pose, SH and scale conversion")
            views[name] = {
                "truth": self.artifact("round0", truth_path), "rgb": self.artifact("round0", rgb_path),
                "alpha": self.artifact("round0", alpha_path), **coverage, **error,
            }
            rows.append([(f"{name} | real", truth), ("Round 0 | reloaded checkpoint", rendered)])
        comparison = out / "training_comparison.png"
        save_comparison(rows, comparison)
        name = config["virtual"]["reference"]
        rgb, _ = rasterize(parameters, cuda_camera(real_cameras[name]), config)
        loss = F.l1_loss(rgb, to_tensor(open_image(self.training_path(name), self.size)))
        loss.backward()
        return {
            "source_files_sha256": config["source_files_sha256"],
            "training_images_sha256": config["training_images_sha256"],
            "local_inputs_sha256": sha256(local_path),
            "gaussians": gaussians, "cameras": manifest, "checkpoint": checkpoint, "same_views": views,
            "training_comparison": self.artifact("round0", comparison),
            "backward_check": {"training_image": name, "loss_l1": loss.item(), "gradient_l2": gradient_norms(parameters)},
            "summary": {
                "checkpoint": checkpoint["path"], "gaussians": gaussians["leaf_nodes"], "cameras": len(real_cameras),
                "psnr_db": {name: row["psnr_db"] for name, row in views.items()},
            },
        }

    def restore(self, source, reference):
        spec = self.config["difix"]
        root = self.project / "src/Difix3D/src"
        weights = self.project / "weights/difix_ref" / spec["model_revision"]
        if not (root / "pipeline_difix.py").is_file() or not (weights / "model_index.json").is_file():
            raise FileNotFoundError("The accepted Difix3D+ source or local checkpoint is missing")
        sys.path.insert(0, str(root))
        from pipeline_difix import DifixPipeline

        print(f"Loading Difix3D+ from {weights.relative_to(self.project)}")
        dtype = torch.float16
        pipe = DifixPipeline.from_pretrained(
            str(weights), torch_dtype=dtype, local_files_only=True, use_safetensors=True, trust_remote_code=True,
        ).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        width, height = self.size
        if source.size != reference.size or source.size != (width, height) or any(
            size % pipe.vae_scale_factor for size in (width, height)
        ):
            raise ValueError("Render, reference and camera dimensions must agree with the Difix VAE stride")
        generator = torch.Generator(device="cuda").manual_seed(spec["seed"])
        torch.cuda.synchronize()
        start = perf_counter()
        with torch.inference_mode():
            restored = pipe(
                spec["prompt"], image=source, ref_image=reference,
                height=height, width=width, num_inference_steps=1, timesteps=[spec["timestep"]],
                guidance_scale=spec["guidance_scale"], generator=generator,
            ).images[0]
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        if restored.mode != "RGB" or restored.size != (width, height) or not np.asarray(restored).std():
            raise RuntimeError(f"Unexpected Difix output: {restored.mode} {restored.size}")
        return restored, {
            **spec, "model": "nvidia/difix_ref", "dtype": "float16", "inference_steps": 1,
            "vae_scale_factor": pipe.vae_scale_factor, "inference_seconds": elapsed,
            "size": [width, height], "pipeline_sha256": sha256(root / "pipeline_difix.py"),
        }

    def generate(self, stage, out, parameters, camera, manifest, checkpoint):
        print(f"{stage} virtual render from {checkpoint['path']} SHA-256 {checkpoint['sha256']}")
        raw_path = out / "virtual_raw.png"
        alpha_path = out / "virtual_alpha.png"
        reference_path = out / "difix_reference.png"
        repaired_path = out / "virtual_repaired.png"
        source, coverage = render_pngs(parameters, camera, self.config, raw_path, alpha_path)
        shutil.copyfile(self.training_path(camera["reference"]), reference_path)
        reference = open_image(reference_path, self.size)
        repaired, difix = self.restore(source, reference)
        change = rgb_error(repaired, source)
        if change["mae_8bit"] <= 0:
            raise RuntimeError("Difix returned an unchanged virtual image")
        repaired.save(repaired_path)
        comparison = out / "virtual_comparison.png"
        save_comparison([[
            ("Virtual | gsplat render", source), ("Virtual | Difix3D+ repair", repaired),
            (f"{camera['reference']} | reference", reference),
        ]], comparison)
        return {
            "input_checkpoint": checkpoint,
            "cameras_sha256": manifest["sha256"], "virtual_camera_key": "virtual",
            "reference_name": camera["reference"], "reference": self.artifact(stage, reference_path),
            "raw": self.artifact(stage, raw_path), "alpha": self.artifact(stage, alpha_path),
            "repaired": self.artifact(stage, repaired_path), "comparison": self.artifact(stage, comparison),
            "repair_vs_raw": change, "render_statistics": coverage, "difix": difix,
        }

    def train(self, parameters, cameras, repaired_path):
        config = self.config
        spec = config["training"]
        weight = spec["pseudo_weight"]
        real_cameras = cameras["estimated_training"]
        if not 0 < weight < 1 or spec["steps"] < len(real_cameras):
            raise ValueError("Training must use all estimated real views and a lower weight for the virtual view")
        real_views = [
            (name, cuda_camera(camera), to_tensor(open_image(self.training_path(name), self.size)))
            for name, camera in real_cameras.items()
        ]
        virtual_camera = cuda_camera(cameras["virtual"])
        virtual_target = to_tensor(open_image(repaired_path, self.size))
        optimizer = torch.optim.Adam([
            {"params": [value], "lr": spec["learning_rates"][name]} for name, value in parameters.items()
        ])
        history = []
        first_gradients = None
        for index in range(spec["steps"]):
            optimizer.zero_grad(set_to_none=True)
            name, real_camera, target = real_views[index % len(real_views)]
            real_prediction, _ = rasterize(parameters, real_camera, config)
            virtual_prediction, _ = rasterize(parameters, virtual_camera, config)
            real_l1 = F.l1_loss(real_prediction, target)
            virtual_l1 = F.l1_loss(virtual_prediction, virtual_target)
            loss = (real_l1 + weight * virtual_l1) / (1 + weight)
            value = loss.item()
            if not math.isfinite(value):
                raise RuntimeError(f"Training loss is not finite at step {index + 1}")
            loss.backward()
            if index == 0:
                first_gradients = gradient_norms(parameters)
            optimizer.step()
            history.append({"step": index + 1, "real_image": name, "real_l1": real_l1.item(),
                            "virtual_l1": virtual_l1.item(), "loss": value})
            print(f"round1 step {index + 1}/{spec['steps']} real={name} "
                  f"real_l1={real_l1.item():.6f} virtual_l1={virtual_l1.item():.6f} loss={value:.6f}")
        return {
            **spec, "real_weight": 1.0, "optimizer": "Adam", "optimizer_initial_state": "empty",
            "loss": "(mean absolute RGB real error + pseudo_weight * mean absolute RGB virtual error) / (1 + pseudo_weight)",
            "first_step_gradient_l2": first_gradients, "history": history,
        }

    def round1(self, out):
        baseline = self.saved_report("round0")
        manifest, source_ckpt = baseline["cameras"], baseline["checkpoint"]
        cameras = read_json(self.verified_path(manifest))
        arrays = self.from_checkpoint(source_ckpt, 0, manifest["sha256"], None)
        parameters = cuda_parameters(arrays)
        generation = self.generate("round1", out, parameters, cameras["virtual"], manifest, source_ckpt)
        training = self.train(parameters, cameras, out / "virtual_repaired.png")
        training["pseudo_target"] = generation["repaired"]
        trained = {name: value.detach().cpu().numpy() for name, value in parameters.items()}
        changes = parameter_changes(arrays, trained)
        if not any(row["changed_values"] for row in changes.values()):
            raise RuntimeError("The Gaussian parameters did not change during training")
        checkpoint_path = out / "checkpoint.npz"
        checkpoint = write_checkpoint(checkpoint_path, trained, self.config, 1, source_ckpt["sha256"],
                                      self.config_sha, manifest["sha256"])
        reloaded = cuda_parameters(read_checkpoint(checkpoint_path, checkpoint, self.config))
        rows, views = [], {}
        for name, previous in baseline["same_views"].items():
            stem = Path(name).stem
            truth = open_image(self.verified_path(previous["truth"]), self.size)
            before = open_image(self.verified_path(previous["rgb"]), self.size)
            rgb_path, alpha_path = out / f"{stem}_rgb.png", out / f"{stem}_alpha.png"
            after, coverage = render_pngs(reloaded, cameras["estimated_training"][name], self.config, rgb_path, alpha_path)
            views[name] = {
                "truth": previous["truth"], "rgb": self.artifact("round1", rgb_path),
                "alpha": self.artifact("round1", alpha_path), **coverage, **rgb_error(after, truth),
                "vs_round0_rgb": rgb_error(after, before),
            }
            rows.append([(f"{name} | real", truth), ("Round 0", before), ("Round 1 | reloaded checkpoint", after)])
        comparison = out / "training_comparison.png"
        save_comparison(rows, comparison)
        return {
            "cameras": manifest, "generation": generation, "training": training, "checkpoint": checkpoint,
            "parameter_changes": changes, "reloaded_checkpoint_sha256": checkpoint["sha256"],
            "same_views_from_reloaded_checkpoint": views, "training_comparison": self.artifact("round1", comparison),
            "summary": {
                "checkpoint": checkpoint["path"], "reloaded_sha256": checkpoint["sha256"],
                "steps": training["steps"], "pseudo_weight": training["pseudo_weight"],
                "repair_mae_8bit": generation["repair_vs_raw"]["mae_8bit"],
            },
        }

    def round2(self, out):
        baseline = self.saved_report("round0")
        prior = self.saved_report("round1")
        manifest, checkpoint = baseline["cameras"], prior["checkpoint"]
        if prior["cameras"] != manifest or prior["generation"]["input_checkpoint"] != baseline["checkpoint"]:
            raise ValueError("Round 1 camera or checkpoint dependency disagrees with round 0")
        if checkpoint["parameter_sha256"] == baseline["checkpoint"]["parameter_sha256"]:
            raise ValueError("Round 1 model parameters still match round 0")
        cameras = read_json(self.verified_path(manifest))
        arrays = self.from_checkpoint(checkpoint, 1, manifest["sha256"], baseline["checkpoint"]["sha256"])
        generation = self.generate("round2", out, cuda_parameters(arrays), cameras["virtual"], manifest, checkpoint)
        prior_generation = prior["generation"]
        before_raw = open_image(self.verified_path(prior_generation["raw"]), self.size)
        before_repaired = open_image(self.verified_path(prior_generation["repaired"]), self.size)
        after_raw = open_image(out / "virtual_raw.png", self.size)
        after_repaired = open_image(out / "virtual_repaired.png", self.size)
        raw_difference = rgb_error(after_raw, before_raw)
        if raw_difference["mae_8bit"] <= 0:
            raise RuntimeError("Both rounds produced identical virtual renders from their checkpoints")
        comparison = out / "two_round_comparison.png"
        save_comparison([[
            ("Round 1 | raw from checkpoint 0", before_raw), ("Round 1 | repaired", before_repaired),
            ("Round 2 | raw from checkpoint 1", after_raw), ("Round 2 | repaired", after_repaired),
        ]], comparison)
        return {
            "cameras": manifest, "generation": generation, "previous_generation_raw": prior_generation["raw"],
            "previous_generation_repaired": prior_generation["repaired"],
            "raw_vs_round1": raw_difference, "repaired_vs_round1": rgb_error(after_repaired, before_repaired),
            "two_round_comparison": self.artifact("round2", comparison),
            "summary": {
                "input_checkpoint": checkpoint["path"], "input_sha256": checkpoint["sha256"],
                "raw_vs_round1_mae_8bit": raw_difference["mae_8bit"],
                "repair_mae_8bit": generation["repair_vs_raw"]["mae_8bit"],
            },
        }

    def run_stage(self, stage):
        destination = self.run / stage
        if destination.is_dir():
            report = self.saved_report(stage)
        else:
            torch.cuda.reset_peak_memory_stats()
            with TemporaryDirectory(prefix=f".{stage}-", dir=self.run) as temporary:
                out = Path(temporary) / stage
                out.mkdir()
                started = perf_counter()
                result = getattr(self, stage)(out)
                torch.cuda.synchronize()
                report = {
                    "status": "passed", "stage": stage, "run_id": self.run.name,
                    "scene": self.config["scene"], "part2_run": self.config["part2_run"],
                    "config_sha256": self.config_sha, "scripts_sha256": self.scripts,
                    "environment": {
                        "device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                        "cuda": torch.version.cuda, "gsplat": gsplat.__version__,
                        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                    },
                    "elapsed_seconds": perf_counter() - started, **result,
                }
                write_json(out / "report.json", report)
                out.rename(destination)
        print(f"{stage.upper()}_OK " + json.dumps(report["summary"], separators=(",", ":"), allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("round0", "round1", "round2"))
    parser.add_argument("project", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is unavailable")
    Pilot(args.project, args.bundle, args.run).run_stage(args.stage)


if __name__ == "__main__":
    main()
