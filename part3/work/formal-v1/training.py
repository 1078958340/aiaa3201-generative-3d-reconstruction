"""Render new views, repair with Difix3D+, and update the fixed-pose Gaussians."""

import shutil
import sys
from pathlib import Path
from time import perf_counter

import gsplat
import numpy as np
import torch
import torch.nn.functional as F

from common import check_sha256, checkpoint_for, read_json, sha256, stage_artifact, write_csv, write_json
from cuda_budget import finish_gpu, start_gpu
from inputs import open_image, read_checkpoint, rgb_error, write_checkpoint
from pilot import cuda_camera, cuda_parameters, gradient_norms, parameter_changes, rasterize, save_comparison, to_image, to_tensor


class Difix:
    def __init__(self, project, spec, size):
        code = project / "src/Difix3D/src"
        check_sha256(code / "pipeline_difix.py", spec["pipeline_sha256"])
        sys.path.insert(0, str(code))
        from pipeline_difix import DifixPipeline

        weights = project / "weights/difix_ref" / spec["model_revision"]
        self.pipeline = DifixPipeline.from_pretrained(
            str(weights), torch_dtype=torch.float16,
            local_files_only=True, use_safetensors=True, trust_remote_code=True,
        ).to("cuda")
        self.pipeline.set_progress_bar_config(disable=True)
        self.spec = spec
        self.size = tuple(size)
        if any(dimension % self.pipeline.vae_scale_factor for dimension in self.size):
            raise ValueError(f"{size} is not an exact multiple of the Difix VAE stride")

    @torch.inference_mode()
    def restore(self, raw, reference):
        if raw.size != self.size or reference.size != self.size:
            raise ValueError("Difix input dimensions differ from the camera dimensions")
        width, height = self.size
        torch.cuda.synchronize()
        started = perf_counter()
        result = self.pipeline(
            self.spec["prompt"], image=raw, ref_image=reference, width=width, height=height,
            num_inference_steps=1, timesteps=[self.spec["timestep"]], guidance_scale=self.spec["guidance_scale"],
            generator=torch.Generator(device="cuda").manual_seed(self.spec["seed"]),
        ).images[0]
        torch.cuda.synchronize()
        if result.mode != "RGB" or result.size != self.size:
            raise RuntimeError(f"Invalid Difix image mode or dimensions: {result.mode} {result.size}")
        return result, perf_counter() - started


@torch.no_grad()
def render_view(parameters, camera, config, dst, stem):
    rgb, alpha = rasterize(parameters, cuda_camera(camera), config)
    if not torch.isfinite(rgb).all().item() or not torch.isfinite(alpha).all().item():
        raise RuntimeError(f"Nonfinite gsplat pixels for {dst.name}/{stem}")
    image, opacity = to_image(rgb), to_image(alpha)
    image.save(dst / f"{stem}.png")
    opacity.save(dst / f"{stem}-alpha.png")
    cutoff = config["difix"]["generation_alpha_threshold"]
    coverage = (alpha >= cutoff).float().mean().item()
    return image, {"opaque_fraction": coverage, "alpha_threshold": cutoff, "mean_alpha": alpha.mean().item(),
                   "black_rgb": not np.asarray(image).any().item()}


def generate(project, train, out, parameters, cameras, config, stage):
    restores = Difix(project, config["difix"], config["size"])
    generation = {}
    for name, camera in cameras["targets"].items():
        folder = out / "generated" / name
        folder.mkdir(parents=True)
        reference = train / "images" / camera["reference"]
        check_sha256(reference, config["training_images_sha256"][camera["reference"]])
        shutil.copyfile(reference, folder / "reference.png")
        reference_image = open_image(reference, config["size"])
        raw, statistics = render_view(parameters, camera, config, folder, "raw")
        repaired, seconds = restores.restore(raw, reference_image)
        repaired.save(folder / "repaired.png")
        change = rgb_error(repaired, raw)
        generation[name] = {
            "anchors": camera["anchors"], "reference_name": camera["reference"], "render_statistics": statistics,
            "repair_vs_raw": change, "inference_seconds": seconds,
            "artifacts": {file: stage_artifact(stage, out, folder / file) for file in (
                "raw.png", "raw-alpha.png", "reference.png", "repaired.png")},
        }
        print(f"{stage} {name} anchors={','.join(camera['anchors'])} ref={camera['reference']} "
              f"coverage={statistics['opaque_fraction']:.3f} Difix_MAE={change['mae_8bit']:.3f} "
              f"seconds={seconds:.3f}")
    del restores
    torch.cuda.empty_cache()
    return generation


def optimize(parameters, cameras, config, train, out, stage):
    spec = config["training"]
    real = {
        name: (cuda_camera(cam), to_tensor(open_image(train / "images" / name, config["size"])))
        for name, cam in cameras["estimated_training"].items()
    }
    pseudo = {
        name: (cuda_camera(cam), to_tensor(open_image(out / "generated" / name / "repaired.png", config["size"])))
        for name, cam in cameras["targets"].items()
    }
    optimizer = torch.optim.Adam([
        {"params": [value], "lr": spec["learning_rates"][name]} for name, value in parameters.items()
    ])
    history = []
    real_names, pseudo_names = list(real), list(pseudo)
    if spec["steps"] % len(real_names) or spec["steps"] % len(pseudo_names):
        raise ValueError("The update schedule must visit all real and pseudo views equally within each set")
    for step in range(spec["steps"]):
        optimizer.zero_grad(set_to_none=True)
        real_name, pseudo_name = real_names[step % len(real)], pseudo_names[step % len(pseudo)]
        r_view, r_target = real[real_name]
        p_view, p_target = pseudo[pseudo_name]
        real_l1 = F.l1_loss(rasterize(parameters, r_view, config)[0], r_target)
        pseudo_l1 = F.l1_loss(rasterize(parameters, p_view, config)[0], p_target)
        w_real, w_pseudo = spec["real_weight"], spec["pseudo_weight"]
        loss = (w_real * real_l1 + w_pseudo * pseudo_l1) / (w_real + w_pseudo)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Nonfinite training loss at step {step + 1}")
        loss.backward()
        if step == 0:
            first_gradients = gradient_norms(parameters)
        optimizer.step()
        row = {"step": step + 1, "real_image": real_name, "pseudo_target": pseudo_name,
               "real_l1": real_l1.item(), "pseudo_l1": pseudo_l1.item(), "loss": loss.item()}
        history.append(row)
        print(f"{stage} step {step + 1}/{spec['steps']} real={real_name} pseudo={pseudo_name} "
              f"real_l1={row['real_l1']:.8f} pseudo_l1={row['pseudo_l1']:.8f} loss={row['loss']:.8f}")
    write_csv(out / "training.csv", history)
    return {**spec, "optimizer": "Adam", "optimizer_initial_state": "empty",
            "loss": "Weighted mean of the full-frame RGB L1 for one real and one current-round restored view",
            "first_step_gradient_l2": first_gradients, "first_loss": history[0]["loss"], "last_loss": history[-1]["loss"],
            "training_log": stage_artifact(stage, out, out / "training.csv")}


def resynthesize(run, out, stage, arrays, config, cameras, generation):
    parameters = cuda_parameters(arrays)
    rows = []
    for name, camera in cameras["targets"].items():
        folder = out / "generated" / name
        before = open_image(folder / "raw.png", config["size"])
        repaired = open_image(folder / "repaired.png", config["size"])
        reference = open_image(folder / "reference.png", config["size"])
        render, statistics = render_view(parameters, camera, config, folder, "after-update")
        rows.append([(f"{name} | Render before", before), (f"{name} | Difix3D+ repair", repaired),
                     (f"{name} | Render after", render), (f"{camera['reference']} | Real reference", reference)])
        artifacts = generation[name]["artifacts"]
        for file in ("after-update.png", "after-update-alpha.png"):
            artifacts[file] = stage_artifact(stage, out, folder / file)
        generation[name].update({
            "after_update_statistics": statistics,
            "after_vs_before": rgb_error(render, before),
            "after_vs_repaired": rgb_error(render, repaired),
        })
        if stage == "round2":
            previous = open_image(run / "round1/generated" / name / "raw.png", config["size"])
            generation[name]["r1_input_vs_r0_input"] = rgb_error(before, previous)

    save_comparison(rows, out / "generation.png")


def main(number, project, bundle, run, out):
    stage = f"round{number}"
    train = bundle / "train"
    config_path = train / "config.json"
    config = read_json(config_path)
    config_digest = sha256(config_path)
    torch.manual_seed(config["training"]["seed"])
    np.random.seed(config["training"]["seed"])
    gpu = start_gpu(config["budget"])
    started = perf_counter()
    initial, source = checkpoint_for(run, train, number - 1)
    print(f"{stage} input {source['path']} SHA-256 {source['sha256']}")
    cameras_path = run / "round0/cameras.json"
    cameras = read_json(cameras_path)
    shutil.copyfile(cameras_path, out / "cameras.json")
    parameters = cuda_parameters(initial)
    generation = generate(project, train, out, parameters, cameras, config, stage)
    training = optimize(parameters, cameras, config, train, out, stage)
    trained = {name: value.detach().cpu().numpy() for name, value in parameters.items()}
    changes = parameter_changes(initial, trained)
    if not any(group["changed_values"] for group in changes.values()):
        raise RuntimeError(f"The {stage} update did not change any Gaussian parameter")
    del parameters
    checkpoint_path = out / "checkpoint.npz"
    checkpoint = write_checkpoint(checkpoint_path, trained, config, number, source["sha256"],
                                  config_digest, config["cameras_sha256"])
    reloaded = read_checkpoint(checkpoint_path, checkpoint, config)
    resynthesize(run, out, stage, reloaded, config, cameras, generation)
    report = {
        "status": "passed", "scene": config["scene"], "run_id": run.name, "model_round": number,
        "config_sha256": config_digest, "cameras": stage_artifact(stage, out, out / "cameras.json"),
        "input_checkpoint": source, "checkpoint": checkpoint, "generation": generation,
        "comparison": stage_artifact(stage, out, out / "generation.png"),
        "training": training, "parameter_changes": changes,
        "difix": {**config["difix"], "inference_steps": 1, "dtype": "float16"},
        "gsplat": gsplat.__version__, "gpu": finish_gpu(gpu), "seconds": perf_counter() - started,
    }
    write_json(out / "report.json", report)
    print(f"R{number}_OK {run.name} views={len(generation)} steps={training['steps']} "
          f"parent={source['sha256']} ckpt={checkpoint['sha256']} "
          f"peak_gib={report['gpu']['peak_reserved_bytes'] / 1024**3:.2f}")


if __name__ == "__main__":
    main(int(sys.argv[1]), *(Path(value) for value in sys.argv[2:]))
