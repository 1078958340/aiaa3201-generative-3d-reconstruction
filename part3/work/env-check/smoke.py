import argparse
import json
import shutil
import sys
from pathlib import Path
from time import perf_counter

import torch


DIFIX_REVISION = "d4830559772a5795c9d136302c5b197d6418d3fb"


def check_torch(_args):
    left = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    right = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    product = left.cuda() @ right.cuda()
    if not product.is_cuda or not torch.isfinite(product).all().item():
        raise RuntimeError("PyTorch did not return a finite CUDA tensor")
    torch.cuda.synchronize()
    torch.testing.assert_close(product.cpu(), left @ right, rtol=0, atol=0)
    device = torch.cuda.get_device_properties(0)
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": device.name,
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "memory_bytes": device.total_memory,
        "wheel_architectures": torch.cuda.get_arch_list(),
        "matmul": product.cpu().tolist(),
    }


def check_gsplat(args):
    import gsplat
    from gsplat.cuda import _backend
    from PIL import Image

    size = 32
    means = torch.tensor([[0.0, 0.0, 3.0]], device="cuda", requires_grad=True)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda")
    scales = torch.tensor([[0.20, 0.14, 0.12]], device="cuda", requires_grad=True)
    opacities = torch.tensor([0.8], device="cuda", requires_grad=True)
    colors = torch.tensor([[0.9, 0.4, 0.2]], device="cuda", requires_grad=True)
    view = torch.eye(4, device="cuda").unsqueeze(0)
    intrinsics = torch.tensor([[[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]]], device="cuda")
    rgb, alpha, _ = gsplat.rasterization(means, quats, scales, opacities, colors, view, intrinsics, size, size)
    if rgb.shape != (1, size, size, 3) or alpha.shape != (1, size, size, 1) or not (rgb.is_cuda and alpha.is_cuda):
        raise RuntimeError(f"Unexpected rasterization output: RGB {rgb.shape}, alpha {alpha.shape}")
    if not torch.isfinite(rgb).all().item() or not torch.isfinite(alpha).all().item():
        raise RuntimeError("Rasterization returned a nonfinite value")
    peak_alpha = alpha.detach().max().item()
    if not 0 < peak_alpha <= 1 or rgb.detach().max().item() <= 0:
        raise RuntimeError("The test Gaussian did not render")

    loss = rgb.square().mean()
    loss.backward()
    torch.cuda.synchronize()
    gradient_norms = {}
    for name, parameter in (("means", means), ("scales", scales), ("opacities", opacities), ("colors", colors)):
        gradient = parameter.grad
        if gradient is None or not torch.isfinite(gradient).all().item() or not torch.any(gradient != 0).item():
            raise RuntimeError(f"Missing, nonfinite, or zero gradient for {name}")
        gradient_norms[name] = gradient.norm().item()

    pixels = (rgb[0].detach().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    Image.fromarray(pixels).save(args.output / "gsplat_render.png")
    return {
        "gsplat": gsplat.__version__,
        "extension": _backend._C.__file__,
        "shape": list(rgb.shape),
        "peak_alpha": peak_alpha,
        "loss": loss.item(),
        "gradient_norms": gradient_norms,
    }


def check_difix(args):
    import diffusers
    import numpy as np
    import transformers
    from diffusers.utils import load_image
    from PIL import Image

    sys.path.insert(0, str(args.difix_dir.resolve() / "src"))
    from pipeline_difix import DifixPipeline

    dtype = getattr(torch, args.dtype)
    pipe = DifixPipeline.from_pretrained(
        str(args.model_dir.resolve()), torch_dtype=dtype, local_files_only=True, use_safetensors=True,
        trust_remote_code=True,
    ).to("cuda")
    for component in (pipe.unet, pipe.vae, pipe.text_encoder):
        if not next(component.parameters()).is_cuda:
            raise RuntimeError(f"Model component is not on CUDA: {component.__class__.__name__}")
    pipe.set_progress_bar_config(disable=True)

    input_path = args.difix_dir / "assets/example_input.png"
    reference_path = args.difix_dir / "assets/example_ref.png"
    source = load_image(str(input_path))
    reference = load_image(str(reference_path))
    generator = torch.Generator(device="cuda").manual_seed(0)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    with torch.inference_mode():
        output = pipe(
            "remove degradation", image=source, ref_image=reference, num_inference_steps=1,
            timesteps=[199], guidance_scale=0.0, generator=generator,
        ).images[0]
    torch.cuda.synchronize()
    elapsed = perf_counter() - started

    width, height = source.size
    scale = pipe.vae_scale_factor
    expected_size = (width - width % scale, height - height % scale)
    if output.mode != "RGB" or output.size != expected_size:
        raise RuntimeError(f"Unexpected Difix output: {output.mode}, {output.size}, expected RGB {expected_size}")
    resized_source = source.resize(output.size, Image.Resampling.LANCZOS)
    output_pixels = np.asarray(output, dtype=np.int16)
    mean_change = float(np.abs(output_pixels - np.asarray(resized_source, dtype=np.int16)).mean())
    if all(low == high for low, high in output.getextrema()) or mean_change == 0:
        raise RuntimeError("Difix returned an unchanged or constant frame")

    shutil.copyfile(input_path, args.output / "difix_input.png")
    shutil.copyfile(reference_path, args.output / "difix_reference.png")
    output.save(args.output / "difix_restored.png")
    return {
        "model": "nvidia/difix_ref",
        "model_revision": DIFIX_REVISION,
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "dtype": args.dtype,
        "seed": 0,
        "timesteps": [199],
        "input_size": list(source.size),
        "output_size": list(output.size),
        "mean_absolute_rgb_change_8bit": mean_change,
        "inference_seconds": elapsed,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
    }


def main():
    checks = {"torch": check_torch, "gsplat": check_gsplat, "difix": check_difix}
    parser = argparse.ArgumentParser(description="Run one Part 3 CUDA environment acceptance check.")
    parser.add_argument("check", choices=checks)
    parser.add_argument("output", type=Path)
    parser.add_argument("--difix-dir", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    args = parser.parse_args()
    if args.check == "difix" and (args.difix_dir is None or args.model_dir is None):
        parser.error("difix requires --difix-dir and --model-dir")
    args.output.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is unavailable")
    result = {"check": args.check, "status": "passed", **checks[args.check](args)}
    payload = json.dumps(result, indent=2)
    (args.output / f"{args.check}.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
