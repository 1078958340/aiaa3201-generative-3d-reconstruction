# Part 3 GPU environment validation

On December 5, 2026, the remote run passed all three checks on an NVIDIA RTX A6000 with 49,140 MiB of VRAM and compute capability 8.6. The environment used Ubuntu 24.04.4 LTS, NVIDIA driver 570.211.01, CUDA compiler 12.8.93, CPython 3.12.12, and PyTorch 2.7.1+cu128. The archived exit codes, test outputs, package snapshot, and four PNGs were checked after transfer.

| Check | Result | Evidence |
| --- | --- | --- |
| PyTorch CUDA | Pass | The FP32 matrix product on CUDA matched the CPU result exactly. |
| gsplat 1.5.3 | Pass | The first CUDA extension build took 322.79 s. A synthetic Gaussian rendered at 32×32, with peak alpha 0.7611. The backward pass produced finite, nonzero gradients for means, scales, opacities, and colors. |
| Difix3D+ with a reference image | Pass | The official 960×540 example produced a 960×536 restored RGB image. The single FP16 pipeline call took 1.923 s after model loading. Peak CUDA memory allocated by PyTorch was 5.36 GiB. |

Difix used seed 0, timestep 199, and guidance scale 0. The pipeline rounded the height to the VAE stride. Recomputing the mean absolute difference between the restored frame and the resized input gave 12.65 per channel on the 8-bit RGB scale. [Difix3D+ source commit](https://github.com/nv-tlabs/Difix3D/tree/c76edc595586e16732c91ddee82f3a6d83a8a9cc) · [Reference checkpoint revision](https://huggingface.co/nvidia/difix_ref/tree/d4830559772a5795c9d136302c5b197d6418d3fb)

The first Difix attempt stopped while loading the UNet because `einops` was missing. Adding `einops==0.8.1` allowed the retry to pass. The dependency check passed for all 57 installed packages after the addition.
