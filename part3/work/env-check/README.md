# Part 3 GPU environment validation

The checks use a small CUDA matrix product, one synthetic Gaussian, and the upstream Difix3D+ input and reference images. They require an NVIDIA GPU, a CUDA-compatible driver, a Linux x86-64 CUDA 12.8 toolkit with `nvcc`, GCC/G++, Bash, `curl`, and system Python 3 for bootstrapping. The recorded run uses an RTX A6000 with compute capability 8.6. [PyTorch wheel index](https://pytorch.org/get-started/previous-versions/) · [gsplat installation options](https://github.com/nerfstudio-project/gsplat/tree/v1.5.3#installation)

## Build the environment

Place this directory at `work/env-check` below a dedicated project directory. Run the following from the project directory. The bootstrap and virtual environment store their files below that directory.

```bash
bash work/env-check/bootstrap_uv.sh
run="runs/env-$(date -u +%Y%m%dT%H%M%SZ)"
bash work/env-check/install_env.sh "$run"
```

The installer uses CPython 3.12.12, the official PyTorch 2.7.1 and torchvision 0.22.1 CUDA 12.8 wheels, and the versions in [requirements.txt](requirements.txt). Its log, exit code, and resolved package list go to the run directory. Set `CUDA_HOME` or `TORCH_CUDA_ARCH_LIST` before running the checks if the system paths or GPU differ from the RTX A6000 setup. gsplat compiles its CUDA extension on the first render and caches the build under `cache/torch-extensions`.

The accepted Linux x86-64 run recorded the exact versions of all 57 installed packages in [requirements-lock.txt](requirements-lock.txt). To apply these versions, run the installer first so the CUDA wheels are in the environment, then apply the recorded versions and check dependencies.

```bash
source work/env-check/runtime.sh
uv pip install --python env/bin/python --default-index https://pypi.org/simple \
  -r work/env-check/requirements-lock.txt
uv pip check --python env/bin/python
```

## Fetch Difix3D+ and run the checks

```bash
set -euo pipefail
commit=c76edc595586e16732c91ddee82f3a6d83a8a9cc
mkdir -p src cache/bootstrap
curl -fLsS "https://codeload.github.com/nv-tlabs/Difix3D/tar.gz/$commit" \
  -o cache/bootstrap/Difix3D.tar.gz
echo '3bc8abbc0546090b813a8dff54e5d39e2fa5ccbd9c669be47dd2b88cc5554456  cache/bootstrap/Difix3D.tar.gz' | sha256sum -c -
mkdir -p src/Difix3D
tar -xzf cache/bootstrap/Difix3D.tar.gz -C src/Difix3D --strip-components=1

snapshot=weights/difix_ref/d4830559772a5795c9d136302c5b197d6418d3fb
python3 work/env-check/difix_snapshot.py download "$snapshot"

bash work/env-check/run_check.sh "$run" torch
bash work/env-check/run_check.sh "$run" gsplat
bash work/env-check/run_check.sh "$run" difix
```

The download script verifies all three safetensors files against NVIDIA's SHA-256 values and checks the other files against the pinned repository's Git blob IDs. If the GPU host cannot reach Hugging Face, download the snapshot on another machine, copy the full verified directory to `weights/difix_ref/`, and run `python3 work/env-check/difix_snapshot.py check "$snapshot"` on the GPU host. The Difix command then loads the snapshot locally. [NVIDIA code](https://github.com/nv-tlabs/Difix3D/tree/c76edc595586e16732c91ddee82f3a6d83a8a9cc) · [NVIDIA checkpoint](https://huggingface.co/nvidia/difix_ref/tree/d4830559772a5795c9d136302c5b197d6418d3fb)

Each check writes a log and exit code below the run directory. A passing check writes JSON under `artifacts/`. The gsplat check also writes the 32×32 PNG. Difix writes the input, reference, and restored PNGs using seed 0, FP16, one step at timestep 199, and guidance scale 0.
