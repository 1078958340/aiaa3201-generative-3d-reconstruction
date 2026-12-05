#!/usr/bin/env bash
# Use the already validated PyTorch/CUDA environment to build the two Part 2 extensions.
set -euo pipefail
umask 077

project=$1
bundle=$2
out=$3
target="$project/work/formal-v1-eval"
asset_pack="$project/tmp/formal-v1-eval-assets.tar.gz"
vgg_name=vgg16-397923af.pth
vgg_dir="$TORCH_HOME/hub/checkpoints"
vgg="$vgg_dir/$vgg_name"

mapfile -t pinned < <("$project/env/bin/python" -B - "$bundle/protocol.json" <<'PY'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as stream:
    config = json.load(stream)["evaluation"]
for key in ("i3dgs_source_sha256", "vgg_sha256", "lpips_version", "scipy_version"):
    print(config[key])
PY
)
source_digest=${pinned[0]}
vgg_digest=${pinned[1]}
lpips_version=${pinned[2]}
scipy_version=${pinned[3]}

mkdir -p -- "$project/work" "$vgg_dir"
exec 8>"$project/work/.formal-v1-eval.lock"
flock -n 8 || { echo "Another formal evaluation setup is active" >&2; exit 1; }

if [[ ! -f "$vgg" ]]; then
    staged_vgg="$project/tmp/$vgg_name"
    if [[ ! -f "$staged_vgg" ]]; then
        printf 'Upload the verified Part 2 VGG16 file to %s\n' "$staged_vgg" >&2
        exit 1
    fi
    printf '%s  %s\n' "$vgg_digest" "$staged_vgg" | sha256sum -c -
    mv -T -- "$staged_vgg" "$vgg"
fi
printf '%s  %s\n' "$vgg_digest" "$vgg" | sha256sum -c -

validate_site() {
    PYTHONPATH="$1" "$project/env/bin/python" -B - "$1/verified.json" \
        "$source_digest" "$vgg_digest" "$lpips_version" "$scipy_version" <<'PY'
import json
import sys
from importlib.metadata import version
from pathlib import Path

import torch
import lpips
import scipy
from diff_gaussian_rasterization import _C
from fused_ssim import fused_ssim

record_path, source, vgg, lpips_version, scipy_version = sys.argv[1:]
record = {
    "i3dgs_source_sha256": source, "vgg_sha256": vgg, "lpips_version": version("lpips"),
    "scipy_version": version("scipy"), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
}
if (record["lpips_version"], record["scipy_version"]) != (lpips_version, scipy_version):
    raise ValueError("Unexpected LPIPS or SciPy version")
if torch.__version__ != "2.7.1+cu128" or torch.version.cuda != "12.8":
    raise ValueError(f"Evaluation requires the accepted Part 3 Torch/CUDA environment: {record}")
path = Path(record_path)
if path.exists():
    if json.loads(path.read_text(encoding="utf-8")) != record:
        raise ValueError(f"Cached evaluation dependency fingerprint changed: {path}")
else:
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
PY
}

if [[ ! -d "$target" ]]; then
    if [[ ! -f "$asset_pack" ]]; then
        printf 'Upload the formal evaluation assets to %s\n' "$asset_pack" >&2
        exit 1
    fi
    (cd "$project/tmp" && sha256sum -c "${asset_pack##*/}.sha256")
    scratch=$(mktemp -d "$project/tmp/.formal-v1-compile.XXXXXX")
    trap 'rm -rf -- "$scratch"' EXIT
    mkdir -p -- "$scratch/assets" "$scratch/src" "$scratch/site"
    tar -xzf "$asset_pack" -C "$scratch/assets"
    (cd "$scratch/assets" && sha256sum -c SHA256SUMS)
    source_archive="$scratch/assets/i3dgs-source-cf4d5b9.tar.gz"
    printf '%s  %s\n' "$source_digest" "$source_archive" | sha256sum -c -
    tar -xzf "$source_archive" -C "$scratch/src" --strip-components=1
    export CUDA_ARCHITECTURES=86
    export MAX_JOBS=2
    uv pip install --python "$project/env/bin/python" --target "$scratch/site" \
        --offline --no-index --no-deps --no-build-isolation --no-cache \
        "$scratch/assets/wheels/lpips-$lpips_version-py3-none-any.whl" \
        "$scratch/assets/wheels/scipy-$scipy_version-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl" \
        "$scratch/src/i3dgs/submodules/diff-gaussian-rasterization" \
        "$scratch/src/vendor/fused-ssim"
    validate_site "$scratch/site"
    mv -T -- "$scratch/site" "$target"
else
    [[ -s "$target/verified.json" ]] || { echo "Incomplete cached evaluation dependencies: $target" >&2; exit 1; }
    validate_site "$target"
fi

cp -- "$target/verified.json" "$out/report.json"
printf 'SETUP_OK i3dgs_sha256=%s vgg_sha256=%s lpips=%s\n' "$source_digest" "$vgg_digest" "$lpips_version"
