#!/usr/bin/env bash
set -euo pipefail
umask 077

run=$(realpath -m -- "${1:?provide an unused run directory under runs/}")
mkdir -p "$run"
touch "$run/install.log"
exec >> "$run/install.log" 2>&1
trap 'status=$?; printf "Exit %s at %s\n" "$status" "$(date -Iseconds)"; printf "%s\n" "$status" > "$run/install.exit"' EXIT
printf '\nStarted %s\n' "$(date -Iseconds)"

source work/env-check/runtime.sh
set -x
uv --version
uv python install --no-bin 3.12.12
python="$PART3_ROOT/env/bin/python"
if [[ ! -x "$python" ]]; then
    uv venv --managed-python --python 3.12.12 "$PART3_ROOT/env"
fi
"$python" -c 'import pathlib, sys, sysconfig; assert sys.version_info[:3] == (3, 12, 12); header = pathlib.Path(sysconfig.get_path("include")) / "Python.h"; assert header.is_file(), header; print(sys.version, header)'

if [[ -n "${TORCH_WHEEL_DIR:-}" ]]; then
    uv pip install --python "$python" --default-index https://pypi.org/simple \
        "$TORCH_WHEEL_DIR/torch-2.7.1+cu128-cp312-cp312-manylinux_2_28_x86_64.whl" \
        "$TORCH_WHEEL_DIR/torchvision-0.22.1+cu128-cp312-cp312-manylinux_2_28_x86_64.whl"
else
    uv pip install --python "$python" --default-index https://download.pytorch.org/whl/cu128 \
        'torch==2.7.1+cu128' 'torchvision==0.22.1+cu128'
fi
uv pip install --python "$python" --default-index https://pypi.org/simple -r work/env-check/requirements.txt
uv pip check --python "$python"
uv pip list --python "$python" --format freeze > "$run/packages.txt"
