#!/usr/bin/env bash
set -euo pipefail
umask 077

run_id=${1:?provide a Stage 4 run ID}
stage=${2:?provide a Stage 4 phase}
project=$PWD
code=$(cd -- "$(dirname -- "$0")" && pwd -P)
[[ $code == "$project/work/part3-stage4-v1" ]] || { echo "Start in the remote Part 3 project directory" >&2; exit 2; }
source "$project/work/env-check/runtime.sh"
python="$project/env/bin/python"
role=$("$python" -B - "$code/protocol-stage4.json" "$run_id" <<'PY'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as stream:
    protocol = json.load(stream)
spec = protocol["dl3dv2"]
roles = {protocol["truck"]["run_id"]: "truck", spec["extension_run"]: "extension",
         spec["real_run"]: "real", spec["confidence_run"]: "confidence"}
try:
    print(roles[sys.argv[2]])
except KeyError:
    raise SystemExit(f"Unknown Stage 4 run ID: {sys.argv[2]}")
PY
)
case "$role:$stage" in
    truck:setup) prior=; marker=SETUP_OK; time_key=setup_timeout_minutes ;;
    truck:round0) prior=setup; marker=R0_OK; time_key=round_timeout_minutes ;;
    truck:eval0) prior=round0; marker=EVAL0_OK; time_key=eval_timeout_minutes ;;
    truck:round1) prior=eval0; marker=R1_OK; time_key=round_timeout_minutes ;;
    extension:round3|real:round1|confidence:round1)
        prior=; marker="R${stage#round}_OK"; time_key=round_timeout_minutes ;;
    truck:round2|real:round2|confidence:round2)
        prior=eval1; marker=R2_OK; time_key=round_timeout_minutes ;;
    extension:round4) prior=eval3; marker=R4_OK; time_key=round_timeout_minutes ;;
    truck:eval[12]|extension:eval[34]|real:eval[12]|confidence:eval[12])
        prior="round${stage#eval}"; marker="EVAL${stage#eval}_OK"; time_key=eval_timeout_minutes ;;
    *) echo "Unknown phase for $run_id: $stage" >&2; exit 2 ;;
esac
bundle="$project/inputs/$run_id"
if [[ $role != truck ]]; then
    bundle="$project/inputs/dl3dv2-formal-20261205-01"
fi
run="$project/runs/$run_id"
mkdir -p -- "$run" "$project/tmp"
exec 9>"$run/.lock"
flock -n 9 || { echo "A stage is running for $run_id" >&2; exit 1; }
exec 7>"$project/work/.formal-v1-gpu.lock"
flock -n 7 || { echo "Another formal Part 3 phase is using the GPU" >&2; exit 1; }

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TORCH_HOME="$project/weights/torch"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export LC_ALL=C.UTF-8
log="$run/$stage.log"
exit_path="$run/$stage.exit"

succeeded() {
    [[ -s "$run/$1.exit" && $(<"$run/$1.exit") == 0 && -s "$run/$1/report.json" ]]
}
if succeeded "$stage"; then
    grep "^$marker " "$log" | tail -n 1
    exit 0
fi
[[ ! -e "$run/$stage" ]] || { echo "Existing stage directory needs inspection: $run/$stage" >&2; exit 1; }
if [[ -n $prior ]] && ! succeeded "$prior"; then
    echo "Complete $prior successfully before $stage" >&2
    exit 1
fi

minutes=$("$python" -B -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["budget"][sys.argv[2]])' \
    "$bundle/train/config.json" "$time_key")
scratch=$(mktemp -d "$run/.$stage.XXXXXX")
printf '\n%s %s %s (timeout %s minutes)\n' "$(date -Iseconds)" "$run_id" "$stage" "$minutes" | tee -a "$log"

run_phase() {
    (cd "$code" && sha256sum --quiet -c SHA256SUMS) || return
    (cd "$bundle" && sha256sum --quiet -c SHA256SUMS) || return
    if [[ $stage == setup ]]; then
        timeout --kill-after=30s "${minutes}m" bash "$code/setup-eval.sh" "$project" "$code" "$scratch"
    else
        nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv || return
        if [[ $stage == eval* ]]; then
            export PYTHONPATH="$project/work/formal-v1-eval"
        fi
        timeout --kill-after=30s "${minutes}m" "$python" -B -u "$code/driver.py" "$project" "$run" "$stage" "$scratch"
    fi
}

if run_phase 2>&1 | tee -a "$log"; then
    mv -T -- "$scratch" "$run/$stage"
    status=0
else
    status=$?
    failed="$run/$stage-failed-${scratch##*.}"
    mv -T -- "$scratch" "$failed"
    printf 'FAILED %s exit=%s artifacts=%s\n' "$stage" "$status" "$failed" | tee -a "$log"
fi
printf '%s\n' "$status" > "$exit_path.tmp"
mv -T -- "$exit_path.tmp" "$exit_path"
exit "$status"
