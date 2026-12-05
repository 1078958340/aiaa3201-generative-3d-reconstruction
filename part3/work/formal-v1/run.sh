#!/usr/bin/env bash
set -euo pipefail
umask 077

run_id=${1:?provide a run ID}
stage=${2:?choose setup, round0, eval0, round1, round2, eval1 or eval2}
[[ $run_id =~ ^[a-z0-9]+-formal-[a-z0-9-]+$ ]] || { echo "Invalid formal run ID: $run_id" >&2; exit 2; }
case "$stage" in
    setup) marker=SETUP_OK; time_key=setup_timeout_minutes ;;
    round0) marker=R0_OK; time_key=eval_timeout_minutes ;;
    round[12]) marker="R${stage#round}_OK"; time_key=round_timeout_minutes ;;
    eval[012]) marker="EVAL${stage#eval}_OK"; time_key=eval_timeout_minutes ;;
    *) echo "Unknown formal stage: $stage" >&2; exit 2 ;;
esac

project=$PWD
bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
run="$project/runs/$run_id"
[[ $bundle == "$project/inputs/$run_id" ]] || { echo "Start in the Part 3 remote project directory" >&2; exit 2; }
mkdir -p -- "$project/tmp" "$run"
exec 9>"$run/.lock"
flock -n 9 || { echo "Another stage is running for $run_id" >&2; exit 1; }
source "$project/work/env-check/runtime.sh"
exec 7>"$project/work/.formal-v1-gpu.lock"
flock -n 7 || { echo "Another formal Part 3 stage is using this GPU" >&2; exit 1; }

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TORCH_HOME="$project/weights/torch"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export LC_ALL=C.UTF-8
python="$project/env/bin/python"
log="$run/$stage.log"
exit_path="$run/$stage.exit"
destination="$run/$stage"

succeeded() {
    [[ -s "$run/$1.exit" && $(<"$run/$1.exit") == 0 && -s "$run/$1/report.json" ]]
}

if succeeded "$stage"; then
    grep "^$marker " "$log" | tail -n 1
    exit 0
fi
[[ ! -e "$destination" ]] || { echo "Existing stage directory needs inspection: $destination" >&2; exit 1; }

case "$stage" in
    eval0) required=(setup round0) ;;
    eval[12]) required=(setup eval0 "round${stage#eval}") ;;
    round1) required=(eval0) ;;
    round2) required=(eval0 round1) ;;
    *) required=() ;;
esac
for prior in "${required[@]}"; do
    succeeded "$prior" || { echo "Complete $prior successfully before $stage" >&2; exit 1; }
done
minutes=$("$python" -B -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["budget"][sys.argv[2]])' \
    "$bundle/train/config.json" "$time_key")
work=$(mktemp -d "$run/.$stage.XXXXXX")
printf '\n%s %s %s (timeout %s minutes)\n' "$(date -Iseconds)" "$run_id" "$stage" "$minutes" | tee -a "$log"

run_stage() {
    (cd "$bundle" && sha256sum --quiet -c SHA256SUMS) || return
    if [[ $stage != setup && $stage != round0 ]]; then
        nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv || return
    fi
    case "$stage" in
        setup)
            timeout --kill-after=30s "${minutes}m" bash "$bundle/setup-eval.sh" "$project" "$bundle" "$work" ;;
        round0)
            timeout --kill-after=30s "${minutes}m" "$python" -B -u "$bundle/round0.py" "$bundle" "$run" "$work" ;;
        round[12])
            timeout --kill-after=30s "${minutes}m" "$python" -B -u "$bundle/training.py" \
                "${stage#round}" "$project" "$bundle" "$run" "$work" ;;
        eval[012])
            PYTHONPATH="$project/work/formal-v1-eval" timeout --kill-after=30s "${minutes}m" \
                "$python" -B -u "$bundle/evaluate.py" "${stage#eval}" "$project" "$bundle" "$run" "$work" ;;
    esac
}

if run_stage 2>&1 | tee -a "$log"; then
    mv -T -- "$work" "$destination"
    status=0
else
    status=$?
    failed="$run/$stage-failed-${work##*.}"
    mv -T -- "$work" "$failed"
    printf 'FAILED %s exit=%s artifacts=%s\n' "$stage" "$status" "$failed" | tee -a "$log"
fi
printf '%s\n' "$status" > "$exit_path.tmp"
mv -T -- "$exit_path.tmp" "$exit_path"
exit "$status"
