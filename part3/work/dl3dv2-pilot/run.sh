#!/usr/bin/env bash
set -euo pipefail
umask 077

run_id=${1:?provide a run ID}
stage=${2:?choose round0, round1, or round2}
[[ $run_id =~ ^dl3dv2-pilot-[A-Za-z0-9-]+$ ]] || { echo "Invalid run ID" >&2; exit 2; }
case "$stage" in
    round0|round1|round2) ;;
    *) echo "Expected round0, round1, or round2" >&2; exit 2 ;;
esac

project=$PWD
bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
run="$project/runs/$run_id"
mkdir -p "$run"
(
    flock -n 9 || { echo "This run already has an active stage" >&2; exit 1; }
    source "$project/work/env-check/runtime.sh"
    printf '\n%s %s %s\n' "$(date -Iseconds)" "$run_id" "$stage" | tee -a "$run/$stage.log"
    if "$PART3_ROOT/env/bin/python" -B -u "$bundle/pilot.py" "$stage" "$project" "$bundle" "$run" 2>&1 |
        tee -a "$run/$stage.log"; then
        status=0
    else
        status=$?
    fi
    printf '%s\n' "$status" > "$run/$stage.exit"
    exit "$status"
) 9>"$run/.lock"
