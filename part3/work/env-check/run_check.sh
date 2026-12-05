#!/usr/bin/env bash
set -euo pipefail
umask 077

run=${1:?provide a run directory}
check=${2:?choose torch, gsplat, or difix}
mkdir -p "$run/artifacts"
source work/env-check/runtime.sh

command=("$PART3_ROOT/env/bin/python" -u work/env-check/smoke.py "$check" "$run/artifacts")
if [[ "$check" == difix ]]; then
    command+=(--difix-dir src/Difix3D --model-dir weights/difix_ref/d4830559772a5795c9d136302c5b197d6418d3fb
        --dtype "${DIFIX_DTYPE:-float16}")
fi

printf '\nStarted %s\n' "$(date -Iseconds)" | tee -a "$run/$check.log"
if "${command[@]}" 2>&1 | tee -a "$run/$check.log"; then
    status=0
else
    status=$?
fi
printf '%s\n' "$status" > "$run/$check.exit"
exit "$status"
