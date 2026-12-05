#!/usr/bin/env bash
set -euo pipefail
umask 077

mkdir -p bin cache/bootstrap tmp
wheel=cache/bootstrap/uv-0.9.26.whl
checksum=b7e89798bd3df7dcc4b2b4ac4e2fc11d6b3ff4fe7d764aa3012d664c635e2922
if [[ ! -f "$wheel" ]]; then
    curl --fail --location --silent --show-error --retry 2 --connect-timeout 10 \
        https://files.pythonhosted.org/packages/38/16/a07593a040fe6403c36f3b0a99b309f295cbfe19a1074dbadb671d5d4ef7/uv-0.9.26-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl \
        --output "$wheel.part"
    printf '%s  %s\n' "$checksum" "$wheel.part" | sha256sum --check --strict
    mv -- "$wheel.part" "$wheel"
fi
printf '%s  %s\n' "$checksum" "$wheel" | sha256sum --check --strict
python3 -m zipfile -e "$wheel" cache/bootstrap/uv-0.9.26
install -m 700 cache/bootstrap/uv-0.9.26/uv-0.9.26.data/scripts/uv bin/uv
bin/uv --version
