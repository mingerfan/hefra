#!/usr/bin/env bash
# Start after loading the compiler/CUDA environment on the allocated node.
set -euo pipefail
umask 077
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
work_root=${ARTHAS_NATIVE_WORK_ROOT:-"$root/work"}
mkdir -p "$work_root"
if [[ -n ${ARTHAS_NATIVE_RUN:-} ]]; then
    [[ $ARTHAS_NATIVE_RUN =~ ^hefra-(p[123]|full|compare|apply)-[a-zA-Z0-9_-]+$ ]] || exit 2
    run="$work_root/$ARTHAS_NATIVE_RUN"
    mkdir "$run"
else
    run=$(mktemp -d "$work_root/hefra-p1-XXXXXXXX")
fi
run=$(cd "$run" && pwd)
mkdir "$run/plan" "$run/tmp"
export ARTHAS_PLAN_WORKSPACE="$run/plan" TMPDIR="$run/tmp"
export HEFRA_RUNTIME_LIB=${HEFRA_RUNTIME_LIB:-"$root/build/runtime-cuda/libhefra_runtime.so"}
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
echo "B4.7.3 host=$(hostname) job=${SLURM_JOB_ID:-local} workspace=$run" >&2
cd "$root"
exec "${HEFRA_PYTHON:-$root/.venv/bin/python}" -Bu -m arthas.plan_server serve
