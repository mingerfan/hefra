#!/bin/bash
#SBATCH --job-name=ling-hefra
#SBATCH --partition=dzagexclu12
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=00:45:00
# Run from the directory containing the exported CASE.tgz archives.
set -eo pipefail
umask 077
export LC_ALL=C LANG=C
if ! type module >/dev/null 2>&1; then . /etc/profile.d/modules.sh; fi
module load anaconda3/2023.09 compiler/gcc/13.3.0 nvidia/cuda/12.3
set -u

BASE="${HEFRA_TIER1:-$HOME/hefra-tier1}"
ROOT="${HEFRA_ROOT:-$BASE/hefra}"
WORK="$SLURM_SUBMIT_DIR"
DRIVER="${LING_DRIVER:-$ROOT/frontends/arranger/scripts/run_ling_router_cuda.py}"
SHM=$(mktemp -d "/dev/shm/ling-$SLURM_JOB_ID.XXXXXXXX")
trap 'rm -rf "$SHM"' EXIT
mkdir -p "$SHM/tmp" "$SHM/cache" "$WORK/evidence/$SLURM_JOB_ID"
export PATH="$BASE/tools/bin:$BASE/bin:$BASE/py312/bin:$PATH"
export LD_LIBRARY_PATH="/public/software/compiler/gcc-13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$ROOT:$ROOT/frontends/arranger:${PYTHONPATH:-}"
export HEFRA_PROFILE=aot-cuda HEFRA_CUDA_ARCH=80 HEFRA_JOBS=6 HEFRA_CUDA_GRAPH=off
export HEFRA_NVCC="$BASE/bin/nvcc" HEFRA_CUDA_KERNEL_DIR="$ROOT/runtime/cuda"
export HEFRA_RUNTIME_LIB="${HEFRA_RUNTIME_LIB:-$BASE/runtime-cuda-8c7c62f/libhefra_runtime.so}"
export TMPDIR="$SHM/tmp" XDG_CACHE_HOME="$SHM/cache" PYTHONDONTWRITEBYTECODE=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

[[ $# -gt 0 && -f "$DRIVER" && -f "$HEFRA_RUNTIME_LIB" ]] || exit 2
status=0
for name in "$@"; do
    [[ "$name" =~ ^ling[a-z0-9_]+$ ]] || exit 2
    tar -xzf "$WORK/$name.tgz" -C "$SHM"
    python -u "$DRIVER" "$SHM/$name" "$SHM/art/$name" \
        "$WORK/evidence/$SLURM_JOB_ID/$name.json" \
        --target "$ROOT/targets/1x_a800_pcie.toml" || status=1
    rm -rf "$SHM/art/$name" "$SHM/$name"
done
exit "$status"
