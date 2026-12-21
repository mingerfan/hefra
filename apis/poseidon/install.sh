#!/usr/bin/env bash
# Explicit, source-tree-only install. Never run by Python, CMake or Session open.
set -euo pipefail
cd "$(dirname "$0")"
die() { echo "poseidon install: $*" >&2; exit 1; }
rev=b37549293ca443a357929326dabc733f738a05f7
repo=${POSEIDON_REPO:-https://github.com/mingerfan/poseidon.git}
prefix=$(realpath -m "$1")
cache=$prefix/.build
# Sourcing our own env.sh before reinstalling must not bypass the pin or
# turn an incremental source build into a prebuilt import (e.g. after SM changes).
if [[ ${POSEIDON_BUILD:-} == "$cache"/sm*/poseidon ]]; then unset POSEIDON_BUILD; fi
if [[ -n ${POSEIDON_BUILD:-} && -z ${POSEIDON_SRC:-} ]]; then
    die 'POSEIDON_BUILD requires matching POSEIDON_SRC'
fi
jobs=${JOBS:-4}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || die 'JOBS must be a positive integer'
# Each nested build has its own explicit parallelism and configuration.
unset MAKEFLAGS MFLAGS MAKEOVERRIDES
if [[ -z ${CUDA_HOME:-} ]]; then
    nvcc=$(command -v nvcc || true)
    CUDA_HOME=${nvcc:+$(dirname "$(dirname "$(realpath "$nvcc")")")}
fi
cuda=$(realpath -m "${CUDA_HOME:-/usr/local/cuda}")
[[ -x $cuda/bin/nvcc ]] || die 'set CUDA_HOME to a CUDA toolkit containing bin/nvcc'
sm=${SM:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d '. ' | sort -u || true)}
[[ $sm =~ ^[0-9]{2,3}$ ]] || die 'cannot detect a unique GPU architecture; set SM=70 (V100) or SM=80 (A800)'
"$cuda/bin/nvcc" --list-gpu-code | grep -Fx "sm_$sm" >/dev/null || die "nvcc does not support SM=$sm; check CUDA_HOME and SM"
cmake=${CMAKE:-cmake}
if [[ -z ${POSEIDON_BUILD:-} ]]; then
    version=$("$cmake" --version | awk 'NR == 1 {print $3}') || die 'CMake >= 3.26.4 is required'
    printf '%s\n' 3.26.4 "$version" | sort -VC || die "CMake >= 3.26.4 is required (found $version); set CMAKE=/path/to/cmake"
fi
mkdir -p "$cache"
exec 9>"$cache/install.lock"
flock 9
src=${POSEIDON_SRC:-$cache/src-$rev}
if [[ $src == "$cache/src-$rev" ]]; then
    [[ ! -L $src ]] || die "expected a managed checkout, not a symlink: $src"
    if [[ ! -e $src ]]; then
        tmp=$(mktemp -d "$cache/fetch.XXXXXXXX")
        trap 'rm -rf -- "$tmp"' EXIT
        git init -q "$tmp"
        git -C "$tmp" fetch --no-tags --depth=1 -- "$repo" "$rev"
        git -C "$tmp" checkout -q --detach "$rev"
        mv -T "$tmp" "$src"
        trap - EXIT
    fi
    [[ -d $src/.git && $(git -C "$src" rev-parse HEAD) == "$rev" ]] || die "wrong checkout in $src"
    changes=$(git -C "$src" status --porcelain)
    [[ -z $changes ]] || die "modified managed checkout: $src (use POSEIDON_SRC for local edits)"
else
    src=$(realpath -m "$src")
fi
[[ -f $src/src/poseidon/gpu/CMakeLists.txt ]] || die "expected Poseidon GPU sources at $src"
[[ $src$prefix$cuda != *[[:space:]]* ]] || die 'Makefile paths must not contain whitespace'
# Keep incompatible builds apart. Never reconfigure a caller-owned build.
prebuilt=
if [[ -n ${POSEIDON_BUILD:-} ]]; then
    build=$(realpath "$POSEIDON_BUILD")
    deps=${POSEIDON_DEPS:-}
    if [[ -n $deps ]]; then deps=$(realpath "$deps"); fi
    [[ $build$deps != *[[:space:]]* ]] || die 'Makefile paths must not contain whitespace'
    [[ -f $build/libposeidon_shared.so && -f $build/libposeidon_gpu.a && -f $build/poseidon/util/config.h ]] ||
        die "expected a complete Poseidon GPU build at $build"
    prebuilt=$build:$deps
    echo "Using caller-supplied Poseidon build: $build"
fi
key=$(printf '%s\0' "$src" "$cuda" "${CXX:-g++}" "${CC:-gcc}" "$prebuilt" \
    "${CPPFLAGS:-}" "${CXXFLAGS:-}" "${LDFLAGS:-}" | sha256sum | cut -c1-12)
work=$cache/sm$sm-$key
bridge=$work/bridge
configure() {
    "$cmake" -S "$1" -B "$2" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DCMAKE_INSTALL_PREFIX="$deps" -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_PREFIX_PATH="$deps" "${@:3}"
}
if [[ -z $prebuilt ]]; then
    deps=$work/deps
    build=$work/poseidon
    # Use the vendored sources. RMM needs the same external fmt as spdlog.
    configure "$src/third_party/fmt" "$work/fmt" -DFMT_TEST=OFF -DFMT_DOC=OFF
    "$cmake" --build "$work/fmt" -j "$jobs" --target install
    configure "$src/third_party/spdlog" "$work/spdlog" -DSPDLOG_FMT_EXTERNAL=ON -DSPDLOG_BUILD_EXAMPLE=OFF -DSPDLOG_BUILD_TESTS=OFF
    "$cmake" --build "$work/spdlog" -j "$jobs" --target install
    configure "$src" "$build" -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES="$sm-real" \
        -DPOSEIDON_BUILD_GPU=ON -DPOSEIDON_BUILD_EXAMPLES=OFF -DPOSEIDON_BUILD_DEPS=OFF \
        -DPOSEIDON_USE_ZLIB=OFF -DPOSEIDON_USE_ZSTD=OFF -DPOSEIDON_USE_MSGSL=OFF -DCMAKE_SKIP_RPATH=ON
    "$cmake" --build "$build" -j "$jobs" --target poseidon_gpu
fi
make -j "$jobs" all POSEIDON_SRC="$src" POSEIDON_BUILD="$build" POSEIDON_DEPS="$deps" \
    BUILD="$bridge" SM="$sm" CUDA_HOME="$cuda"
install -Dm755 "$bridge/prepare" "$prefix/bin/poseidon-prepare"
install -Dm755 -t "$prefix/lib" "$bridge/libposeidon_bridge.so" "$build/libposeidon_shared.so"
install -Dm644 bridge/service.h "$prefix/include/poseidon_bridge/service.h"
install -Dm644 "${HEFRA_INCLUDE:-../../include}/hefra/ExtFunc.h" "$prefix/include/hefra/ExtFunc.h"
{
    printf 'export POSEIDON_SRC=%q POSEIDON_BUILD=%q POSEIDON_DEPS=%q\n' "$src" "$build" "$deps"
    printf 'export POSEIDON_BRIDGE_BUILD=%q SM=%q CUDA_HOME=%q\n' "$bridge" "$sm" "$cuda"
    printf 'export POSEIDON_PREFIX=%q POSEIDON_BRIDGE=%q\n' "$prefix" "$prefix/lib/libposeidon_bridge.so"
    printf 'export PATH=%q:"$PATH"\n' "$prefix/bin"
    printf 'export LD_LIBRARY_PATH=%q${LD_LIBRARY_PATH:+:"$LD_LIBRARY_PATH"}\n' "$prefix/lib:$cuda/lib64"
} >"$prefix/env.sh"
printf 'Installed Poseidon GPU (sm_%s). Activate with:\n  source %q\n' "$sm" "$prefix/env.sh"
