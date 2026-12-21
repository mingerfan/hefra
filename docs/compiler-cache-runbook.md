# 编译缓存：Agent 临时操作规范

目的是在换进程、目录和 Worktree 时避免无意的冷编译。**缓存不是发布记录，也不是授权。** 以下目录为操作建议，不是新的默认值或统一缓存管理器。

## 先确定本轮输入

|任务|从哪里开始|
|---|---|
|只改 Runtime、对照 Graph，目标和 ABI 不变|用已验部署包、挂载和输入，重新执行部署校验，不必编译模型。生产环境保持 `HEFRA_CUDA_GRAPH=off`。|
|仅改目标或 Stage 2，Stage 1 输入、策略、实现及批准范围不变|直接交接完整的已批准 `.s1` 和独立保存的根摘要，显式指定可信本机缓存。|
|改模型、权重、输入界、规划或数值策略、Stage 1 生产者，或要重新执行源图/回调|从源码编译并重新复核、批准；旧根不能代替本轮输入。可按内容复用 Stage 2 系数。|
|真冷基线、原生/参考后端对拍|逐轮记录配置；真冷使用独立空缓存，未显式传目录时还要隔离 `XDG_CACHE_HOME`。不得为命中而切换 shadow、研究授权或验证模式。|

CLI 在源码树的默认目录是 `<repo>/build/cache`；安装态用绝对的 `$XDG_CACHE_HOME/hefra`，否则用 `~/.cache/hefra`。该目录也可能有按输出路径划分的参数库，**只有显式 `--cache-dir` 才传给 Stage 2 作为派生缓存**。没有公共 `HEFRA_CACHE_DIR` 开关。API `compile_stage1(cache_dir=...)` 在 trace、选案后才查缓存，要求目标路径不存在且与缓存同文件系统（硬链接）；CLI 跨盘时会禁用这一缓存。`run_full stage1` 不传这个参数，`--cache-dir` 与 `--stage1-sha256` 仅适用于其 `cuda` 步骤。

## 固定环境，每轮新建输出

以下为仓库根目录下的 [ResNet-20 D3](../benchmarks/resnet20_native/README.md) 示例。使用当前用户独占、可信的本机绝对路径，避开会清理的 Worktree 或作业目录，预留能同时容纳缓存、产物和临时文件的空间；多机各自管理。按本机可信工具链固定 `HEFRA_NVCC` 和需要的 `HEFRA_PTXAS`。此处是离线编译，不暴露 GPU。

```bash
set -euo pipefail
umask 077
BASE="$HOME/.cache/hefra-d3-experiments"
CACHE="$BASE/derived"
export TMPDIR="$BASE/tmp" CUDA_VISIBLE_DEVICES=''
mkdir -p "$CACHE" "$TMPDIR" "$BASE/runs"
export HEFRA_COMPILER_BACKEND=native HEFRA_CPU_SIMD=auto HEFRA_CUDA_GRAPH=off
full() { uv run --locked python -m benchmarks.resnet20_native.run_full "$@"; }
```

尚无获批上游时，从源图开始。只编译一次可省略 `--cache-dir`，避免建立系数缓存的开销。

```bash
UP=$(mktemp -d "$BASE/runs/upstream.XXXXXXXX")
full stage1 "$UP" --d3
full prepare "$UP" --seed 17 --samples 1 --workers 8
full cuda "$UP" --seed 17 --sm 80 --cache-dir "$CACHE"
```

在可信发布端独立复核 `stage1.json` 的 `stage1_sha256`，按输入和策略保存批准记录。根不是 `sha256sum manifest.json`，**不得从待验数据中现取摘要当作批准**。保留完整 `model.s1/` 以及对应的 `stage1.json`、`seed17/prepare.json`。后者含本次实际 EVK 身份；部署还须保留对应 EVK、输入和完整参数库。

后续进程重新设置环境，将 `UP` 设为获批目录，`APPROVED_ROOT` 从独立记录取得。只重编译，不把先前发布的参数库带入新目录：

```bash
: "${UP:?missing approved release}" "${APPROVED_ROOT:?missing independently approved digest}"
OUT=$(mktemp -d "$BASE/runs/recompile.XXXXXXXX")
mkdir "$OUT/seed17"
cp -a --reflink=auto "$UP/model.s1" "$OUT/model.s1"
cp "$UP/stage1.json" "$OUT/"
cp "$UP/seed17/prepare.json" "$OUT/seed17/"
full cuda "$OUT" --sm 80 --seed 17 --cache-dir "$CACHE" --stage1-sha256 "$APPROVED_ROOT"
```

复制不计编译时间；同盘且上游不可修改时可用 `cp -al`。直接调用 `compile_stage2_cuda(..., expected_stage1_sha256=..., cache_dir=...)` 可传原 `.s1` 路径。固定上游仍须独立重开、核对根及所有载荷。

## 如何排查和报告

1. 核对实际命令、主机、用户、`realpath "$CACHE"`、文件系统与清理策略。首次填充不算异常。不要信任其他用户的 Pack。
2. `coeff-v1/<context_id>/` 仅供显式指定缓存、且实际选中 `coeff` 的原生 CUDA 路线。核对 raw 字节与长度、scale 精确位、上下文、slot map 和编码器版本。换 SM 可复用系数，`raw/pt` 及 Python/shadow 不使用该缓存不能算 miss。
3. `cuda-kernels/` 默认走 XDG 或显式目录。核对 SM、宏、实际 CUDA 源和 sidecar、传递头、工具路径与内容、`PATH`、`TMPDIR`、搜索路径和 nvcc 注入参数。Worktree 与虚拟环境路径也会影响命中。工具链证据不全时只编译、不发布；不可跳过预处理、指纹检查或 CUBIN 审计，也不能强指旧 SDK 掩盖改动。
4. `run_full cuda` 发现 `seed17/cuda-params/manifest.json` 会只做规划。检查 `published` 为 `true` 才算完整发布；这不是最终 bundle 缓存。命中率不能从耗时、文件数或 `published` 推测。有探针时记录 `offline.run_batch` 的 **coeff** 任务和真实代码生成、ptxas 调用（排除版本、预处理与 dry-run）；无探针注明“未观测”。
5. 根、权限、来源或完整性错误不当作 miss。停止并保留诊断，核对输入与批准记录，必要时在新私有目录重建。不得修改预期摘要、放宽权限或边读写边清理。

交付时区分从源图、首填、固定上游全发布与 plan-only。附 commit、硬件、工具链、缓存绝对路径、模式、发布状态、任务证据、产物对照和异常。只在同目标、同参数身份且预期输出不变时要求 bundle 和参数逐字节相同。详见[复用契约](roadmap/v0/05-compiler-system-spec.md#33-原生编译器-e1e4-的复用边界)与[E1/E4 复测](roadmap/compiler-acceleration/e1_e4/README.md)。
