# Q43/32-bit ResNet-20

## B4.6.7 Phase 3 — Stage 2 Bit-Exact 静态核融合全开 + Track S3 编译加速

[整网 Phase 3 实测](b467-phase3-results.md) · [机器可读记录](b467-phase3-results.json) · [单站 Q43 Phase 3 演进](../ckks_bootstrap/q43-phase3-results.md)。基于 `main@e8bf194`，在 D3 上默认开启 7b（`cancel_ntt`、`madd`、`pt_view`）、7c（`ks_digits`、`multi_mac`）与 7d.2（`ntt_mod_down`、`ntt_rescale`）全部单卡静态 CUDA bit-exact 融合，并启用 Wave-1 Track S3（有界 MLIR 类型/属性缓存 + 普通模板明文去重）：

- **稳态 exec（18 样本合并中位数）**：A800 `5.253 → 4.456 → 3.308 s`（较 Phase 2 D3 −25.76% / 1.347×，较初始 A −37.02% / 1.588×）；V100 `7.382 → 7.033 → 4.520 s`（较 Phase 2 D3 −35.74% / 1.556×，较初始 A −38.77% / 1.633×）；
- **推理 kernel 数**：`175,758 → 109,425`（−37.74%，`pt_unpack = 0`），Runtime 预留显存 `14.772 → 14.749 GiB`（−23.25 MiB）；
- **Stage 1 编译耗时（Track S3）**：`1550.299 → 723.540 s`（2.143×），Stage 1 根摘要与全部 6 组输出密文均 100% 逐余数一致。

## B4.6.6 Step 6g — 18 站共享 C2S 三层 Double Hoisting

[双站与整网实测](b466-6g-c2s-results.md) · [原始逐次记录和 CUPTI 汇总](b466-6g-c2s-results.json)。**仅在大内存编译机执行大环步骤**。沿用下节流程，先 `ulimit -Sn 65536`（整网 CPU 计划有 8053 个挂载），使用新工作目录，将 `full stage1` 换为 `full stage1 --d3`，两个 CUDA 目标都省略 `--parameter-budget-bytes`（D3 默认 16 GiB，A 仍为 12 GiB）。无需在后续步骤重复指定 D3。`full audit` 重放 Region 提案、KS 绑定和 18 站模板，分别记录静态 PT 引用与动态使用。D3 汇总要求两卡各一次独立 CUPTI 和显存探针，`boot_parts` 的 EvalMod 含末端恢复。先保留所有密文与 CPU Golden，直到 `summarize_full` 完整对拍结束。

双站在同一编译机、仓库根、单独的空目录 `$twice` 运行，使用下节的 CUDA 工具链：

```bash
for c in A D3; do
  uv run --locked python -m benchmarks.ckks_bootstrap.q43_twice_gpu "$twice" "$c"
done
# 在对应 GPU 的临时目录中，分别进入各 case 的 pack/；sm=70 或 80。
python3 -ISu verify_twice.py --runtime-lib "$RT" --sm "$sm" --repeat 9 > "../$sm.json"
# 将两个结果文件带回编译机 $twice/$c/ 后合并：
uv run --locked python -m benchmarks.ckks_bootstrap.q43_twice_gpu "$twice" summary > "$twice/summary.json"
```

任一部署只需 1 张卡，按下节选健康 V100 或申请 `gpu9`，使用含 `EMBED_P` 和 CUPTI 的 Runtime。双站的三个输出均在 Invoke 返回后验证；整网只下载末端 Q2。报告 JSON 的 `q43_twice` 为上面的 `summary.json`，`resnet20` 为下节 `summarize_full` 产生的 `results.json`（含 `comparison_b473`）。归档 JSON 后删除所有大工件。

小内存机器只核对 PT 库存和已归档的对拍、精度、计时与 CUPTI 记录，不触发原生构建：

```bash
uv run --locked --offline --with pytest python -m pytest -q tests/test_b466_6g_multisite.py -k 'not signed512'
```

在大内存编译机上，下节的 `HEFRA_TEST_NATIVE=1` 回归命令另加 `tests/test_region_c2s_signed.py tests/test_b466_6g_multisite.py`，包含双站 SIGNED512 入口漂移与定义共享测试。

## B4.7.3 — 单次 Invoke 整网

### Arthas 调度实验

[原生 MCP 工作流](../../arthas/plan_server/README.md#native-p23)复用整网和客户端，
可用同一密文比较单卡与双卡循环分片。导出清单记录实际 rank、传输方式和初始化及稳态的计划加载量。
`verify_gpu.py --uuids` 按传入顺序绑定物理设备，逐次检查运行计数器和输出。
`--adaptive` 只用于单图筛选，`--trace` 只用于单图诊断，两者互斥。
原来的单卡全驻留清单沿用零稳态加载检查。下文独立复现步骤继续适用。

### 独立复现

[整网实测](b473-full-results.md) · [机器可读记录](b473-full-results.json)。`full.py` 把同一套 BSGS map 串成一个 Q25→Q2 函数；独立 CHW 参考不用槽布局。固定权重 seed 20，图像 seed 0/1/2，主秘密 seed 17/23。下列各步在仓库根运行，`HEFRA_NVCC`、`HEFRA_PTXAS` 与下文相同。建议预留 48 GiB 临时盘；若空间紧张，每套密钥验收后可先删除部署包、EVK 和 CPU/CUDA 参数目录，保留小型 JSON、模型 bundle 及输出密文供汇总。部署端不需要秘密，返回的仅是最终密文和性能记录。

```bash
export HEFRA_JOBS=4 OPENBLAS_NUM_THREADS=1
uv run --locked --offline hefra --extra-ext benchmarks/resnet20_native --build-only
w=$(mktemp -d "$PWD/benchmarks/resnet20_native/.b473.XXXXXXXX")
export TMPDIR="$w"
full() { uv run --locked --offline python -m benchmarks.resnet20_native.run_full "$1" "$w" "${@:2}"; }
full stage1
full audit
seed=17     # 这一组验收结束后，重复以下步骤改为 23；不必重编 Stage 1
full prepare --seed "$seed" --workers 3
if [ "$seed" = 17 ]; then full cpu --seed "$seed"; fi
for sm in 80 70; do
  full cuda --seed "$seed" --sm "$sm" --parameter-budget-bytes 12884901888
done
full export --seed "$seed" --pack "$w/pack$seed"
```

`stage1` 保存 `model.s1` 并独立重载；`audit` 在同一策略下重放应用 Gate 1A 和私有模板，核对重载后的每个 CT pack、应用 PT 及实际系数去重。`cpu` 只对该密钥的第一张图产生 Golden。两个 CUDA 目标共用一份已核实的参数库；第二次编译不重复发布权重。`--pack` 也可以指定已有的 `"$w/seed$seed"` 作原地发布；此时严格按 `deploy.txt` 打包（`tar -C "$w/seed$seed" -cf - -T "$w/seed$seed/deploy.txt"`），不发送本地参考或种子准备记录。

**固定 `.s1` 重编译**：测 D3 时首次用 `full stage1 --d3`，按上例 `prepare` 后，首轮和后续轮都显式传入同一个私有 `--cache-dir`。后续轮使用独立保存并批准的 `stage1_sha256`，而不是把待验目录自己的清单当作授权：

```bash
full cuda --seed 17 --sm 80 --cache-dir "$w/cubins"
full cuda --seed 17 --sm 80 --cache-dir "$w/cubins" --stage1-sha256 "$APPROVED_ROOT"
```

省略 `--cache-dir` 时改用默认 XDG 静态镜像缓存，不持久化系数。`--stage1-sha256` 不省略载荷验证。已有 `seed17/cuda-params/manifest.json` 时驱动只重做规划、生成 bundle；要对比**含发布**的编译时间，每轮用新的工作目录，带入同一 `model.s1/`、`stage1.json` 与 `seed17/prepare.json`，不带入 `cuda-params/`。跨 SM 可共用系数，不共用静态镜像。详见[编译加速记录](../../docs/roadmap/compiler-acceleration/README.md)。

将包解在单卡临时目录，按下节的环境、Slurm 分配（本轮 `--time=00:20:00`）或健康 V100 完整 UUID 绑定运行。`sm` 为 80 或 70。另起进程采样，不能用 trace 计时替换常规中位数。加载对应 CUDA 12.2 模块后设置 `CUDA_HOME`（V100 可用 `/usr/local/cuda-12.2`）；若只拿到 host trace，检查 `libcupti.so.12` 的搜索路径并重采。

```bash
python3 -ISu verify_gpu.py --runtime-lib "$RT" --sm "$sm" --repeat 3 --result normal
if [ "$seed:$sm" = 17:70 ] || [ "$seed:$sm" = 23:80 ]; then
  export LD_LIBRARY_PATH="$CUDA_HOME/extras/CUPTI/lib64:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
  HEFRA_TRACE_GPU=1 HEFRA_TRACE_INVOKE=2 HEFRA_TRACE_EVENTS=4194304 HEFRA_TRACE_FILE="$PWD/net.pftrace" \
    python3 -ISu verify_gpu.py --runtime-lib "$RT" --sm "$sm" --repeat 1 --primary-only --result profile
fi
if [ "$seed" = 23 ]; then
  # 可选：独立进程探测含上下文的显存。只返回本进程的 UUID 和 MiB。
  nvidia-smi --query-compute-apps=pid,gpu_uuid,used_gpu_memory --format=csv,noheader,nounits --loop-ms=200 > mem.csv &
  mon=$!
  python3 -ISu verify_gpu.py --runtime-lib "$RT" --sm "$sm" --repeat 1 --primary-only --result memory &
  obs=$!
  wait "$obs"
  kill "$mon"; wait "$mon" || true
  awk -F', ' -v pid="$obs" '$1==pid {print $2,$3}' mem.csv > memory/samples.txt
fi
```

取回结果后立即清理远端临时目录（实际部署用 `EXIT` 清理钩子）。`normal` 和按需采集的 `profile`、`net.pftrace` 或 `memory` 放入本地对应的 `result` 目录，按同一 SM/秘密执行：

```bash
result="$w/result$seed-$sm"
full check --seed "$seed" --result "$result/normal"
if [ -f "$result/net.pftrace" ]; then
  uv run --locked --offline python -m benchmarks.resnet20_native.full_trace \
    "$result/net.pftrace" "$w/seed$seed/sm$sm.hefra" > "$result/phases.json"
fi

# 两卡 × 两主秘密全部完成后运行一次，重验跨卡、CPU、独立探针的完整末端密文
uv run --locked --offline python -m benchmarks.resnet20_native.summarize_full "$w" "$w/results.json"
HEFRA_B473_WORK="$w" HEFRA_TEST_NATIVE=1 uv run --locked --offline --with pytest python -m pytest -q \
  tests/test_b471_q43_scale_sim.py tests/test_b472_resnet20_segments.py tests/test_b473_resnet20_full.py
```

`normal/checked.json` 包含复误差、虚部、尾部及两个独立参考；若有 CPU Golden 则还会逐余数核对主图。归档小报告后删除 `$w` 和临时 trace。`HEFRA_B473_WORK="$w"` 可启用测试中的整网工件重验。不设该变量时仍测试完整 DSL 拓扑、全图逐层明文及真实 Q2 头的 Stage 1 编译重载。

## B4.7.2 — 原生分段与单块

[测量与容量账](b472-segment-results.md) · [逐次记录](b472-segment-results.json)。`packing.py` 生成共用的 BSGS 掩码；`segments.py` 负责原生 DSL、RN64 端口和独立 CHW 对照；`RealRefresh.cpp` 只向 L0 提议固定的实支刷新。没有其他 benchmark 的扩展依赖。`run.py` 不传参数时执行 A 段 CPU 双宽回归。独立测试密钥和合成权重仅用于实验。

在仓库根目录，指定可用的 `HEFRA_NVCC`、`HEFRA_PTXAS`，预留足够临时空间（建议至少 24 GiB，分段传输后及时清理）。不导出 CUDA 可省略 `--export-dir`、`--cache-dir` 和 CUDA 工具链。不要将部署包或缓存纳入版本控制。

```bash
export HEFRA_JOBS=4
uv run --locked --offline hefra --build-only
work=$(mktemp -d "$PWD/benchmarks/resnet20_native/.b472.XXXXXXXX")
export TMPDIR="$work"
for case in relu conv down block; do
  uv run --locked --offline python benchmarks/resnet20_native/run.py "$case" \
    --save-stage1 "$work/$case.s1" --report-json "$work/$case.json" \
    --export-dir "$work/$case.pack" --cache-dir "$work/cubins" || break
done
uv run --locked --offline python -m benchmarks.resnet20_native.capacity \
  "$work/block.s1" "$work/capacity.json" --workers 4
HEFRA_TEST_NATIVE=1 uv run --locked --offline --with pytest python -m pytest -q \
  tests/test_b471_q43_scale_sim.py tests/test_b472_resnet20_segments.py
```

`--artifact` 代替 `--save-stage1` 可重载同一实验的可信 `.s1`，仍跑 Gate 1B 并重放应用 Gate 1A。每个 `.pack` 自含两种 SM 的 u32 包、同一组参数、CPU Golden 与标准库验证器。将它送到单卡临时目录，在包内执行下列**对应**命令；`RT` 指向已有 CUDA Runtime DSO。V100 先用 `nvidia-smi` 确认空闲且 volatile/aggregate 未纠正 ECC 均为 0，`UUID` 填完整 `GPU-…`；验证器还会先创建并销毁 CUDA 上下文。A800 先加载 `anaconda3/2023.09 compiler/gcc/12.2.0 nvidia/cuda/12.2`。若共享目录容量不足，可在同一份 Slurm 分配内先解包到节点本地临时目录再执行 Python。每个实验用退出清理钩子删除远端临时目录，保留标准输出 JSON；归档小报告后删除本地 `$work`。

```bash
srun -p dzagexclu12 -w gpu9 --gres=gpu:1 --time=00:15:00 \
  env LD_PRELOAD=/public/software/compiler/gcc-12.2.0/lib64/libstdc++.so.6 \
  python3 -ISu verify_gpu.py --runtime-lib "$RT" --sm 80 --repeat 5
CUDA_VISIBLE_DEVICES="$UUID" python3 -ISu verify_gpu.py --runtime-lib "$RT" --sm 70 --repeat 5
```

## B4.7.1 — 离线见证

这是**独立数值与规划实验**，不是编译器、加密推理或性能测试。只用 Python 标准库和 NumPy，运行不加载 Hefra/MLIR、密钥或其他 benchmark。权重生成与 degree-7 预算的 ReLU 系数源自 `benchmarks/resnet20_staged/`；这里改为一次完整槽仿真、两层下采样和 18 次带扰动的实投影。详见[逐边规格、全部素数与 L0 门禁](../../docs/roadmap/boot/B4.7.1-q43-scale-plan.md)。

在仓库根目录运行：

```sh
uv run --locked python benchmarks/resnet20_native/simulate.py --samples 3
uv run --locked python benchmarks/resnet20_native/simulate.py --samples 3 --layers
uv run --locked python benchmarks/resnet20_native/simulate.py --samples 1 --edges > /dev/null
uv run --locked --with pytest python -m pytest -q tests/test_b471_q43_scale_sim.py
```

- 默认参数 `--weight-seed 20 --noise-seed 43`，输入为 seed `0..samples-1` 的合成 `3×32×32` 实图，32768 满槽 CHW 前缀。无训练权重和标签。单进程，不计时，不固定 NumPy 线程数；每样本各跑直接 CHW 多项式、直接 CHW ReLU、理想满槽和带噪满槽各一次。
- `scale_plan.py` 构造每个外图 PT 乘、旋转、加法、rescale、投影和刷新端口，并用有理数逐节点重新舍入核对。`--edges` 在标准输出 JSON 附带完整外图（约 5.1 万节点，去掉示例的重定向即可查看）及固定刷新模板的同倍率分组。`bits`/`pt_bits` 是 binary64 十六进制位串，`q` 是物理长度，`level` 是逻辑层。`verify(network(), current_gate=True)` **应拒绝**第一个双删的内部商；正常模式检验评审中的封闭 pair 规则，不等于 Stage 1 已支持。全网另需更精确的理想线性界。
- `simulate.py` 独立比较 CHW 滑窗与稀疏槽索引，含 stride-2 直连投影、尾槽、10 logits。`--layers` 报告各检查点的样本最大值、`bound`（这套实输入和权重的理想上界）、复数 ∞ 误差、虚部与尾部。`.boot1/2` 是刷新前，`.act1/2.pre` 是刷新后。`relative_*` 为逐样本 logits 误差 ∞ 范数除以参考 ∞ 范数再取最大；`top1_sim_poly_relu` 按模拟/多项式/精确 ReLU 排列。
- H32 进位在整数 `[-16,16]` 上做均匀压力抽样；R32 正弦曲率、K17/D30 截断和有界随机复扰动不等于真实 CKKS 噪声。理想尾部严格为 0，带扰动的尾部不强制归零。`Unknown` 不能因样本通过变为 Verified。

三张默认样本：理想满槽与多项式 CHW 最大差 `<1e-12`，最大理想刷新入口约 `0.148804`；模拟 logits 与多项式 / ReLU 的最大绝对差约 `1.47e-6 / 2.92e-2`，Top-1 一致 `3/3 / 0/3`。后者是这个合成夹具上的结果，不是 CIFAR-10 准确率。
