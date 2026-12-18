# Q43/32-bit ResNet-20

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
