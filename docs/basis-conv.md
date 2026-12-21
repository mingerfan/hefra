# Basis Conversion：SM70 留出形状复测

[选择策略](roadmap/v0/05-compiler-system-spec.md#35-单卡-cuda-basis-conversion-选形)只针对已测镜像。探索数据为 ResNet-20 D3 的一次 off/on CUPTI 对齐：D=11 大 L 有收益，D=3、6、8 有退化。先限定 D=11、L=24..54，再取该范围内原 trace **没有**的全部 L：24、26、29、32、35、37、40、46、48、49、51。每个 L 测两种数据布局：非连续选行、目的包含所选模数；连续选行、目的与源不交（suffix 的投影阶段）。另测 D/L=3/45、8/48、12/46、11/9、11/22 作为范围外对照。测试用独立素数与随机整数，不需要模型、EVK 或密文样本。

## 结果与局限

单卡 V100-SXM2-32GB，SM70，N=65536，`HEFRA_U32_BITS=32`；nvcc 12.2.140 生成 PTX，ptxas 12.9.86 汇编，未锁频。三路为 `4d502ba` 的 Garner+ModUp、同一基线的通用融合、候选镜像的强制融合。每形状每路先逐字节比对 Python 任意精度居中余数（含半积两侧），再各预热 64 次；CUDA Event 计时每批 64 次，三路全排列重复两轮，每路取 12 批的中位数。只计同一流的转换，包含连续发射开销，不含初始化、拷贝、NTT 或修正。**这组微基准不代表整网收益**。

- 两次独立进程、每次 22 个入选形状/布局均比两种基线快。各形状相对双发射的降幅中位数分别为 15.33%、15.29%（两次总范围 10.78%–18.31%）；相对通用融合为 7.79%、7.86%（5.56%–8.63%）。每个形状等权，不按模型频次加权。
- 第二次普通选行的微秒数（双发射 / 通用融合 / 候选融合）：11/24 为 77.04 / 72.54 / 68.48，11/51 为 136.65 / 122.13 / 112.18，8/48 为 89.38 / 107.42 / 103.98。范围外对照测的是强制融合，不表示 `auto` 会采用它。个别对照正向也不扩展策略。
- 该 SM70 镜像中 `basis_conv_u32` 由 32 增至 38 寄存器，u64 仍为 56。SM70、SM80 × 30/31/32 位的六个候选镜像各 89 个入口均通过 CUBIN 审计、≤64 寄存器，stack/local、spill load/store 均为零。SM80 仅离线审计。另在 V100 验证完整 suffix 双发射和融合，包括 L=23/24/54、尾加、反向及正向两阶段 NTT。

## 集成后完整 ResNet-20 D3 复测

同一张 V100-SXM2-32GB，`N=65536`、Q43/P11、u32、`coeff`、单卡异步常驻、16 GiB 参数预算、Graph 关闭。固定已验证 `.s1`（`014bdc75…`）、seed 17 的 225 个真实 EVK 和同一份参数库。顺序为基线 → auto → off → off → auto → 基线；每组两个独立 Session，每个预热 1 次、稳态 3 次。下表为 6 次稳态的中位数，不含编译、校验挂载、打开 Session 和客户端加解密。另一次在其他 V100 上的连续测量发生明显降频，整轮未混入下表。

| 镜像及策略 | 推理站点 | exec ms | 调用端到端 ms |
|---|---:|---:|---:|
| `4d502ba` 默认 | 109,425 | 3858.262 | 3939.117 |
| 集成 64K NTT、MAC/KS，`basis_conv=off`（默认） | 109,425 | 3362.378 | 3440.033 |
| 同一集成镜像，`basis_conv=auto` | 105,978 | 3281.881 | 3355.635 |

**只比较后两行**，选形在集成镜像上再减少 3,447 次发射，端到端中位数再降 84.4 ms（2.45%）。首尾两行的 14.81% 包含 NTT 和 MAC/KS，不能全部计给融合。各组预留显存均为 15,837,105,592 B，所有调用输出密文与基线逐字节相同，重新解密最大复数误差 `1.635e-6`。这是一个输入的回归，不是精度认证，也不代表其他 SM 的收益。要使用选形，编译时传 `stage2_fusions={'basis_conv': 'auto'}`，不需要改 Runtime。

## 微基准复测

使用已准备好 Hefra 与 pytest 的环境、受信工具链和空闲的专用 V100；按[缓存规范](compiler-cache-runbook.md)隔离临时输出。以下命令在仓库根执行，`HEFRA_NVCC`、`HEFRA_PTXAS` 为实际工具的绝对路径；`cuobjdump` 也须在 PATH。保留基线源码，不以当前镜像同时充当两路基线。

```bash
set -euo pipefail
umask 077
D=$(mktemp -d)
export CUDA_VISIBLE_DEVICES='' TMPDIR="$D" XDG_CACHE_HOME="$D/cache" HEFRA_TEST_NATIVE=1
mkdir "$D/base"
git archive 4d502ba runtime/cuda runtime/include include/hefra | tar xf - -C "$D/base"
cmp "$D/base/runtime/cuda/rns_dispatch_kernels.meta.json" runtime/cuda/rns_dispatch_kernels.meta.json
build() {
  "$HEFRA_NVCC" --ptx -O3 -arch=compute_70 -DHEFRA_U32_BITS=32 \
    "$1/runtime/cuda/rns_dispatch_kernels.cu" -o "$D/$2.ptx"
  "$HEFRA_PTXAS" -v -O3 -arch=sm_70 "$D/$2.ptx" -o "$D/$2.cubin"
}
build "$D/base" base
build . candidate
python -m pytest -q tests/test_stage2_cuda_microarch.py -k 'static_image_audit or basis_conv'
```

执行前后均用 `nvidia-smi -i <物理序号>` 核对 index、完整 UUID、型号、无进程、显存占用/利用率及未纠正 ECC volatile/aggregate 均为 0；不满足即停止。仅设单卡完整 UUID，不把 CUDA 逻辑序号当成物理序号。

```bash
export CUDA_VISIBLE_DEVICES="${V100_UUID:?full GPU UUID}" HEFRA_CUDA_ARCH=70 HEFRA_TEST_CUDA_STAGE2=1
python tests/basis_conv_probe.py "$D/base.cubin" "$D/candidate.cubin" > "$D/samples.jsonl"
python -m pytest -q tests/test_stage2_cuda_microarch.py::test_device_basis_conv_suffix
```

[探针](../tests/basis_conv_probe.py)在加载前重新审计两个镜像和导出表，打印 SHA-256，并逐行输出形状、每路微秒中位数和原始批样本。此次基线、仅改 Basis Conversion 的独立候选 CUBIN SHA-256 分别为 `8294c4076792a4db14b4d8afc94ecbe489a9f635844dfac7d2cd338180ff6a1a`、`56e2fcd8ad1bc07356c44cd77accaefa79471db433fc5546fe9b733a859e0e96`；其他工具链或合并后的镜像应重新审计和测量，不用这些摘要代替校验。
