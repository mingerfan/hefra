# B4.6.1R.4：N=65536 全宽 u32 / u64 原语对拍

`wide.py` 比较**同一份** Stage 1 工件的两种物理表示 `canonical_u32_le`、`canonical_u64_le`。这是原语测试，不是一次刷新，也不改 B4.5 的 59/60 位素数。每个方案单独对拍，不要求换 P 后的密文相等。

## 复现

在仓库根目录执行。每个 CPU 图运行一次；密钥生成 `workers=1`，各图、格式、方案串行。无需 GPU。只测 CPU 可省略导出参数；离线导出使用支持目标 SM 的 CUDA 编译工具链、一个**空目录**和目录外的可信缓存。缓存、临时文件和输出建议放在同一文件系统，以便硬链接完整 EVK。

```sh
mkdir -p build/b461r-wide/tmp
export TMPDIR="$PWD/build/b461r-wide/tmp" OPENBLAS_NUM_THREADS=1 HEFRA_JOBS=2 CUDA_VISIBLE_DEVICES=''
HEFRA_TEST_NATIVE=1 uv run --locked python -m unittest benchmarks.ckks_bootstrap.test_wide
# 只跑一对 CPU 计划
uv run --locked python benchmarks/ckks_bootstrap/wide.py --schemes q43p11 --cases rescale_high
# 全部 18 对 CPU + 36 个 SM80 单卡离线包
uv run --locked python benchmarks/ckks_bootstrap/wide.py --cache-dir build/b461r-wide/cache \
    --export-dir build/b461r-wide/sm80 --target targets/1x_a800_pcie.toml
# 一个目标也可以是受检的多卡域；此例为 V100 双卡的编译命令
uv run --locked python benchmarks/ckks_bootstrap/wide.py --schemes q43p11 \
    --cache-dir build/b461r-wide/cache --export-dir build/b461r-wide/mesh \
    --target targets/2x_v100_pcie.toml
```

`--schemes`、`--cases` 均可多选。单测另设 `HEFRA_TEST_BOOTSTRAP_LARGE=1` 会复跑整个 CPU 矩阵。不要用 `-O`。完整导出约 4.6 GiB；每图一个双分量输出，最大 43 MiB，不合并超出 HOST_VIEW 限制的结果。

部署机只需可信导出目录、标准库和匹配的独立 CUDA Runtime；先限定获准使用的、数量及 SM 与导出目标一致的设备。以下命令为**真机验收**，不是离线验证步骤：

```sh
p=/path/to/sm80
# 独立核对可信 manifest 中的输入和 CPU 文件；M2 的单输出接线本身不校验这两个摘要。
python3 -ISu - "$p" <<'PY'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
seen = set()
for row in json.loads((root/'manifest.json').read_bytes())['cases']:
    files = [(row['inputs'][0], row['input_sha256']), (row['cpu_expected'], row['cpu_sha256']),
             (row['bundle'], row['bundle_sha256'])]
    files.extend((rel, Path(rel).stem) for rel, _, _ in row['mounts'])
    for rel, digest in files:
        if (rel, digest) not in seen:
            h = hashlib.sha256()
            with (root/rel).open('rb') as src:
                for block in iter(lambda: src.read(1 << 22), b''):
                    h.update(block)
            if h.hexdigest() != digest:
                raise SystemExit('wrong digest: ' + rel)
            seen.add((rel, digest))
PY
python3 -ISu "$p/test_m2_multigpu_golden.py" --verify-exported "$p" \
    --runtime-lib /path/to/libhefra_runtime.so --repeat 3 --report-json wide-gpu.json
# 可追加 --case q43p11_rescale_high_u32 只跑一个图。
```

复用 M2 的单输出接线格式（`suite=mod_raise`），**实际原语看 `case`**。`expected` 和 `cpu_expected` 指向同一个 CPU 文件；真机逐次比较所有密文余数，不在部署机解密，也不把该文件算作第二个 Oracle。`manifest.json` 记录工件与上下文摘要、物理格式、输入和 CPU 结果 SHA-256、真实基长度、输入输出 scale bits、数值状态和样本误差。发布端按内容摘要核对 CPU/CUDA 所用 EVK 和 PT，调用 Runtime 的 `hefra_bundle_verify` 离线验证 CUDA 包；不开 Session、不探测设备。

## 参数与检查

三个方案均用 `rational`、`128-bit-ternary`。Q34 按 `Q34_BITS` 和 9 个 32 位 P 的总需求，从每种位宽 `w` 的 `2**w-2*N+1` 开始按 `2*N` 递减搜索素数，再在该位宽内逆序分配。Q43 仅复现 `gpu-api@6157b3f6` 的 `bench/bootstrap_agent22/q43_p22.h` 数值，保留原顺序，P 取前缀。所有方案均有大于 `2**31` 的素数。用整数检查 `∏(Q‖P) ≤ 2**1770`、`∏P > max ∏digit`；Q43/P13 和 P22 超总预算，P10 不满足 digit 下界，均拒绝。

| 方案 | 原始 digit 长度 | log₂ ∏(Q‖P) | log₂(∏P / max ∏digit) | 每把完整 EVK，u32 / u64 MiB |
| --- | --- | ---: | ---: | ---: |
| q34p9 | 9,9,9,7 | 1355.738 | 0.079 | 86 / 172 |
| q43p11 | 11,11,11,10 | 1708.401 | 0.134 | 108 / 216 |
| q43p12 | 11,11,11,10 | 1740.392 | 32.125 | 110 / 220 |

Q 后的数字是**物理素数数目**。逻辑层为从 Q2 到 Qtop 的所有前缀，跳过 Q3 和 Q(top−3)。全部使用完整 `[原始 digit][Q‖P][b,a][N]` 源文件；低层 CUDA 投影不是更短的源密钥。按无符号整数扩宽检查全部输入、输出、完整 EVK（包括低层未读部分）和 `encode_route='pt'` 生成的 NTT 明文。两种格式共用已验证的 RNS 端口，并按真实逐节点 binary64 运算核对 scale，不重新标记。

- `mod_raise`：两分量分别 `INTT → rns.mod_raise → NTT`，联合居中 Q2 后扩到完整 Q，scale 不变。用确定性系数覆盖 `±⌊∏Q2/2⌋` 及其相邻值、单 limb 边界和随机值。输出经客户端 INTT 后逐项对照 Python 整数 `((x+h) % d - h) % q`，其中 `d=∏Q2`、`h=d//2`。这是联合居中的独立算术检查，共用客户端 NTT，不是解密槽精度测试。
- 其余图：`Random(41)` 生成 32768 个复数槽，实部和虚部均在 `[-0.5,0.5]`，`CkksClient(seed=17)`，nonce 43，输入 scale `2**45`。`rotate` 为左旋 1，`conjugate` 为共轭，`relin` 先平方再重线性化，均保留完整 Q；平方输出 scale `2**90`。公开、复用的测试种子和 nonce 不可用于生产。
- `rescale_low` 走 `Q6 → Q5 → Q4 → Q2`，`rescale_high` 走 `Qtop → Q(top−1) → Q(top−2) → Q(top−4)`。先左旋 1，再三次乘 `0.125` 并执行真实 `rescale_next`；每次 PT scale 为该层 `ctx.divisor(level)`。前两次单删，第三次双删对应**一次**逻辑除法。验证实际中间密文 scale 和两个分量的 4 次 `rns.rescale_last`、2 次 `rns.rescale_basis`，无 `drop_limbs`。解密参考为左旋后除 512。所有加密图逐槽检查复数绝对误差 `<1e-5`。

## 本地样本（CPU + SM80 离线，不含 GPU 执行）

18 对输入、输出与参数均逐余数一致，输出每种格式共 77,856,768 个余数。输入和除 `relin` 外的输出 scale bits 为 `42c0000000000000`，`relin` 输出为 `4590000000000000`。以下为固定样本最大复数槽误差：

| 方案 | rotate | conjugate | relin | rescale_low | rescale_high |
| --- | ---: | ---: | ---: | ---: | ---: |
| q34p9 | 4.13e-9 | 3.38e-9 | 2.51e-11 | 2.61e-9 | 3.18e-9 |
| q43p11 | 2.84e-9 | 2.69e-9 | 2.51e-11 | 3.14e-9 | 3.51e-9 |
| q43p12 | 2.63e-9 | 3.07e-9 | 2.51e-11 | 2.54e-9 | 3.11e-9 |

## A800 真机对拍

与[执行基线](baseline.md)使用同一版 Runtime，`gpu9` 作业 `6910480`。部署前复核每个输入、CPU 金标、参数文件和程序的 SHA-256。单卡 36 个配置，Q43/P11 双卡 P2P 12 个、host-staged 4 个；每配置预热一次、稳态三次，**52 个配置共 208 次调用**全输出逐余数匹配各自 CPU，关闭后无残留。下表为 `steady_exec_ms`，每格 **u32 / u64**，含普通文件流式加载和输入上传，不含末端下载，非纯算术耗时。`—` 未测。

| 参数与链路 | ModRaise | rotate | conjugate | relin | rescale_low | rescale_high |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q34/P9 单卡 | 1.41 / 1.51 | 15.14 / 28.86 | 15.35 / 30.06 | 16.02 / 29.45 | 4.13 / 6.36 | 19.94 / 36.80 |
| Q43/P11 单卡 | 1.42 / 1.56 | 19.81 / 38.10 | 19.91 / 38.29 | 20.26 / 38.17 | 4.23 / 6.59 | 24.38 / 46.03 |
| Q43/P12 单卡 | 1.40 / 1.52 | 20.59 / 37.62 | 20.33 / 37.57 | 20.00 / 37.98 | 4.38 / 6.51 | 25.33 / 46.22 |
| Q43/P11 双卡 P2P | 1.87 / 2.44 | 20.36 / 30.87 | 19.19 / 30.81 | 19.70 / 31.26 | 4.18 / 6.89 | 24.54 / 44.39 |
| Q43/P11 双卡 staged | — | 45.49 / 71.30 | — | — | — | 51.81 / 88.98 |

每对实测 H2D、D2H、P2P 与 staged 字节均减半，时间不等比例缩短。Q43/P11 低层单卡 EVK 投影为 8.5 / 17 MiB，另有 3.75 / 7.5 MiB PT；不是源密钥被压缩。双卡高层旋转使用四个 digit 与精确模归约，P2P 为 54 / 108 MiB。这里检查的是逐素数的模加结果，不代表可在 u32 中直接累加未归约的整数。多卡显式关闭合并 PT slab，仍需将一个 PT 的行按 `rank, rank + ranks, ...` 排列为 `raw`。直接拿单卡 PT 文件摘要作对照会误拒；导出器从 CPU 规范序按原始行独立重排并验证摘要。多卡只要有一个工作基不满足前缀约束就不能套用这个测试。

显式升基图 Stage 1 两种状态及 Stage 2 均为 `Unknown`。其余图 Stage 1 为 `Verified`；当前 v1 带 feature bits 的计划没有批准记录，**u32 的 Stage 2 仍为 `Unknown`**，u64 为 `Proven Safe`。预算、固定样本、逐余数一致和离线验包都不能替代安全或精度证明。
