# B4：非交互式 CKKS Bootstrapping

`fhe.bootstrap` 已可在 Stage 1 展开为普通 RNS SSA。Stage 2 只处理通用原语，沿用现有 CPU/CUDA 核、分片、调度和 HVM1；不新增方言、Boot 专用运行时指令或黑盒。**小环完整刷新已通过 CPU 和 1/2/3 卡 V100 的 HVM1 真机验收。** 默认不启用实验配方。Gate 1A 仍然拒绝未展开的 `fhe.bootstrap`，不能将升基当作刷新，也不能把 B3 的解密重加密带入模型。

| 阶段 | 验收边界 |
| --- | --- |
| B4.1 工作基提升 | `rns.mod_raise` 已接入。CPU HVM1 对拍 u32/u64 各 1、2、3 个底层素数；V100 1/2/3 卡和 A800 1/2/3/4/8 卡真机逐余数通过，多卡覆盖 P2P 和 host-staged。 |
| B4.2 数学参考 | `tests/oracle/bootstrap.py` 独立于编译器。带噪声的 N=8、16 两分量密文，全槽复数输入，`0 → 2 → 平方 → 1 → 平方 → 0 → 再刷新 → 2`。仅实验参数，不能用于部署。 |
| B4.3 Stage 1 | N=8、16 全槽复数刷新后继续四次方；N=8 再刷新至 level 1。重载 `.s1` 后与独立参考逐余数、逐 scale bit 一致，两组 CPU `.hefra` 的全部输出也逐余数一致。结论为 `Unknown`。 |
| B4.4 端到端（小环已验） | 同一 `.s1` 产出 CPU、单卡和多卡 `.hefra`；V100 10/10 例逐余数通过，SM80 18/18 例仅离线验包。下一步扩到 N=1024/4096，重新审核算法、参数、开销与误差。 |
| B4.5 实用参数与 Benchmark（待做） | 分解大尺寸线性变换，优化 EvalMod 深度，在完整 Q、P 和后续推理预算下审核安全性、输入域与重复刷新误差。 |

## B4.1：`rns.mod_raise`

输入输出都是同一上下文的系数域 `!rns.poly`，无属性。ODS 校验输入有序基为输出基的严格前缀；Stage 1 序列化和重载时还要匹配 `basis_at_level[0]` 与 `basis_at_level[-1]`。对每个系数，用全部底层余数确定模 `D = ∏ B₀` 的唯一代表元 `-D/2 < u < D/2`，再输出各 `u mod q`。各素数均为奇数，无舍入平局。旧 limb 必须原样保留。

对密文的两个分量分别执行 `INTT → mod_raise → NTT`，不改 scale。`mod_up` 只取指定 KeySwitch digit，输出 `B ‖ P`；两者共用 Garner 居中投影计算，但不能互换逻辑算子或分片规则。多卡提升按原始顺序广播底层各行，各目标 rank 由完整底层基计算自己的工作素数；不能对局部 CRT 的有符号结果求和。

## B4.2：为什么还需要 EvalMod

设输入 scale 为 Δ，底层为单素数 q₀，未回绕的含噪相位为 m。分量提升后的整数相位为 `f = m + q₀ I`，其中 I 通常非零。`tests/test_bootstrap_oracle.py` 在客户端检查两半系数都存在非零进位。评估端不接收私钥，不计算 I，不解码。

- `S = N/2`，`E[i,j] = exp(πi · (5^i j mod 2N)/N)`。在 pow5 槽序下 `X^S = i`，因此 `E*/S` 恢复两半实系数构成的复向量。用对角线、旋转、共轭加法分别取实部和虚部，合并常数使两个通道输入都是 `x = 2π f_j / (q₀ 2^r)`。
- 对任意三元密钥，居中分量给出 `|f_j/q₀| ≤ (N+1)/2`。取 `r = ceil(log₂(2π(N+1)))`，使 `|x| ≤ 1/2`。用 10 次 Taylor 多项式按 Horner 顺序求 `exp(ix)`，再平方 r 次。减去共轭即近似 `2i sin(2π m_j/q₀)`，消去整数周期。所有密文乘法均重线性化并重缩放。
- 两通道分别乘 `E · q₀/(4πi Δ)` 和其 i 倍后相加。正弦只在零附近近似线性，原有误差并不会被消除。单次深度为 `2 + 10 + r`。测试用约 58 位 q₀、49 位工作素数和两个 59 位辅助素数，Δ 初值为 `2^49`，逐槽复数绝对误差阈值为 `1e-5`。这不是误差证书或 128 位安全参数。

## B4.3：显式启用实验配方

```python
from hefra.dsl import fhe, fhe_func
from hefra.stage1 import BootstrapProfile, Profile, compile_stage1

@fhe_func(logN=3, input_bounds={'x': 1.})
def refresh(x: fhe.Ciphertext):
    y = fhe.bootstrap(x, target_level=2)
    return y, y**4

# ctx 为调用方给定的实验 CryptoContext，见 tests/test_bootstrap_native.py。
artifact = compile_stage1(refresh, 'refresh.s1', context=ctx,
                          profile=Profile(bottom_scale=2.**49),
                          bootstrap_profile=BootstrapProfile(slots=4))
```

- `BootstrapProfile` 只允许 `test-only-ternary`、`N=8/16`、满槽 `N/2`、`single` 嵌套单素数链和两分量 level 0 输入。只有全部直接用途都是 bootstrap 的未定层入参才默认从 level 0 开始；显式输入 level 或 scale 不会被重写。输入的理想槽模长上界必须不超过 `max_abs_input`（默认 1，可收紧）。不做运行时解密检查。
- 要求 `Δ ≤ q₀/256`、58 位 q₀、`|log₂ Δ − 49| ≤ 0.01`、各工作尾素数 `|log₂ q − 49| < 10⁻⁶`、`∏P` 大于每个完整 digit 的乘积；内部还要满足 `Profile` 的 `b_min` 和稳态漂移带。深度分别为 18、19。`1 ≤ target_level ≤ L − depth`，其中 L 是最高层。多出的层只做合法 `mod_drop`，返回真实重缩放后的 scale，不重置为 Δ。
- `python-core/stage1/_native_bootstrap.py` 在规划、Gate 1A 和转换时根据不可变配方重建同一个原生 FHE 子图，检查所有内部边。外图只临时保留带指纹的私有签名，转换时绑定升基密文和复数常量并内联。重线性化、旋转、共轭均走现有原生转换并生成同 keyset 的 `rns.evk_ref`。最终工件没有临时函数、`fhe.bootstrap` 或刷新专用调度。
- 对二进制浮点槽值及 scale，逆嵌入先合并实部、虚部的精确贡献，再以有向余弦区间确定一次最近偶数舍入；随后按 limb 主序、位逆序 NTT、u64 小端发布 `rns.pt_ref` 和 `pt/` 内容寻址文件。在线编码器不变。配方版本、实际浮点旋转因子、Taylor 系数与准入范围指纹进入 `recipes` 和缓存键。
- 刷新对理想参考值是恒等映射，但 HE 误差没有证书，不能按 fresh `E_init` 重新开始。Gate 1A 保留参考区间、传播无界误差，`numerical_status` 和 `conditional_status` 都为 `Unknown`。Stage 2 也不能通过 provider 审批提升该结论。

固定 `tests/test_bootstrap_native.py` 的种子与输入，CPU HVM1 输出在客户端解密后的最大复数绝对误差如下；这些数值是样本而非上界。两次刷新及中间的四次方在一次调用内完成，客户端只在返回后检查各个结果。

| N（密钥种子） | 刷新至 2 | 四次方至 0 | 再刷新至 1 |
| --- | ---: | ---: | ---: |
| 8（13） | `5.94e-7` | `3.25e-7` | `3.25e-7` |
| 16（37） | `1.18e-6` | `6.04e-7` | — |

## 复现与后续 Benchmark

```sh
uv run --locked --with pytest python -m pytest -q tests/test_bootstrap_oracle.py
HEFRA_TEST_NATIVE=1 uv run --locked --with pytest python -m pytest -q -rs \
    tests/test_bootstrap_contract.py tests/test_bootstrap_native.py tests/test_mod_raise.py
```

离线 CUDA 需要 nvcc，默认 SM80；用支持 Volta 的工具链可设置 `HEFRA_CUDA_ARCH=70`。真机执行还要设置 `HEFRA_TEST_CUDA_STAGE2=1` 和 `HEFRA_RUNTIME_LIB` 指向独立 CUDA Runtime。没有匹配的 SM 或足够的 GPU 时会跳过，不算通过。

### 完整刷新的独立 GPU 验收包

```sh
# 编译机：依次运行独立 Oracle、.s1 重载解释、CPU HVM1 和 CUDA AOT。
uv run --locked --with pytest python tests/test_bootstrap_native.py --export /tmp/boot70 --target-sm 70 --ranks 1 2 3
uv run --locked --with pytest python tests/test_bootstrap_native.py --export /tmp/boot80 --target-sm 80 --ranks 1 2 3 4 8
# 部署机：仅复制对应可信包，先用 CUDA_VISIBLE_DEVICES 限定获准设备。
python3 -IS /tmp/boot70/test_m2_multigpu_golden.py --verify-exported /tmp/boot70 \
    --runtime-lib "$HEFRA_RUNTIME_LIB" --repeat 3 --report-json boot70-results.json
```

每个 N 各编译一次 `.s1`，所有拓扑使用相同输入、完整 EVK 和 CPU/Oracle 密文结果；包内不包含私钥、解密器或编译器。`188Server` 用完整 UUID 限定物理卡 1、2、3。两种环度 ×（单卡 + 2/3 卡各 P2P、host-staged）共 10 例，预热一次、稳态三次，**40 次调用的全部输出逐余数一致**，关闭后无残留分配。SM80 同样覆盖 4/8 卡，共 18 例通过离线编译和原生 `hefra_bundle_verify`，未计为真机结果。这些小环夹具用来验证正确性，不是性能基线。

### 工作基提升的独立 GPU 验收包

```sh
# 编译机：使用支持目标 SM 的 nvcc，必要时显式指定 HEFRA_NVCC / HEFRA_PTXAS。
uv run --locked --with pytest python tests/test_mod_raise.py --export /tmp/lift70 --target-sm 70 --ranks 1 2 3
uv run --locked --with pytest python tests/test_mod_raise.py --export /tmp/lift80 --target-sm 80 --ranks 1 2 3 4 8
# 部署机：仅复制对应可信包，使用独立 CUDA Runtime。先用 CUDA_VISIBLE_DEVICES 限定获准的设备。
python3 -IS /tmp/lift70/test_m2_multigpu_golden.py --verify-exported /tmp/lift70 \
    --runtime-lib "$HEFRA_RUNTIME_LIB" --repeat 3 --report-json result.json
```

导出包用 `N=8`，u64 为 1→4 个工作素数，u32 为 3→7 个。输入包含居中边界及跨 limb 的 CRT 值；8 卡配置还覆盖没有输出行的 rank。每例预热 1 次、稳态 3 次，全部调用均比对 CPU HVM1 和大整数 Oracle，并检查通信类型和关闭后的资源释放。`188Server` 以 UUID 限定物理卡 1、2、3，10/10 例、40 次调用逐位一致。`A800_XN`（Slurm 作业 `6902298`）18/18 例、72 次调用逐位一致。合计 112 次调用，所有用例关闭后 `live_allocations=0`。这里的测试只覆盖升基，不能据此推断完整 Boot 的延迟或精度。

### 后续 Benchmark

B4.4 通过后再新增独立 `benchmarks/ckks_bootstrap/`，避免把 Oracle 或 B3 驱动开销当成推理性能。固定参数目录、输入分布、槽数和刷新后可用层数；先验证输入与输出、连续刷新和后续乘法，再分别报告单次刷新延迟、每秒有效槽数、误差、峰值显存、EVK 体积与跨卡流量。构建、密钥生成、编译、参数准备及客户端解密不计入刷新延迟，另报端到端时间。之后再评测替换 B3 段边界的完整 ResNet-20。
