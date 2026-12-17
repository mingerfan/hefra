# B4：非交互式 CKKS Bootstrapping

`fhe.bootstrap` 已可在 Stage 1 展开为普通 RNS SSA。Stage 2 只处理通用原语，沿用现有 CPU/CUDA 核、分片、调度和 HVM1；不新增方言、Boot 专用运行时指令或黑盒。**N=8、16、1024、4096 的全槽复数刷新已通过 CPU 和 1/2/3 卡 V100 的 HVM1 真机验收。** 默认不启用实验配方。Gate 1A 仍然拒绝未展开的 `fhe.bootstrap`，不能将升基当作刷新，也不能把 B3 的解密重加密带入模型。

| 阶段 | 验收边界 |
| --- | --- |
| B4.1 工作基提升 | `rns.mod_raise` 已接入。CPU HVM1 对拍 u32/u64 各 1、2、3 个底层素数；V100 1/2/3 卡和 A800 1/2/3/4/8 卡真机逐余数通过，多卡覆盖 P2P 和 host-staged。 |
| B4.2 数学参考 | `tests/oracle/bootstrap.py` 独立于编译器。带噪声的 N=8、16 两分量密文，全槽复数输入，`0 → 2 → 平方 → 1 → 平方 → 0 → 再刷新 → 2`。仅实验参数，不能用于部署。 |
| B4.3 Stage 1 | N=8、16 全槽复数刷新后继续四次方；N=8 再刷新至 level 1。重载 `.s1` 后与独立参考逐余数、逐 scale bit 一致，两组 CPU `.hefra` 的全部输出也逐余数一致。结论为 `Unknown`。 |
| B4.4 端到端 | `dense` 保留小环基线；`radix2` 扩到 N=1024/4096。每张图由同一 `.s1` 产出 CPU、单卡和多卡 `.hefra`。V100 真机，SM80 仅离线验包，详见下文。 |
| B4.5 实用环度实验 | [独立 Benchmark](../../../benchmarks/ckks_bootstrap/README.md)：N=65536 满槽复数、25 层、保留两层。CPU 连续刷新和 V100 单卡一次刷新通过；首次最大误差 `2.315e-3`，并非公开配方。 |
| [B4.6.0 策略与联合规划](B4.6.0-strategy.md) | 显式选择有序原生 Pass 候选；自动或固定目标层，预检完整应用图，冻结并核对实际 SSA。L2 共享旋转链和 N=1024 连续刷新在 V100、A800 上与 CPU 逐余数一致。仍为 `Unknown`。 |
| [B4.6.1 固定 KeySwitch 规划](B4.6.1-keyswitch.md) | 按真实 SSA 冻结需求、方案和调用点，原生下降与独立 Gate 1B 重放。V100 1/2 卡、A800 1/2/8 卡共 16 个配置，64 次调用与 CPU 逐余数一致。未改变密钥布局、P 或 Runtime。 |
| [B4.6.2 紧凑源与多方案](B4.6.2-keyswitch.md) | 六个 L2 策略，[160 个真机配置](../../../benchmarks/ckks_bootstrap/ks-results.md)。固定 compact 不改变密文；实用大环完整刷新主要节省文件而非稳态执行时间。 |
| [B4.6.3 跨密钥切换与 SSE](B4.6.3-sse.md) | 受检 Q2/P2 切入、联合升基、顶层固定方案切回。H32 在无回绕前提下进位不超过 16。N=65536 验收升基原语；N=8/1024 验收连续刷新，非安全认证。 |
| [B4.6.4 S2C-first](B4.6.4-s2c-first.md) | 原生 N=65536 Q34/P9，32768 满槽复数 `Q6 → Q2 → Q34 → Q30 → Q14`。K17/R512 样本最大误差 `8.02e-6`，两宽单卡和 u32 双卡 V100、A800 与 CPU 逐余数一致，仍为 `Unknown`。 |
| [B4.6.5 单实支](B4.6.5-real.md) | 仅显式 `real_projection=True` 计算 `Re(x)`。Q43/P11、P12 从 `Q6@2^40` 刷新至 `Q24@2^40`，默认 K17/D30，K12/D22 只作尾部对照。CPU 另验证一次调用内两次刷新。仍为 `Unknown`。 |

**同步 main 后**：[1R 基线](../../../benchmarks/ckks_bootstrap/baseline.md) 已按 `abc33bc` 的投影、驻留、分片归约、Profiler 与全宽 u32 重新验收。下文和 B4.6.1 的计时是同步前记录。[B4.6.2 实现契约](B4.6.2-keyswitch.md) 区分固定 EVK 无损缩小、改变 P/digit 重新生成、原生策略试规划和 Stage 2 实际加载。[原计划与后续 SSE、实用配方路线](B4.6.2-plan.md) 保留为决策背景。

## B4.1：`rns.mod_raise`

输入输出都是同一上下文的系数域 `!rns.poly`，无属性。ODS 校验输入有序基为输出基的严格前缀；Stage 1 序列化和重载时还要匹配 `basis_at_level[0]` 与 `basis_at_level[-1]`。对每个系数，用全部底层余数确定模 `D = ∏ B₀` 的唯一代表元 `-D/2 < u < D/2`，再输出各 `u mod q`。各素数均为奇数，无舍入平局。旧 limb 必须原样保留。

对密文的两个分量分别执行 `INTT → mod_raise → NTT`，不改 scale。`mod_up` 只取指定 KeySwitch digit，输出 `B ‖ P`；两者共用 Garner 居中投影计算，但不能互换逻辑算子或分片规则。多卡提升按原始顺序把底层各行送到有输出的 rank；所有 rank 都有输出时广播，否则只做必要的本地拷贝和定向传输。各目标 rank 由完整底层基计算自己的工作素数，不能对局部 CRT 的有符号结果求和。

## B4.2：为什么还需要 EvalMod

设输入 scale 为 Δ，底层为单素数 q₀，未回绕的含噪相位为 m。分量提升后的整数相位为 `f = m + q₀ I`，其中 I 通常非零。`tests/test_bootstrap_oracle.py` 在客户端检查两半系数都存在非零进位。评估端不接收私钥，不计算 I，不解码。

- `S = N/2`，`E[i,j] = exp(πi · (5^i j mod 2N)/N)`。在 pow5 槽序下 `X^S = i`，因此 `E*/S` 恢复两半实系数构成的复向量。用对角线、旋转、共轭加法分别取实部和虚部，合并常数使两个通道输入都是 `x = 2π f_j / (q₀ 2^r)`。
- 对任意三元密钥，居中分量给出 `|f_j/q₀| ≤ (N+1)/2`。取 `r = ceil(log₂(2π(N+1)))`，使 `|x| ≤ 1/2`。用 10 次 Taylor 多项式按 Horner 顺序求 `exp(ix)`，再平方 r 次。减去共轭即近似 `2i sin(2π m_j/q₀)`，消去整数周期。所有密文乘法均重线性化并重缩放。
- 两通道分别乘 `E · q₀/(4πi Δ)` 和其 i 倍后相加。正弦只在零附近近似线性，原有误差并不会被消除。稠密配方单次深度为 `2 + 10 + r`。小环测试用约 58 位 q₀、49 位工作素数和两个 59 位辅助素数，Δ 初值为 `2^49`，逐槽复数绝对误差阈值为 `1e-5`。这不是误差证书或 128 位安全参数。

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

- `BootstrapProfile` 只允许 `test-only-ternary`、满槽 `N/2`、`single` 嵌套单素数链和两分量 level 0 输入。默认 `transform='dense'` 只支持 `N=8/16`。只有全部直接用途都是 bootstrap 的未定层入参才默认从 level 0 开始；显式输入 level 或 scale 不会被重写。输入的理想槽模长上界必须不超过 `max_abs_input`（默认 1，可收紧）。不做运行时解密检查。
- 稠密配方要求 `Δ ≤ q₀/256`、58 位 q₀、`|log₂ Δ − 49| ≤ 0.01`、各工作尾素数 `|log₂ q − 49| < 10⁻⁶`、`∏P` 大于每个完整 digit 的乘积；内部还要满足 `Profile` 的 `b_min` 和稳态漂移带。深度分别为 18、19。`1 ≤ target_level ≤ L − depth`，其中 L 是最高层。多出的层只做合法 `mod_drop`，返回真实重缩放后的 scale，不重置为 Δ。
- `python-core/stage1/_native_bootstrap.py` 在规划、Gate 1A 和转换时根据不可变配方重建同一个原生 FHE 子图，检查所有内部边。外图只临时保留带指纹的私有签名，转换时绑定升基密文和复数常量并内联。重线性化、旋转、共轭均走现有原生转换并生成同 keyset 的 `rns.evk_ref`。最终工件没有临时函数、`fhe.bootstrap` 或刷新专用调度。
- 对二进制浮点槽值及 scale，逆嵌入先合并实部、虚部的精确贡献，再以有向余弦区间确定一次最近偶数舍入；随后按 limb 主序、位逆序 NTT、u64 小端发布 `rns.pt_ref` 和 `pt/` 内容寻址文件。在线编码器不变。配方版本、实际浮点旋转因子、Taylor 系数与准入范围指纹进入 `recipes` 和缓存键。
- 刷新对理想参考值是恒等映射，但 HE 误差没有证书，不能按 fresh `E_init` 重新开始。Gate 1A 保留参考区间、传播无界误差，`numerical_status` 和 `conditional_status` 都为 `Unknown`。Stage 2 也不能通过 provider 审批提升该结论。

固定 `tests/test_bootstrap_native.py` 的种子与输入，CPU HVM1 输出在客户端解密后的最大复数绝对误差如下；这些数值是样本而非上界。两次刷新及中间的四次方在一次调用内完成，客户端只在返回后检查各个结果。

| N（密钥种子） | 刷新至 2 | 四次方至 0 | 再刷新至 1 |
| --- | ---: | ---: | ---: |
| 8（13） | `5.94e-7` | `3.25e-7` | `3.25e-7` |
| 16（37） | `1.18e-6` | `6.04e-7` | — |

## B4.4：满槽 radix-2 刷新

```python
# ctx 采用 tests/test_bootstrap_fft.py::_catalog 所示 Q、P 和分组，
# 经 tests/test_bootstrap_native.py::_context 转成 Stage 1 CryptoContext。
@fhe_func(logN=ctx.N.bit_length()-1, input_bounds={'x': 1.})
def graph(x: fhe.Ciphertext):
    y = fhe.bootstrap(x, target_level=2)
    w = y**4
    return y, w, fhe.bootstrap(w, target_level=1)

artifact = compile_stage1(graph, 'fft.s1', context=ctx,
                          profile=Profile(bottom_scale=2.**51, drift_band=8.1),
                          bootstrap_profile=BootstrapProfile(slots=ctx.N//2, transform='radix2'))
```

`hefra.bootstrap@1:radix2_taylor` 仅开放 N=8、16、1024、4096。它与原配方分别绑定指纹，不会放开原有稠密配方的准入。密钥、输入 level、槽域、头部余量、P 与数值状态的约束不变。

- 对长度 `2h` 的 pow5 子变换，前后两半的根相差一个负号，平方后对应长度 h 的子变换。正向把 `(a,b)` 合成 `(a + w b, a − w b)`；逆向拆出 `(u + v, conj(w)·(u − v))`，归一化另计。每层仅需 `0, +h, −h` 对角线，最外层的两个非零步长合并。各对角项先累加再统一 rescale。逆变换最后一层分出实、虚两通道；由于逐点 EvalMod 与位逆序可交换，正向第一层结束后即可相加，无需显式洗牌。
- 把 `Δ·2π/(2^r·2S·q₀)` 分摊到逆变换各层，除一个尾数外均为 2 的整数幂。首层用实际的明文乘法和 rescale 把 scale 提至 `2^59` 附近，末层同理回到 `2^51` 附近，不改写类型标签。每个内部 rescale 仍验证漂移带；示例显式把全图 `drift_band` 放宽到 8.1 位，默认 2 位会拒编。`q₀` 为 60 位，`|log₂ Δ − 51| ≤ 0.01`；从底向上，保留工作层与刷新段尾素数的 log₂ 分别距 51 和 59 小于 `10⁻⁶`。深度 `D = 2 log₂ S + 10 + r`，要求 `1 ≤ target_level ≤ L − D`。测试保留两个工作层，每 6 个 Q 素数分一组，P 取 7 个约 59 位的独立素数。**完整 Q‖P 超出安全预算，禁止用于部署。**
- `python-core/stage1/_native_encoding.py` 与 Stage 2 实数 AOT 共享整数定点 FFT。只在舍入区间两端一致时接受系数，精度不足则加精，4096 位仍不确定就拒绝。第 0 和 N/2 个系数用实、虚部的精确二进制和处理半整数平局。这里认证的是**给定浮点常量的编码**，不是整个 CKKS 计算的误差。

N=8/16 用独立显式块矩阵 Oracle 对拍重载后的 RNS 和 CPU。N=1024/4096 不构造稠密 Oracle：以客户端种子 17、nonce 23 加密 `Random(41)` 产生的满槽复数（两分量分别均匀采样于 `[-0.5,0.5]`）。一次 HVM1 调用完成 `0 → Boot → 2 → 四次方 → 0 → Boot → 1`。第二次直接用四次方结果的真实 scale。返回后才解密，与输入及其四次方对比。下表为固定样本的最大复数槽绝对误差，非误差证书：

| N | 槽数 | r / D | 刷新至 2 | 四次方至 0 | 再刷新至 1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 512 | 13 / 41 | `3.75e-8` | `3.62e-8` | `4.08e-8` |
| 4096 | 2048 | 15 / 47 | `1.44e-6` | `1.26e-6` | `1.67e-6` |

下表统计**一次刷新加四次方、返回两个密文**的图，非纯刷新计时。旋转密钥由稠密方案所需的 `S − 1` 减为 `2 log₂ S − 1`，另各需一把重线性化和共轭密钥。EVK 为完整 Q‖P 文件，PT 为 Stage 1 明文引用字节合计。

| N | 旋转密钥（稠密 → radix-2） | RNS Op | PT 数 / MiB | 全部 EVK 数 / MiB | 多卡集合通信组 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 511 → 17 | 3117 | 69 / 13.45 | 19 / 121.13 | 297 |
| 4096 | 2047 → 21 | 3639 | 81 / 70.75 | 23 / 737.44 | 333 |

本地两次导出该图时，N=1024/4096 的 Stage 1 编译和独立重载分别约为 1.4–1.8 s / 7.2–7.4 s，Stage 2 CPU 编译约为 15 s / 18 s。计时不含密钥生成和执行，未控制构建缓存，供估计复现实验成本。

## 复现与后续 Benchmark

```sh
uv run --locked --with pytest python -m pytest -q tests/test_bootstrap_oracle.py
HEFRA_TEST_NATIVE=1 uv run --locked --with pytest python -m pytest -q -rs \
    tests/test_bootstrap_contract.py tests/test_bootstrap_native.py tests/test_mod_raise.py tests/test_complex_encoding.py
HEFRA_TEST_NATIVE=1 HEFRA_TEST_BOOTSTRAP_LARGE=1 uv run --locked --with pytest python -m pytest -q -s \
    tests/test_bootstrap_fft.py
```

离线 CUDA 需要 nvcc，默认 SM80；用支持 Volta 的工具链可设置 `HEFRA_CUDA_ARCH=70`。真机执行还要设置 `HEFRA_TEST_CUDA_STAGE2=1` 和 `HEFRA_RUNTIME_LIB` 指向独立 CUDA Runtime。没有匹配的 SM 或足够的 GPU 时会跳过，不算通过。

### 小环完整刷新的独立 GPU 验收包

```sh
# 编译机：依次运行独立 Oracle、.s1 重载解释、CPU HVM1 和 CUDA AOT。
uv run --locked --with pytest python tests/test_bootstrap_native.py --export /tmp/boot70 --target-sm 70 --ranks 1 2 3
uv run --locked --with pytest python tests/test_bootstrap_native.py --export /tmp/boot80 --target-sm 80 --ranks 1 2 3 4 8
# 部署机：仅复制对应可信包，先用 CUDA_VISIBLE_DEVICES 限定获准设备。
python3 -IS /tmp/boot70/test_m2_multigpu_golden.py --verify-exported /tmp/boot70 \
    --runtime-lib "$HEFRA_RUNTIME_LIB" --repeat 3 --report-json boot70-results.json
```

每个 N 各编译一次 `.s1`，所有拓扑使用相同输入、完整 EVK 和 CPU/Oracle 密文结果；包内不包含私钥、解密器或编译器。`188Server` 用完整 UUID 限定物理卡 1、2、3。两种环度 ×（单卡 + 2/3 卡各 P2P、host-staged）共 10 例，预热一次、稳态三次，**40 次调用的全部输出逐余数一致**，关闭后无残留分配。SM80 同样覆盖 4/8 卡，共 18 例通过离线编译和原生 `hefra_bundle_verify`，未计为真机结果。这些小环夹具用来验证正确性，不是性能基线。

### 大环 GPU 验收包

```sh
# 以已解密校验过的 CPU 密文为逐余数金标，不发布私钥或明文输入。
uv run --locked --with pytest python tests/test_bootstrap_native.py --export /tmp/fft70 \
    --target-sm 70 --ranks 1 2 3 --radix2 1024 4096
# 加 --twice 生成带第二次刷新和三个输出的图，另选空导出目录。
# SM80 离线矩阵使用 --target-sm 80 --ranks 1 2 3 4 8。
python3 -IS /tmp/fft70/test_m2_multigpu_golden.py --verify-exported /tmp/fft70 \
    --runtime-lib "$HEFRA_RUNTIME_LIB" --repeat 3 --report-json fft70-results.json
```

V100 物理卡 1/2/3（完整 UUID 限定）上，单次刷新加四次方、追加第二次刷新两组各 10 例，合计 **20/20 例、80 次调用的所有输出与 CPU 逐余数一致**。两组的输入和前两个输出也逐位相同。所有 Session 关闭后 `live_allocations` 和 `current_vram_bytes` 均为 0。SM80 将单次刷新图扩至 4/8 卡，18/18 例仅通过 AOT 和原生 `hefra_bundle_verify`，未在 A800 上执行。

下表为 V100 **单次刷新加四次方**夹具的 `steady_exec_ms` 中位数（预热 1 次、稳态 3 次，含上传和结果收集，不含末次结果下载）。它不是独立 Boot 性能基线。

| N | 单卡 | 双卡 P2P / host-staged | 三卡 P2P / host-staged |
| ---: | ---: | ---: | ---: |
| 1024 | 52.55 | 200.95 / 304.16 | 650.61 / 376.36 |
| 4096 | 204.58 | 582.93 / 727.14 | 1130.21 / 1098.65 |

该版多卡未加速。以 N=4096 为例，单卡与 2/3 卡 P2P 路径每次总 H2D 分别约为 808/1616/2425 MiB，额外卡间流量为 0/467/1331 MiB，合计预留显存约 948/1972/2913 MiB。当时多卡分片计算并未消除各卡重复装载参数；这些数字不适用于同步后的投影和驻留策略。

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

`benchmarks/ckks_bootstrap/` 已提供独立的 B4.5 大环基线及 B4.6.0 小环策略对照。后续在完整模数预算内研究局部 KeySwitch Scheme、跨 keyset 切换与 SSE，再评测替换 B3 段边界的完整 ResNet-20。构建、密钥生成、编译、参数准备、在线参数加载和客户端解密须分开报告。
