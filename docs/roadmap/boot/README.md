# B4：非交互式 CKKS Bootstrapping

目标是把 `fhe.bootstrap` 在 Stage 1 展开为普通 RNS SSA。Stage 2 只处理通用原语，沿用现有 CPU/CUDA 核、分片、调度和 HVM1；不新增方言、Boot 专用运行时指令或黑盒。**当前完整刷新只在独立整数 Oracle 中通过。** Gate 1A 仍然拒绝未展开的 `fhe.bootstrap`，不能将升基当作刷新，也不能把 B3 的解密重加密带入模型。

| 阶段 | 验收边界 |
| --- | --- |
| B4.1 工作基提升 | `rns.mod_raise` 已接入。CPU HVM1 对拍 u32/u64 各 1、2、3 个底层素数；V100 单卡及 2/3 卡 P2P、host-staged 逐余数通过。SM80 还覆盖 4/8 卡离线编译及原生验包。 |
| B4.2 数学参考 | `tests/oracle/bootstrap.py` 独立于编译器。带噪声的 N=8、16 两分量密文，全槽复数输入，`0 → 2 → 平方 → 1 → 平方 → 0 → 再刷新 → 2`。仅实验参数，不能用于部署。 |
| B4.3 Stage 1（待做） | 实现受检的内置分解；绑定输入 level、scale、keyset、参数目录和目标层，生成复数 PT 与 EVK 引用，记录配方版本到缓存键。重载 `.s1` 后逐余数、逐 scale bit 与独立参考比较。没有数值证明时结论为 `Unknown`。 |
| B4.4 端到端（待做） | 同一 `.s1` 产出 CPU、单卡和多卡 `.hefra`；服务端只有密文、公共参数和 EVK。在实际设备逐余数对拍，覆盖 P2P/host-staged。 |
| B4.5 实用参数与 Benchmark（待做） | 分解大尺寸线性变换，优化 EvalMod 深度，在完整 Q、P 和后续推理预算下审核安全性、输入域与重复刷新误差。 |

## B4.1：`rns.mod_raise`

输入输出都是同一上下文的系数域 `!rns.poly`，无属性。ODS 校验输入有序基为输出基的严格前缀；Stage 1 序列化和重载时还要匹配 `basis_at_level[0]` 与 `basis_at_level[-1]`。对每个系数，用全部底层余数确定模 `D = ∏ B₀` 的唯一代表元 `-D/2 < u < D/2`，再输出各 `u mod q`。各素数均为奇数，无舍入平局。旧 limb 必须原样保留。

对密文的两个分量分别执行 `INTT → mod_raise → NTT`，不改 scale。`mod_up` 只取指定 KeySwitch digit，输出 `B ‖ P`；两者共用 Garner 居中投影计算，但不能互换逻辑算子或分片规则。多卡提升按原始顺序广播底层各行，各目标 rank 由完整底层基计算自己的工作素数；不能对局部 CRT 的有符号结果求和。

## B4.2：为什么还需要 EvalMod

设输入 scale 为 Δ，底层为单素数 q₀，未回绕的含噪相位为 m。分量提升后的整数相位为 `f = m + q₀ I`，其中 I 通常非零。`tests/test_bootstrap_oracle.py` 在客户端检查两半系数都存在非零进位。评估端不接收私钥，不计算 I，不解码。

- `S = N/2`，`E[i,j] = exp(πi · (5^i j mod 2N)/N)`。在 pow5 槽序下 `X^S = i`，因此 `E*/S` 恢复两半实系数构成的复向量。用对角线、旋转、共轭加法分别取实部和虚部，合并常数使两个通道输入都是 `x = 2π f_j / (q₀ 2^r)`。
- 对任意三元密钥，居中分量给出 `|f_j/q₀| ≤ (N+1)/2`。取 `r = ceil(log₂(2π(N+1)))`，使 `|x| ≤ 1/2`。用 10 次 Taylor 多项式按 Horner 顺序求 `exp(ix)`，再平方 r 次。减去共轭即近似 `2i sin(2π m_j/q₀)`，消去整数周期。所有密文乘法均重线性化并重缩放。
- 两通道分别乘 `E · q₀/(4πi Δ)` 和其 i 倍后相加。正弦只在零附近近似线性，原有误差并不会被消除。单次深度为 `2 + 10 + r`。测试用约 58 位 q₀、49 位工作素数和两个 59 位辅助素数，Δ 初值为 `2^49`，逐槽复数绝对误差阈值为 `1e-5`。这不是误差证书或 128 位安全参数。

## 复现与后续 Benchmark

```sh
uv run --locked --with pytest python -m pytest -q tests/test_bootstrap_oracle.py
HEFRA_TEST_NATIVE=1 uv run --locked --with pytest python -m pytest -q -rs tests/test_mod_raise.py
```

离线 CUDA 需要 nvcc，默认 SM80；用支持 Volta 的工具链可设置 `HEFRA_CUDA_ARCH=70`。真机执行还要设置 `HEFRA_TEST_CUDA_STAGE2=1` 和 `HEFRA_RUNTIME_LIB` 指向独立 CUDA Runtime。没有匹配的 SM 或足够的 GPU 时会跳过，不算通过。

### 独立 GPU 验收包

```sh
# 编译机：使用支持目标 SM 的 nvcc，必要时显式指定 HEFRA_NVCC / HEFRA_PTXAS。
uv run --locked --with pytest python tests/test_mod_raise.py --export /tmp/lift70 --target-sm 70 --ranks 1 2 3
uv run --locked --with pytest python tests/test_mod_raise.py --export /tmp/lift80 --target-sm 80 --ranks 1 2 3 4 8
# 部署机：仅复制对应可信包，使用独立 CUDA Runtime。先用 CUDA_VISIBLE_DEVICES 限定获准的设备。
python3 -IS /tmp/lift70/test_m2_multigpu_golden.py --verify-exported /tmp/lift70 \
    --runtime-lib "$HEFRA_RUNTIME_LIB" --repeat 3 --report-json result.json
```

导出包用 `N=8`，u64 为 1→4 个工作素数，u32 为 3→7 个。输入包含居中边界及跨 limb 的 CRT 值；8 卡配置还覆盖没有输出行的 rank。每例预热 1 次、稳态 3 次，全部调用均比对 CPU HVM1 和大整数 Oracle，并检查通信类型和关闭后的资源释放。`188Server` 以 UUID 限定物理卡 1、2、3，10/10 例、40 次调用逐位一致。这里的测试只覆盖升基，不能据此推断完整 Boot 的延迟或精度。

### 后续 Benchmark

B4.4 通过后再新增独立 `benchmarks/ckks_bootstrap/`，避免把 Oracle 或 B3 驱动开销当成推理性能。固定参数目录、输入分布、槽数和刷新后可用层数；先验证输入与输出、连续刷新和后续乘法，再分别报告单次刷新延迟、每秒有效槽数、误差、峰值显存、EVK 体积与跨卡流量。构建、密钥生成、编译、参数准备及客户端解密不计入刷新延迟，另报端到端时间。之后再评测替换 B3 段边界的完整 ResNet-20。
