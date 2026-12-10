# `arranger` 对接 `hefra` 前端：最新对接清单、能力缺失评估与优化路线图

> **更新日期**：2026-12-10
> **基线依据**：
> - `Poseidon` 分支 `lhy-agent-dsl`：已完成 `R27a`（BERT-base 单层组合在线 `9.894 s / 31 Boot`）与 `R28a`（`R28A_MAC_PASS`，已将 `pt_agent` 统一更名为 `arranger`，29 组回归 144/144 + 桥接库 7/7 通过）。
> - 上游 `hefra`：`https://github.com/mingerfan/hefra`（`main` 提交 `33ee07e` 及 `boot` 分支）。
> - 独立并行对接仓库：[`/Users/lhohy/Projects/hefra-arranger-bridge`](file:///Users/lhohy/Projects/hefra-arranger-bridge)（已完成 Tier 0 与 Tier 1 真实 `hefra` Stage 1 + Stage 2 CPU ELF 真密文验证，已起草 `P1B` 单卡 A800 CUDA 方案）。

---

## 1. 全栈架构定位与对接边界

```mermaid
flowchart LR
    A["明文模型<br/>PyTorch / ONNX / HF"] --> B["arranger<br/>摄入 / 校准 / 近似拟合 / 布局与刷新规划"]
    B -->|"HefraBackend (已实现)<br/>导出 @fhe_func .py + weights/*.f64 + layout_manifest.json"| C["hefra 前端<br/>hefra.dsl.native"]
    C --> D["hefra Stage 1 (公共 IR1)<br/>fhe Dialect -> ScalePlanner -> rns Dialect (.mlirbc)"]
    D --> E["分支 A: GPU / CPU<br/>flow -> stream -> hal -> HVM1 (.hefra)"]
    D --> F["分支 B: FPGA / ASIC<br/>IR2 下降 -> 指令规划"]
    B -.->|"伴随输出"| G["客户端打包/解包契约<br/>layout_manifest.json"]
```

- **角色划分**：`arranger` 负责团队架构图中的 **DSL 生成**，把明文模型与校准样本转化为经过紧凑布局、多项式拟合与深度压缩的槽位级 CKKS 计算图，输出独立可执行的 `@fhe_func` Python 文件（调用 `hefra.dsl.native` 的 `fhe.*` 原语）；`hefra` 负责 **IR1 下降**（`fhe` → `ScalePlanner` → `rns`）及后续 GPU/CPU 或 FPGA/ASIC 后端编译执行。
- **对接层选择（槽位原语层 `Backend`）**：`hefra.dsl.native` 是槽位级 CKKS DSL，只操作 `Ciphertext`、`Plaintext` 与一维 `tensor<Sxf64>`；`arranger` 积累的核心算法资产（`MuxLayout` 卷积、BSGS 线性、`MultiTokenLayout` 偏斜融合注意力、`multi_feature` 全环线性/归一化、高阶 Chebyshev/Remez/复合 Minimax/Newton 拟合）均位于 `lower.py` 与 `kernels/`，通过统一后端接口 `backends/base.py` 发出 10 类基础槽位原语。在该层接入 `HefraBackend`（与 `hefra/benchmarks/_native_dsl_engine.py` 同构），可无损保留 `arranger` 全部后端无关算法资产。

---

## 2. 接口、算子与机制不对齐清单（8 项，含实测新发现）

| 编号 | 维度 | `arranger` 现状 | `hefra` 现状（`main` `33ee07e` / `boot`） | 当前状态与处理方式 |
| --- | --- | --- | --- | --- |
| **G1** | **DSL 抽象层级** | 张量级 `.ptdsl`（`pack`, `conv2d`, `linear`, `matmul`, `softmax`, `layernorm`, `rmsnorm`, `avgpool`, `maxpool`, `act`, `refresh`） | 槽位级 Python DSL（`python-core/dsl/native.py`：`fhe.add/sub/neg/mul/square/add_plain/sub_plain/mul_plain/rotate/conjugate/relin/rescale_next/mod_drop/reinterpret_scale/bootstrap/const_raw/encode/poly_eval/nonlinear/region/custom_call`） | **已打通**：`arranger` 完成张量到槽位展开，经 `HefraBackend` 导出独立 `.py`；左明文减法 `sub(pt, ct)` 显式映射为 `fhe.add_plain(fhe.neg(ct), pt)`，旋转步长转为 `[-S/2, S/2)` 有符号步长 |
| **G2** | **多密文输出与签名限制** | 支持多密文输入与多密文输出（BERT-base `Linear768`/`Res+LN2` 为 6 输出，Qwen2-0.5B 为 2–4 输出） | Stage 1 支持多端口；Stage 2 `python-core/stage2/_native_vm.py` L69 强制**单输出解包**（`result, = ...`），L106 要求输入字节长度一致，L111 限制总参数/寄存器 `<= 64` | **已绕过（待上游放开）**：`exporter.py` 实现 `single_output_split=True` 反向死代码切片，按输出拆分为独立单输出 `@fhe_func`（已在 Tier 1 CPU 3/3 跑通）；长远需 `hefra` 原生支持多密文返回 |
| **G3** | **非线性算子与 `poly_eval` 域语义** | 支持 `relu/gelu/silu/exp/inv/rsqrt/square`，含 Chebyshev、Remez、复合 Minimax、Newton 迭代与仿射融合 | `stage1/nonlinear.py` L29 仅放行 `hefra.relu@1`/`silu@1`/`gelu@1`（默认 2 阶配方）；`exp`/`inv_sqrt` 未放行；`_native_plan.py` L207 `fhe.poly_eval` 不执行 `domain -> [-1, 1]` 仿射映射 | **已打通**：绕开 `fhe.nonlinear`，由 `arranger` 显式发射仿射缩放 + 基础算子，完整保留高阶 Remez/Chebyshev 拟合精度（Tier 1 实测 `resnet_stage1_128bit` 误差 `7.66e-9`） |
| **G4** | **Bootstrapping 缺失** | 原生 GPU Boot 规划（ALAP / `stage-cut+prune` / `xavg_sens` / `boot_range_cap`），支撑 ResNet-20（25 Boot）、BERT-base（31 Boot）、Qwen2-0.5B（37 Boot） | `main` 分支 `_native_plan.py` L410 保留 `fhe.bootstrap` 但 C++ Gate 1A 拒绝；`boot` 分支仅为 `N=1024, test-only-ternary` 原型且落后 `main` 34 提交 | **未打通（高影响阻塞）**：`HefraBackend` 默认对 `boot` fail-closed；当前仅可运行 0-Boot 定深模块，深度整网链需等上游合入大环 GPU Boot |
| **G5** | **Scale / Level 与安全策略** | 旧 Poseidon 路径用 `poseidon_gpu_scale.py`（`s2c_v4` / `q50p25` 不对称素数链，正式安全准入 `NOT_MET`） | `stage1/_native_data.py` 支持 `single`（45-bit 尾降）与 `dual`（双 27-bit 尾降），强制校验 **`128-bit-ternary`**（`N=16384: 438b`, `N=32768: 881b`, `N=65536: 1770b`），由 `ScalePlanner` 自动管层与 rescale | **已切换**：`hefra` 路线停用 `poseidon_gpu_scale.py`，改由 `hefra` Stage 1 `ScalePlanner` 接管，并在 `N=16384/32768` 已实测通过正式 **`128-bit-ternary`**；延迟 `relin`（3 分量）可在 `hefra` 显式用 `fhe.mul` + `fhe.relin` 实现 |
| **G6** | **明文常量存储与跨层模板复用** | `template_reuse.py` 实现同构跨层零重编换权重（2–4× 提速）；`plan.py` 支持周期/重复常量压缩 | `fhe.const_raw` 要求完整一维 `<f8` 向量，并在 IR 与 `stage1_key` 缓存键中绑定权重摘要（`stage1/native.py` L160/L176） | **部分解决**：已按内容去重外置为 `weights/*.f64` 避免脚本膨胀；跨层零重编需上游把 `stage1_key` 与权重挂载解耦 |
| **G7** | **HVM1 容量上限与客户端布局契约** | 大块算子（如 `FFN1024` 单片 `>12,800` op）超出 VM 限制；客户端依赖 `interface.json` 打包/解包 | `vm.cpp` 硬上限：**64 寄存器 / 64 import / 8,192 指令 / 65,536 fuel**；`dsl/native.py` L219 禁止 `layout` 键进入逻辑参数 | **部分解决**：已随包输出独立 `layout_manifest.json` 并在导出期执行 HVM1 3 项静态检查（`single_output`, `args<=64`, `ops<=8192`）；全尺寸 BERT-base L0 `Linear768`（1,633 op）与 `Res+LN2`（102 op）均已过检，但超大块仍需上游扩容或宿主分段 |
| **G8** | **实测新发现：CPU 全零同层常量冲突 & CentOS 7 工具链兼容** | 对称多项式（如 Chebyshev ReLU）会产出约 `1e-16` 的奇次系数；A800 集群 `dzeshell` 为 CentOS 7.6（`glibc 2.17`）+ CUDA 12.3 | `stage2/_native_params.py` L165 在 CUDA 端通过 `_merge_plain=True` 放行不同 scale 的同零编码明文，**CPU 端因 `_merge_plain=False` 抛出 `conflicting parameter mount descriptors`**；`runtime/src/c_api.cpp` 使用 `memfd_create` / `F_ADD_SEALS` 宏 | **已绕过（已归档反馈）**：CPU 端可用 `--encode-route raw` 绕过（后续在 `arranger` 导出前剪除极小零系数）；CentOS 7 与 CUDA 12.3 通过仓库外 `glibc217_compat.h` 与 GCC 12.3 `nvcc` 包装器零改源码解决 |

---

## 3. 对接后的能力保留、优化复用与缺失项

### 3.1 完整保留且直接可用的能力（后端无关）

1. **明文模型自动密态化前端**：PyTorch / ONNX / HF 自动构图、BN 折叠、算子融合。
2. **数据驱动校准与高精度多项式拟合**：单遍快速校准（R25a/b，3× 提速）、留出集范围统计、Chebyshev / Remez / 复合 Minimax / Newton 拟合与窄区间范围控制。
3. **高密打包与代数 kernel 优化（R15–R27a 核心收益）**：`MuxLayout` 卷积、步长因子分解、循环卷积、BSGS 线性、`MultiTokenLayout` 偏斜融合注意力、`multi_feature` 特征优先布局（使全尺寸 BERT-base `Linear768` 仅需 22 个旋转键、`Res+LN2` 仅需 7 个旋转键）、偶次 ReLU BSGS、深度最优并行方差 `Var(r)=E[r^2]-E[r]^2`（直接减少 `hefra` RNS limb 数）、头融合 Softmax、NAF/Hybrid 旋转键分解（减少 `hefra` `evk_count`）。
4. **增量代价搜索框架**：R25a/R25b 增量计价引擎（3–9× 提速）与搜索逻辑，只需回填 `hefra` 算子耗时与 `CryptoContext` 深度模型即可继续工作。
5. **在 `hefra` 上反而更容易落地的新能力**：
   - **正式 `128-bit-ternary` 安全参数端到端验证**：Tier 1 已在 `N=16384` 与 `N=32768` 上实测通过原逐槽 CKKS 容差（`1e-5 + 1e-4|ref|`），补齐了 Poseidon 路线 `NOT_MET` 的安全准入缺口。
   - **延迟 `fhe.relin`（3 分量密文累加）**：`hefra` 原生拆分 `fhe.mul` 与 `fhe.relin`，可绕开 Hecate 3 分量编译器 `SIGABRT` 的限制。

### 3.2 对接后当前的缺失项与受限能力

| 缺失项 | 影响等级 | 根因定位 | 当前绕过方式 | 根本解决路径 |
| --- | --- | --- | --- | --- |
| **1. 含 Boot 的深层整网执行**（ResNet-20 整网、BERT-base `CoreAttn` / 12 层串联、Qwen2-0.5B） | **高** | `hefra` `main` 尚无大环 GPU `fhe.bootstrap`（G4） | 仅运行 0-Boot 单段/子块 | 等 `hefra` 合入大环 GPU Boot 后，重接 `arranger` Boot 规划与峰控 |
| **2. 单函数多密文输出端到端执行** | **高** | Stage 2 HVM1 `_native_vm.py:69` 强制单输出（G2） | 导出期 `single_output_split=True` 拆分为多个单输出函数 | 短期由宿主编排器串联分片；长期需 `hefra` 放开多输出返回 |
| **3. 超大算子图单函数编译**（`>8,192` 指令或 `>65,536` fuel，如整片 `FFN1024`） | **高** | `vm.cpp` 硬上限（G7） | 拆分子块或缩小单分片通道宽度 | 需 `hefra` 扩容 HVM1 指令/fuel 上限 |
| **4. 同构跨层零重编模板复用**（Layer 0 → Layer 1..11，原 2–4× 提速） | **中** | `stage1_key` 绑定了 `raw_weights` 摘要（G6） | 每层独立走完整 Stage 1/2 编译 | 需 `hefra` 将结构编译键与 `ParamStore` 权重挂载解耦 |
| **5. Boot 敏感度与衰减联合规划**（`xavg_sens`、`boot_range_cap`、28-bit 稀疏编码守卫） | **中** | 依赖具体 Boot 噪声模型与 Hecate 28-bit 编码路径 | 0-Boot 场景无需启用 | 待 `hefra` GPU Boot 规范冻结后按其噪声模型重接 |
| **6. CPU 路径含极小零系数的 `auto` 编码** | **低** | `_native_params.py:165` CPU 端 `_merge_plain=False`（G8） | CPU 用 `--encode-route raw`；CUDA 原生支持 `auto` | 本侧导出前剪除 `~1e-16` 奇次零项，并建议上游统一 CPU/CUDA 判定 |
| **7. `hefra` 专属代价表与 GPU 实测基线** | **中（推进中）** | 尚未在 `hefra` A800 上采集算子耗时与显存（`P1B` 待跑） | 暂沿用深度与操作数代理 | 完成 `P1B` 单卡 A800 实测后回填 `arranger` 代价引擎 |

---

## 4. 向 `hefra` 团队提出的 5 项对齐需求

| 优先级 | 需求项 | 涉及 `hefra` 位置 | 验收标准 |
| --- | --- | --- | --- |
| **P0** | Stage 2 / HVM1 支持**多密文输出**并扩容 **8,192 指令 / 65,536 fuel** 上限 | `python-core/stage2/_native_vm.py` L69、C++ `vm.cpp` | 6 输出密文（如 `Linear768`）、`>15,000` 基础算子的图能编入单 `.hefra` 并正确执行 |
| **P0** | 将 `boot` 分支合入 `main` 单轨 MLIR 并补齐大环（`N=32768/65536`）GPU Bootstrapping | `FHEDialect.td`、`_native_plan.py` L410、C++ Gate 1A & GPU Runtime | 单 `@fhe_func` 内含 `fhe.bootstrap` 可通过 Gate 1A/1B 并在 A800 上完成真密文刷新 |
| **P1** | 支持 `fhe.const_raw` 权重槽位与 `stage1_key` 解耦（同构跨层零重编换权重） | `stage1/native.py` `stage1_key`、Stage 2 `ParamStore` | 结构相同、仅权重 `.f64` 变更的 Layer 0 → Layer 1 跳过 Stage 1/2 重编直接重绑定 |
| **P1** | 统一 CPU 与 CUDA 路径对同层全零编码明文的描述符去重策略 | `python-core/stage2/_native_params.py` L165 | 含两个不同 scale 零量化常量的图在 CPU `encode_route="auto"` 下与 CUDA 一致通过 |
| **P2** | `RecipeRegistry` 放开 `hefra.exp@1` / `hefra.inv_sqrt@1` 或为 `fhe.poly_eval` 增加仿射归一化开关 | `stage1/nonlinear.py` L29、`_native_plan.py` L207 | 允许前端直接传递高阶 Chebyshev/Remez 系数与原始 `[lo, hi]` 定义域 |

---

## 5. 双项目并行架构与 `HefraBackend` 映射规范

### 5.1 两仓库分工（同步推进，边界清晰）

```text
/Users/lhohy/Projects/
├── Poseidon/                            # 项目 A: arranger 核心前端与后端无关算法库（R28a 更名收口）
│   └── DSL/DSL_agent/scripts/arranger/  # PT-DSL、布局、kernel、多项式拟合、单遍校准、增量搜索（旧 Hecate 导出冻结）
├── hefra/                               # 上游 hefra 克隆（main 33ee07e，只读零改动）
└── hefra-arranger-bridge/               # 项目 B: hefra 对接层与 hefra 原生优化（独立测试与演化）
    ├── docs/P1B-hefra-a800-single-gpu-eval.md
    ├── src/hefra_arranger_bridge/
    │   ├── __init__.py                  # 惰性导入，Linux 编译执行端零依赖 Poseidon
    │   ├── backend.py                   # HefraBackend(arranger.backends.base.Backend)
    │   ├── exporter.py                  # 导出 @fhe_func .py + weights/*.f64 + layout_manifest.json + 单输出切片
    │   ├── sim_hefra.py                 # 纯 Python 语义校验器（Tier 0）
    │   └── runner.py                    # 真实 hefra Stage 1 / Stage 2 CPU ELF / CUDA A800 驱动（Tier 1 / 1B）
    ├── examples/                        # 已验证导出包（含 128-bit 原型及 P1B 真实全尺寸 BERT-base L0）
    ├── results/tier1_dzeshell_cpu/      # Tier 1 实测 JSON 证据
    └── tests/                           # Tier 0 回归（7/7 PASS）+ P1B 驱动单测
```

### 5.2 `HefraBackend` 原语映射表（已实现并经 Tier 0/1 验证）

| `arranger` 原语 | `hefra.dsl.native` 发射 | 关键语义细节 |
| --- | --- | --- |
| `input(i)` | `@fhe_func` 参数 `x{i}: Ciphertext` | `scheme="ckks", logN=int(math.log2(2*slots))` |
| `const(vec)` | `fhe.const_raw("k{id}", path=..., shape=(slots,), sha256=...)` | 小端 `<f8` 外置 `.f64`，按内容去重 |
| `add(ct, ct)` / `add(ct, pt)` | `fhe.add(a, b)` / `fhe.add_plain(a, k)` | `ct` 保持在左 |
| `sub(ct, ct)` / `sub(ct, pt)` | `fhe.sub(a, b)` / `fhe.sub_plain(a, k)` | 左明文 `sub(pt, ct)` 显式转为 `fhe.add_plain(fhe.neg(ct), pt)` |
| `neg(ct)` | `fhe.neg(a)` | 1:1 映射 |
| `mul_cc(a, b)` | `fhe.square(a)`（`a is b`）否则 `fhe.mul(a, b)` | 后续可扩展延迟 `fhe.relin` 模式 |
| `mul_cp(ct, pt)` | `fhe.mul_plain(ct, k)` | 后续可在导出前剪除绝对值小于安全界的数值零项 |
| `rot(ct, step)` | `fhe.rotate(ct, signed_step)` | `[0, slots)` 转为 `[-slots/2, slots/2)`，`0` 步省略 |
| `boot(ct)` | 默认 fail-closed 报错 | 待上游合入 `fhe.bootstrap` 后打开 `allow_bootstrap=True` |
| `output([v0, ...])` | `return v0` 或拆分为多个单输出函数 | `single_output_split=True` 按输出做反向死代码切片并登记到 `layout_manifest.json` |

---

## 6. 当前进度与实测结果（截至 2026-12-10）

### 6.1 已完成：Tier 0（Mac）与 Tier 1 真实 `hefra` CPU ELF（`dzeshell` / `gpu9`）

- **Tier 0（Mac 本地）**：[`tests/test_p1_*.py`](file:///Users/lhohy/Projects/hefra-arranger-bridge/tests) **7/7 通过**（`0.239 s`），相对 `MockBackend` 误差 `0.0`，相对 NumPy 误差 `<= 1.67e-16`，静态 AST 契约与上游 `hefra/python-core/dsl/native.py` 完全对齐。
- **`hefra` 远端构建**：在 `dzeshell` 独立目录 `$HOME/hefra-tier1/hefra` 完成 LLVM/MLIR 23.1.6 与 `hefra`（`HEFRA_PROFILE=aot-cuda`, `HEFRA_CUDA_ARCH=80`）离线构建，零改动上游源码。
- **Tier 1 真实 `hefra` Stage 1 + Stage 2 CPU ELF 实测**（原始 JSON 见 [`results/tier1_dzeshell_cpu/`](file:///Users/lhohy/Projects/hefra-arranger-bridge/results/tier1_dzeshell_cpu)，原逐槽容差 `1e-5 + 1e-4|ref|` **8/8 通过**）：

| 导出包 | `N` / `slots` | 安全配置 | 深度 / 路线 | 函数数 | `max_abs_err` | `max_imag` | `rel_l2_err` | 单函数 CPU 执行 | 原逐槽容差 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `resnet_stage1_demo` | 4096 / 2048 | `test-only-ternary` | 8 / `auto` | 1 | `8.59e-10` | `6.02e-10` | `6.28e-10` | `797.3 ms` | 1/1 通过 |
| `transformer_linear_split_demo` | 2048 / 1024 | `test-only-ternary` | 2 / `auto` | 3 | `3.65e-10–5.42e-10` | `3.84e-10–4.77e-10` | `6.73e-10–6.78e-10` | `406.8–430.3 ms` | 3/3 通过 |
| `transformer_linear_128bit_demo` | 16384 / 8192 | **`128-bit-ternary`** | 2 / `auto` | 3 | `3.97e-9–4.33e-9` | `3.57e-9–4.30e-9` | `2.64e-8–2.77e-8` | `2.42–2.50 s` | **3/3 通过** |
| `resnet_stage1_128bit_demo` | 32768 / 16384 | **`128-bit-ternary`** | 8 / `raw` | 1 | `7.66e-9` | `7.60e-9` | `7.77e-9` | `4.84 s` | **1/1 通过** |

- **Tier 1B 真实 `hefra` Stage 2 单卡 A800 CUDA 实测（`dzeshell` / `gpu9`，作业 `6889376`，`128-bit-ternary` 16/16 全通）**：
  - 独立 CUDA 版 `libhefra_runtime.so` 零改上游源码编译通过（仓库外补入 `EM_CUDA=190` / `SHF_COMPRESSED=0x800`）。
  - 4 组臂共 **16/16** 函数（16 次预热 + 48 次正式调用）全部满足 `live_allocations == 0`、`validation_bytes_read == 0` 及原逐槽 CKKS 容差（`1e-5 + 1e-4|ref|`），原始 JSON 位于 [`results/tier1b_dzeshell_a800/`](file:///Users/lhohy/Projects/hefra-arranger-bridge/results/tier1b_dzeshell_a800)：

| 实测臂（全部 `128-bit-ternary`） | `N` / 分片 | A800 在线中位合计 | 保留显存峰值 | 单分片 H2D | 精度（最大误差 / 容差） | 横向对照 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Arm 1 · Transformer Linear | 16384 / 3 | **81.59 ms** | 0.073 GiB | — | 原容差 **3/3** | 较 CPU ELF（`7,403.26 ms`）提速 **90.74×** |
| Arm 2 · ResNet 卷积+激活 | 32768 / 1 | **86.57 ms** | 0.670 GiB | — | 原容差 **1/1** | 较 CPU ELF（`4,842.54 ms`）提速 **55.94×**，`encode_route=auto` 原生通过 |
| Arm 3 · 全尺寸 BERT L0 `Linear768` | 65536 / 6 | **1,356.84 ms** | **0.684 GiB** | 622.5 MiB | 整张量 `4.64e-8`，**6/6** | R27a：`199.43 ms` / `21.70 GiB` / `0/4` 容差 / 安全 `NOT_MET` |
| Arm 4 · 全尺寸 BERT L0 `Res+LN2` | 65536 / 6 | **736.17 ms** | **0.899 GiB** | 790.5 MiB | 近似 `1.78e-8`（精确 L2 `2.62e-4`），**6/6** | R27a：`253.62 ms` / `15.75 GiB` / `4/4` 容差 / 安全 `NOT_MET` |

  - **Arm 3–4 时延差距的定量归因（直接支撑上游 P0 诉求 #1）**：
    1. **单输出强制拆片导致 6× 重复计算**：`Res+LN2` 中占约 90% 开销的共享均值/方差与 15 阶 Remez `rsqrt` 被 6 个独立分片各算了一遍（单分片仅 `121.4–126.6 ms`）；`Linear768` 中 6 路输入的共享 baby-step 旋转也被重复执行 6 次。
    2. **按次开关会话导致每分片重复 H2D 传输**：`run_cuda_bundle` 每次调用重新上传 EVK 与权重（Arm 3 每分片 `622.5 MiB`、6 分片共 `3.73 GiB`；Arm 4 每分片 `790.5 MiB`、6 分片共 `4.74 GiB`），均计入当前单次调用时延。
    3. **显存与安全优势显著**：`hefra` 在正式 `128-bit-ternary` 下仅占 **0.68–0.90 GiB 显存**（不到 R27a 的 **1/17–1/31**）且原逐槽容差 **12/12 全通**。一旦上游落地多输出与常驻会话，`Res+LN2` 有望压至 `~120–140 ms`（快于 R27a），`Linear768` 结合 `dual` u32 catalog 也有望压至 `~200–250 ms`。

### 6.2 阶段总表

| 编号 | 任务 | 规格文档 | 状态与结论 |
| --- | --- | --- | --- |
| **R28a** | Poseidon 侧 `pt_agent` → `arranger` 重命名 | [R28a-rename-pt-agent-to-arranger.md](file:///Users/lhohy/Projects/Poseidon/DSL/DSL_agent/docs/arranger/specs/R28a-rename-pt-agent-to-arranger.md) | **已完成（`R28A_MAC_PASS`）**，已提交并推送至 `Poseidon` `lhy-agent-dsl`（`25e384e3`） |
| **P1B** | 单卡 A800 CUDA 真密文验证 + 全尺寸 BERT-base L0 | [P1B-hefra-a800-single-gpu-eval.md](file:///Users/lhohy/Projects/hefra-arranger-bridge/docs/P1B-hefra-a800-single-gpu-eval.md) | **已完成（`P1B_A800_PASS`）**：4 臂 16/16 函数在 `128-bit-ternary` 下全通原逐槽容差；待同步进 `hefra` `dsl` 分支 |

---

## 7. 面向 `hefra` 的后续优化方向

### 7.1 P0（本侧立即可做，不依赖上游改动）
1. **延迟 `fhe.relin`（3 分量密文累加）**：利用 `hefra.dsl.native` 原生解耦 `fhe.mul` 与 `fhe.relin` 的能力，在点积、卷积、多项式累加树末端统一 `fhe.relin`，减少 KeySwitch 次数与显存读写。
2. **`hefra` 真实代价模型回填与 `single`/`dual` 自动选型**：将 `P1B` 实测的 `hefra` A800 算子耗时与显存接入 `arranger` 增量代价引擎，自动在 `single`（u64）与 `dual`（u32 双素数）catalog、布局方案和旋转键数量间搜索最优组合。
3. **导出前极小零系数剪枝**：按数学误差界过滤对称多项式拟合产生的 `~1e-16` 奇次零项，同时减少明密乘并消除 G8 的 CPU 路径全零同层冲突。
4. **宿主多段编排器（Host-side Multi-segment Driver）**：在 HVM1 放开多输出与指令上限前，由 `hefra-arranger-bridge` 导出多段 `.hefra` 调度图，在单会话中串联完整 0-Boot 模块（如完整 Q/K/V/O + Res+LN1 + FFN 分片）。

### 7.2 P1（待 `hefra` 上游能力合入后立即接通）
1. **整网深层密文执行**：上游合入大环 GPU `fhe.bootstrap` 后，直接把 `arranger` 既有的 Boot 预算规划、敏感度分析与输入峰控接入 `fhe.bootstrap`，打通完整 20 层 ResNet-20、12 层 BERT-base 与 Qwen2-0.5B。
2. **跨层零重编模板复用**：上游解耦 `stage1_key` 与权重挂载后，在 `hefra` 侧恢复同构跨层零重编换权重（预计保留 2–4× 离线编译提速）。
