# Arranger 前端与 Hefra 后端对齐需求清单（基于历次需求与 `hefra@8c7c62f` 实测）

> **更新日期**：2026-12-21  
> **历史需求基线**：2026-12-10 首批 5 项需求（[integration-spec.md §4](file:///Users/lhohy/Projects/hefra/frontends/arranger/docs/integration-spec.md#L69-L77)） + 2026-12-14 上周周报 5 项需求（带自举整网、跨函数密文串联、非线性近似、跨层模板、搜索与验收）。

---

## 一、历史需求进展总览（从 12/10 与 12/14 原始需求出发）

| 历史需求 | 首次提出 | 原来有没有 | 当前状态（`hefra@8c7c62f`） |
| --- | --- | --- | --- |
| **1. 多密文输出 + HVM1 容量扩容** | 12/10 P0 | 无（仅单输出、8K 指令） | **已关闭**（`11d6647` 已落地多输出与 262K 指令/2M 站点，A800 全通） |
| **2. CPU `auto` 同层全零常量去重** | 12/10 P1 | 无（CPU 端冲突报错） | **已关闭**（`11d6647` 已修复，G8 回归通过） |
| **3. 非线性 `exp`/`inv_sqrt` 与 `poly_eval` 域映射** | 12/10 P2 / 12/14 | 无 | **已关闭**（`11d6647` 已支持，前端亦可显式展开基础算子） |
| **4. 大环 GPU 原生自举（整网执行）** | 12/10 P0 / 12/14 | 仅 `N=1024` 原型 | **主体已合入，仍有 2 项后端卡点 + 1 项分层扩展**（见下表 #1） |
| **5. 跨函数设备密文串联与共享密钥** | 12/14 | 无（仅单包 `HOST_VIEW`） | **未实现（沿用 P0）**（见下表 #2） |
| **6. 同构跨层零重编模板复用** | 12/10 P1 / 12/14 | 无（`stage1_key` 绑权重） | **未实现（沿用 P1）**（见下表 #3） |
| **7. 搜索与验收统计回传** | 12/14 | 仅基础时间与总显存 | **部分实现**（已有执行/下载时间、显存、数值状态；缺逐站自举轨迹与正式安全证书） |

---

## 二、当前仍需后端配合的清单（原需求未完项 + 本轮实测扩展项）

### 1. [P0 · 源自 12/10 & 12/14“大环 GPU 自举”的扩展] 通用前端接入 Q43/P11 原生自举
- **原来有没有**：`hefra@8c7c62f` 已有原生 Q43/P11 自举内核（基准脚本可跑通 A800 5.251 s ResNet-20），但仅面向手写基准路径，缺少面向通用前端导出图的默认接入路径。
- **为什么需要**：本轮用 Arranger 导出图实测触发三处阻塞：① 默认 `HEFRA_PROFILE=aot-cuda` 未编入 `hefra.bench.ckks_bootstrap` 扩展；② 内置 `TripleDouble` 在 `stage1/_native_c2s.py:169` 的 `bind_qp` 中与应用侧外置 `fhe.const_raw` 冲突报 `C2S PT literal provenance`；③ `Q43` 素数约 32-bit，`_native_data.py:142` 的 `ladder(2^40)` 收敛至 $2^{32}$，与自举出口 $2^{40}$ 相除使 `_native_plan.py:577` 自动 `mul_plain` 尺度为 $2^{24} < b_{\min}=2^{25}$ 报 `UNSAT`。
- **为何不在 Agent 做**：①② 位于 Hefra 自身编译目标与 Stage 1 校验内部，Agent 无法触达；③ 项 Agent 虽可通过在导出器硬编码 Q43 素数表、逐边手写 `fhe.encode(w, scale=divisor(q))` + 双重重缩放临时绕过，但会把后端素数链细节强耦合进前端。
- **需要后端怎么做**：默认构建内置标准 `s2c_q43_real_k17` 策略；`bind_qp` 隔离模板常量与应用 `const_raw` 索引；为 `Q43/rational` 增加固定 $2^{40}$ 尺度自动规划开关。

### 2. [P0 · 沿用 12/14“跨函数密文串联”] 多 `.hefra` 常驻 Session GPU 显存密文交接与共享 EVK 池
- **原来有没有**：无。现行 C API 仅支持单 `.hefra` 包通过 `HOST_VIEW` 在主机/设备间拷贝密文，且每个 Session 独立挂载一份 EVK 显存。
- **为什么需要**：12 层 BERT-base（181 阶段）与 Qwen2-0.5B 超出单 `.hefra` 包常驻容量，必须拆包串联；若每次边界 `D2H -> H2D` 往返且 12 层重复挂载 113 把旋转键和自举密钥，会超出 80 GiB 显存并引入大量主机拷贝。
- **为何不在 Agent 做**：显存分配与 `CUdeviceptr` 生命周期完全封装在闭源/独立 C 库 `libhefra_runtime.so` 内部，Agent 只调用公开 Runtime API，物理上无法跨 Session 直接共享设备显存指针。
- **需要后端怎么做**：提供进程内共享设备端 EVK 池，以及经 `(basis, scale_bits, ncomp, keyset)` 校验的设备密文句柄交接接口（全程零主机拷贝、零中间解密）。

### 3. [P1 · 沿用 12/10 & 12/14“跨层模板”] `stage1_key` 与权重载荷解耦
- **原来有没有**：无。`python-core/cache.py:1040` 的 `stage1_key` 仍直接绑定全量 `raw_weights` 摘要。
- **为什么需要**：Arranger 前端已完成 $O(1)$ 同构聚类（12 层 BERT 25 块 → 3 簇，22 块重绑 `6.32 ms`），但后端每换一层权重仍需重走完整 Stage 1/2，导致深层模型离线编译耗时随层数线性增长。
- **为何不在 Agent 做**：`.hefra` 包与 `ParamStore` 清单在 Stage 2 编译期做完整性签名绑定，Agent 无法在不经过后端重新签发的情况下直接替换外部权重文件（Runtime 会拒载）。
- **需要后端怎么做**：将 `stage1_key` 拆为结构键与权重幅值包络表，提供 `rebind_stage2_weights` 仅重编码新权重 slab、跳过 MLIR 下降与物理排布。

### 4. [P1 · 本轮新增扩展] 驱动 `535.154.05` 下常驻 CUDA Graph 捕获兼容
- **原来有没有**：`hefra@8c7c62f` 新合入常驻 CUDA Graph 回放，但未兼容 535 系列旧驱动。
- **为什么需要**：西南一区超算独占 A800 节点由运维锁定驱动 `535.154.05`，本轮 `ctest` 中 `test_session_cuda_graph` 触发 `cuStreamGetCtx: CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED (900)`，导致该集群无法启用 CUDA Graph 加速。
- **为何不在 Agent 做**：`cuStreamGetCtx` 位于 `hefra/runtime/cuda/hal_cuda.cu` 并编入 `libhefra_runtime.so`，属于 Runtime 内部驱动调用。
- **需要后端怎么做**：在 `cuStreamBeginCapture` 前缓存流所属 `CUcontext` 并在捕获态内跳过 `cuStreamGetCtx` 查询，同时提供显式关闭图捕获的回退开关。

---

> **说明（归前端自消化、不再作为后端阻塞项）**：本轮实测发现的高阶 Chebyshev 激活在 `lazy_rescale=True` 下触发漂移带报错，可直接在 Arranger 导出器内按子树粒度分流（仅对线性归约树启用 `lazy_rescale`，多项式子树保持 `eager`）自主解决，不列为后端必需需求；12/14 提出的“逐站自举轨迹与正式安全证书”随上述自举与安全认证工作同步演进。
