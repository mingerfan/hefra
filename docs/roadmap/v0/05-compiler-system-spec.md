# 05. 编译系统详细规格（Spec）

本文档定义 Hefra v0 的目录扩展布局、与现有 `hefra/` 源码对齐的 L0 构建与扩展链改造清单、离线 AOT CLI 与完备三级缓存键、TOML 硬件/拓扑配置与校验规则、L0 只读 `HwQuery` API、Python DSL 接入以及 v0 三步发布验收门禁（M0/M1/M2）。

---

## 一、与现有 `hefra/` 仓库对齐的 L0 改动清单（库设计 Agent 串行维护）

所有路径相对 `hefra/`。下列 L0 改动由获委派的库设计 Agent 负责；Benchmark Agent 与 Hoist Agent 不得修改这些文件。各角色仍须遵守 [AGENTS.md](../../../AGENTS.md) 的三层隔离与打包约束：

| 现有仓库接点 | 必须实施的精确改动 |
| :--- | :--- |
| `CMakeLists.txt`、`src/Dialect/Registration.cpp`、`src/Transforms/Passes.cpp`、`src/Bindings/` | 新增 6 个自有 Dialect 的 TableGen ODS 生成依赖、Stage 1/2 下降 Pass 与 Gate 1A/1B Verifier；接回现有 Registration CAPI/nanobind。Runtime 作为独立 L0 库链接，进程内**唯一**一份 `HefraHostFnRegistry`（禁止把静态表复制进各扩展 DSO）。 |
| `cmake/LLVMInitCache.cmake`、`CMakePresets.json`、`scripts/init`、`python-core/dependencies.py`、`python-core/build.py` | 保留轻量默认配置；新增离线编译 Profile：**`aot-cpu` (`LLVM_TARGETS_TO_BUILD=Native`)** 与 **`aot-cuda` (`LLVM_TARGETS_TO_BUILD="Native;NVPTX"`)**（均不依赖 `ExecutionEngine`）。让 `init`、`.deps/ready.lock` 指纹、`CMakePresets.json` 与 `build.py` 共用同一份 Profile 解析器，按 `(deps.lock, profile, target, Python ABI)` 隔离 LLVM/Hefra 构建树，修复快速返回跳过重配的问题。 |
| `python-core/components/`、`cmake/Components.cmake`、`cmake/BuildMLIR.cmake`、`cmake/PythonBindings.cmake` | 保持按组件裁剪（不用 `RegisterEverything`）；补齐 `aot-cpu` / `aot-cuda` 所需的 `linalg/scf/memref/vector/LLVM` 及条件性 `gpu/nvvm` conversion、LLVM IR translation、TargetMachine、`mlir-tblgen`；将 6 个自有 Dialect 的 Python bindings 挂入 `hefra._mlir.dialects.*`（维持 `MLIR_BINDINGS_PYTHON_NB_DOMAIN=hefra` 与 `hefra._mlir.` 隔离）。 |
| `python-core/layers.py`、`extension_spec.py`、`extensions.py` | `layers.py` 仍是唯一扩展层注册表，在 `LayerSpec` 新增 `ext_func_prefix_template`（自动派生 `ext_<name>_`、`bench_<name>_`、`example_<name>_`，不硬编码目录名）。`ExtensionSpec` 新增可选 `registration_kinds`（默认 `("passes",)` 兼容旧扩展，可选 `"host_funcs"`）与受校验设备核 sidecar 清单；发现结果产出能力位 `has_native / has_passes / has_host_funcs / has_cuda_kernels`。 |
| `include/hefra/ExtFunc.h`、`DispatchABI.h`（新增） | 与 [Extension.h](../../../include/hefra/Extension.h) 对称提供 `HEFRA_REGISTER_EXT_FUNCS`，适配 `-fno-exceptions`（纯状态码/静态错误文本，不 throw），向唯一 `HefraHostFnRegistry` 提交不可变签名表，幂等且验前缀/重名。 |
| `python-core/templates/ExtensionBindings.cpp.j2`、`extension_module.py.j2`、`extensions.cmake.j2`、`extensions-watch.cmake.j2` | 前两者按能力位分别生成 `register_passes()`、`register_ext_funcs()` 与准确的 `__all__`；`extensions.cmake.j2` 按实际能力位向 `check_extension.py` 传入精确的 `--register-passes-symbol` / `--register-ext-funcs-symbol` 与同等预处理 defines；`.cu/.cuh` 走独立离线设备编译 target（产 CUBIN + 契约审计），不混入宿主机 `.cpp` 的 `nm` 审计，并在 `extensions-watch` 中纳入监控。 |
| `python-core/generate.py`、`check_extension.py`、`build.py` | 升级 `_mlir/_bundle_manifest.json` 至 schema v2（保留能力位与资源摘要，旧 v1 按 pass-only 兼容）；同步修改 `build.py::validate_bundle_manifest_payload` 显式校验并保留新字段（不被重建字典丢弃）。`check_extension.py` 在源码、预处理和 `nm -g --defined-only -C` 三层检查每类已声明入口恰好一次，继续严禁全局符号/弱符号/外部 include 泄露。 |
| `scripts/build_wheel.py`、`pyproject.toml`、`MANIFEST.in` | 更新 wheel smoke test：不再对 `has_native` 无条件调用两次 `register_passes()`，而是按每种能力位分别幂等注册并真实链接调用一个 host-only import。CPU Wheel 不带强制 CUDA/NCCL `DT_NEEDED`（GPU 能力显式运行期探测）；新增安装产物归入 `COMPONENT HefraPythonModules` 并覆盖 `MANIFEST.in`；保持非纯 Python wheel 保护、`$ORIGIN` RPATH 与无构建机路径泄漏。 |

---

## 二、CLI 入口与配置格式

### 2.1 CLI 命令与产物目录划分（不破坏现有 `hefra [flags] script.py`）
在 `python-core/__main__.py` 的旧解析器前拦截保留子命令 `compile / inspect / run`（兼容 `hefra [旧选项] script.py`、`--extra-ext` 与 `--build-only`）。

**仓库内产物目录约定**：模型编译产物**不直接写入 `build/` 根目录**，而是统一落在 `build/artifacts/` 下，并按 `layers.py` 中对应扩展层的 `<layer_dir>/<name>/` 隔离（如 `build/artifacts/benchmarks/<bench_name>/`、`build/artifacts/examples/<demo_name>/`；非扩展层临时脚本归入 `build/artifacts/adhoc/<stem>/`）。省去 `-o` 时按此规则自动推导默认输出路径；显式 `-o <path>` 与安装态 Wheel 允许写入任意用户目录（安装态严禁假设仓库 `build/` 存在）：

```bash
# 1. Stage 1：产出硬件无关、仅存紧凑 raw_blobs/ 且可跨进程独立重载的 RNS 工件目录
hefra compile benchmarks/poly_demo/model.py --stage1-only \
  -o build/artifacts/benchmarks/poly_demo/model.s1/

# 2. Stage 2：离线 AOT 产出单规格或多 Plan Fat Bundle
# --plain-encode 可选：offline_rns | coeff_gpu | online_gpu | auto
hefra compile build/artifacts/benchmarks/poly_demo/model.s1/ \
  --plan targets/2x_h100_nvlink.toml \
  --plan targets/2x_h100_staged.toml \
  --placement benchmarks/poly_demo/placement.toml \
  --plain-encode=auto \
  -o build/artifacts/benchmarks/poly_demo/model.hefra

# 3. 检查离线包 TOC、各明文编码路线、各卡 H2D 字节与显存/workspace 峰值、EVK 需求与导入符号
hefra inspect build/artifacts/benchmarks/poly_demo/model.hefra

# 4. 运行离线包（可指定 plan 或按本机实测自动选择首个达标 Plan）
hefra run build/artifacts/benchmarks/poly_demo/model.hefra \
  --plan 2x_h100_nvlink --params benchmarks/poly_demo/params.json
```

**`build/` 目录整体隔离布局（源码仓开发态，全受根 `.gitignore` `/build/` 覆盖）**：
```text
build/
├── llvm/                               # LLVM/MLIR Ninja 构建树（按 profile 隔离）
├── profiles/                           # Hefra C++ 扩展构建 Profile（build.py 维护）
├── profiler/                           # Runtime Profiler 报告及 cuda-sm… 独立库构建目录
├── release/                            # 默认发布构建（build.py 维护）
├── clangd/                             # IDE compile_commands
├── artifacts/                          # 离线 AOT 模型编译产物（按层/名隔离）
│   ├── benchmarks/<bench_name>/        # 如 model.s1/、model.hefra
│   ├── examples/<demo_name>/
│   └── adhoc/<stem>/
└── cache/                              # 源码仓默认本地缓存与 stat-index（安装态改用 $XDG_CACHE_HOME/hefra 或 --cache-dir）
    ├── stat_index.json
    ├── stage1/
    ├── params/                         # 派生 coeff / pt 内容寻址仓
    ├── kernels/                        # CPU .so / CUDA .cubin 缓存
    └── stage2/
```

### 2.2 配置格式：TOML 用于编辑，JSON 用于工件与清单
- **Stage 2 外部配置**：`target.toml`（含设备与拓扑）、`profile.toml` 和可选的 `placement.toml` 使用 TOML，由 Python 标准库 `tomllib` 解析，无须新增运行期依赖。`benchmarks/`、`examples/` 和本地工具可用 YAML 迭代，但进入正式编译入口前须转成 TOML；正式 CLI 不直接读取 YAML。
- **工件与清单**：编译器导出的 `interface.json`、运行时参数绑定清单 `params.json`、部署包中的 canonical JSON 元数据保留现有 JSON 格式，不因 Stage 2 输入格式改变而迁移。
- **解析后校验**：重复键或表重定义由 `tomllib` 拒绝；随后校验 schema 版本、字段类型、数值有限性（拒绝 `NaN/Inf`）、单位、有向链路端点与通信域成员。只把规范化后的结构交给 C++ 和缓存键生成器：不计注释、空白或键顺序，但保留有语义的数组顺序（如 `ordered_members`）。

---

## 三、内容寻址缓存键与“尽量避免大 Blob SHA-256”获取规则

> **核心原则（不设 `--verify=strict` 严格重扫模式）**：FHE 大模型权重与 `@evk` 动辄数十 GB，按 2 GB/s 读盘每次全扫 40 GB 即浪费 20 秒，会直接摧毁“毫秒~秒级重编”和冷启动延迟。因此 **SHA-256 仅用于定义逻辑内容身份与保护小体积控制面/代码，绝不在常规命中或启动时重读 GB 级大 Blob**！

### 3.1 缓存 Key 字段表（`stat` 元组本身不进入内容 Key）

| 缓存级别 | 必须覆盖的完整 Key 字段 |
| :--- | :--- |
| **Stage 1 Cache（内容身份）** | 规范源 IR、全部被引用 raw 权重的内容身份（`sha256` / `shape` / `dtype`）、输入区间/`max_abs_bound`/误差前提与输出预算及外部编排契约、参数目录与 `basis_at_level` / 安全策略、Stage 1 `rel_tol` 容差及逻辑 `RN64`/规划/分析策略版本、`encoder_convention`、**已解析 `fhe.nonlinear` 配方与系数/模板/审定证物内容摘要（不光看版本号）**、**`fhe.custom_call` 语义与数值传递契约摘要及授权策略（路线 A 含 RNS 模板摘要；路线 B 仅含逻辑导入身份，绝不塞入二进制审批记录，原地改底层二进制不使 Stage 1 失效）**、Stage 1 Pass 顺序与选项、参与的扩展实现指纹、构建指纹 `hefra_build_id`（**不含物理 `residue_format`**：同一小素数 Stage 1 工件可跨 CPU `u64` 与 GPU `u32` 复用） |
| **Derived Param Cache（派生编码身份）** | **派生 `coeff`**：`(raw_sha256, raw_dtype/shape, context_id, slot_map, scale_bits, encoder_ver, coeff_format=i64)`（16 字符 hex `scale_bits` 比特级精确匹配，不含 `rel_tol`，与 `Q_slice` 和 `u32/u64` 无关，可跨多卡共享）；**派生 `pt`**：在 `coeff` 身份基础上追加 `(ordered_prime_ids, residue_format, domain, physical_layout)` |
| **Kernel Cache** | 单个 `executable` 完整 IR（或手写 `.cu` / 路线 B provider `.so`/`.cubin` **真实字节与 sidecar 摘要**，同名同版本改字节必 miss）、Dispatch ABI 版本、binding/alias/**`binding_format`**/launch 契约、精确 `triple/ISA/SM/feature_flags`、Codegen 选项、构建期工具链指纹与构建 Profile |
| **Stage 2 / Plan Cache（计划身份）** | **Stage 1 根摘要（仅由已校验的控制工件与规范 blob 引用清单计算，不递归重读 GB 文件）**、规范化 `target/topology/domain rank order`、`placement/profile`、**物理存储格式 `residue_format` 与归约位宽策略**、**`--plain-encode` 策略与规划器版本**、**路线 B provider 选择、核字节摘要及数值审批记录/策略指纹（审批变更或撤销绝不复用旧 Safe 结论）**、显存/workspace/在途槽预算、分片通信算法、调度/打包/VM 版本、所选 kernel/派生 blob 引用与 import 签名指纹、`hefra_build_id` |

### 3.2 低开销摘要获取与原子入库规则（命中路径 0 字节读盘）

1. **小体积控制面与代码（KB ~ 几 MB）**：Header 结构、TOC、JSON 清单、IR、`VM_CODE`、`CPU_ELF / CUDA_CUBIN` 直接计算 SHA-256（耗时仅数毫秒）；Pass/Verifier/扩展/LLVM/CUDA 版本直接读取构建期生成的静态 `hefra_build_id` 或 `_bundle_manifest.json` 指纹，绝不扫描数百 MB 的工具链库（外换未固定版本 `ptxas` 时更新指纹或清缓存）。
2. **本地可编辑原始大权重（`stat-index` 元数据缓存优先）**：
   - 本地维护轻量 `stat-index`（按本机挂载实例隔离，记录 `canonical_path -> dev, ino, size, mtime_ns, ctime_ns, racy_flag, content_sha256`）；
   - 查找时对实际打开的 `fd` 做 `fstat`：元数据全匹配且非 `racy` 时直接复用缓存的 `content_sha256`（**0 字节读盘**）；
   - **仅当元数据缺失、变化或建索引时落在同一文件系统时间刻度（`racy`）时**，才流式重算 SHA-256（哈希前后对同一 `fd` 复核 `fstat`，读到一半被修改则丢弃；当 Stage 1 需要复制权重进 `raw_blobs/` 时，直接对流式复制的那串字节算一次摘要，不重复读盘）。
3. **不可变内容寻址仓（`raw_blobs/`、`coeff/`、`pt/`、`build/cache/`，安装态为 `$XDG_CACHE_HOME/hefra`）**：
   - 写入时走同文件系统临时文件边写边算一次 SHA-256，校验字节长度后原子 `rename`（不覆盖已有内容 ID，不建指向可写源的硬链接）；
   - 入库后的大 Blob 在后续 Stage 2 命中和 Runtime 启动时，**只核对清单 ID、文件存在性、字节长度与 Span 边界（校验阶段读取 payload 为 0 字节）**；若遇到长度不符或 Span 越界则直接报错拒用或重建。

---

### 3.3 原生编译器 E1/E4 的复用边界

- [Gate 1A 可选范围精化](03-lowering-spec.md#24-gate-1averify-fhe-crypto-contract在-pass-12-后擦除-fhe-前执行) 的 `range_refinements` 由调用方指定边和闭划分。单条最多 262144 段，全图最多 524288 段。展开跟踪 SSA 替换，临时 `hefra.range_anchor` 只在快照或改写间定位结果。规划器将源边映射到管理操作插入后的实际值，进入 Gate 1A 前已移除标记。Gate 1B 与 v1 RNS 工件无新增属性。非空提示与 `preserve_fhe=True` 同用时直接拒绝。
- 启用时，`stage1_key` 的输入契约记录展开后和最终规划后的规范提示。边按块参数、再按操作结果的定义序编号，按输出、输入和划分排序。显式端点记 binary64 位模式，正负零统一为零。均分只记段数。键中不含标注名、对象地址或文件路径。未启用时不新增键字段或图扫描。
- 可选 `HFA1.ranges` 传递规划后的 `[输出序号, 输入序号, K, 端点位模式数组]`。显式划分令 `K=0`，均分令数组为空。原生端独立校验格式和预算，并从真实 SSA 及已认证常量重算。候选无法核验时沿用普通界。若原生端对整阶段返回 `UNSUPPORTED`，带提示的请求显式告警并仅用 Python 检查普通界。E1 等价证据包含完整控制请求，端点或划分变化时重新执行数值传播，`HAB1` 格式不变。
- Stage 1 内容键用 `stored_constants` 区分可信快照与旧版不可见文件，原始路径、文件描述符和物理布局不入键。**含文件证据的请求不复用 E1 数值报告**。从 v1 缓存发布工件时，对即将交付的文件证据复核长度和摘要。StatIndex 命中后仍可免读原文件，普通 Gate 1B 保留元数据校验。v2 只按冻结的 `inline` 集合提供区间。
- **E1，仅本次 Stage 1 编译**：原生 Bootstrap 规划试算与最终 Gate 1A 分别验证。只有获胜试算与最终请求的活动 SSA、控制、不可变内联数据、区间和绑定证据等价，且实际实现、授权和 KeySwitch 重放通过时，才把不可变的数值报告解码到当前 SSA；不复用 `Analysis` 对象或许可。D3 只归一化由实现决定的定义名与 scope。等价证据缺失走原路径，校验失败仍拒绝。纯 S2C 构建只保留改写前快照，逐站重新解析、检查并调用策略。`HEFRA_E1_REUSE=0` 可关闭这两项复用及 §3.7 的 C2S 复用。
- **固定输入交接**：`compile_stage2(..., expected_stage1_sha256=...)`（CLI `--stage1-sha256`）由调用方提供**独立批准的** `VerifiedNativeArtifact.root_digest`。始终重开 `.s1` 并执行 Gate 1B，另校验该根摘要及所有 loose/Pack 载荷，包括未使用条目，再进行目标规划。不能从待验目录自取摘要作批准，也不能据此认定已更改的源程序仍等价。普通未指定 pin 的 Gate 1B 保持原有元数据路径。
- **显式可信本地缓存**：`compile_stage2_cuda(..., cache_dir=...)`（CLI `--cache-dir`）允许原生 `coeff` 路线在 `coeff-v1/<context_id>/` 写入最多 256 条的只读 Pack；不指定目录不建立系数缓存。索引为定长 `(派生键, 载荷 SHA-256)` 对，文件名绑定索引，记录位置由顺序及 `8*N` 唯一确定。上下文目录加写锁，校验后同步文件、无覆盖发布并同步目录。命中仍核对原始输入和系数字节，按摘要判断全零；不共享参数布局、EVK、已批准的计划或数值结论。Python 和 shadow 不依赖该派生缓存。
- **静态 CUBIN**：默认使用 XDG 缓存或显式 `cache_dir` 下的 `cuda-kernels/`。对实际编译环境、预处理依赖、工具内容、命令、SM、格式、ABI、源码与 sidecar 建键；无法确定依赖时只编译不复用。命中仍验引用、镜像和 CUBIN 合约。仅适用于受信的本机工具链与缓存目录；不要从不可信位置复制派生映射。

以上两种显式验证和派生值消费、以及静态 CUDA 工具链指纹是 §3.2 零载荷读取目标之外的**编译期**工作，不改变运行期打开 Session 的校验策略。缓存没有在线 GC；清理或替换目录前须停止相关读写者。

### 3.4 Stage 1 私有批次与独立验证

- Gate 1A **按需读取 raw 常量**。Python 一次读取并核验一个范围。原生分析通过 `HEFRA_COMPILER_READ_FD` 借用 `(fd, offset, size)`，对同一份 `pread` 快照核验摘要并分析，最后一次使用后释放。每个分片共用一个描述符，按 `RLIMIT_NOFILE` 预留余量，超过预算的文件分块转存到一个私有临时文件。原生字面量缓冲与逐槽向量共享编译内存预算。
- **PT 写入**：仅对私有 Pack 中写入临时文件的离线批次，先核对有序 QP 根，再按摘要首用顺序去重并规划分片（含上批未满片、超大片和跨批重复）。从同一临时文件按偏移读取；每片独占写入流和 SHA-256，按实际复制字节同时核对每个新条目的摘要。按序收取结果、封片，最后才发布只读索引。复制或封片失败时等待工作线程退出并丢弃私有写入器。共享 `ContentStore` 的锁、内容核验和发布规则不变。`HEFRA_PACK_THRESHOLD=off` 可禁用 Pack。
- **区间向量**：AVX2 路径允许带符号零和精确抵消，不对这些精确结果作 ULP 步进。四角乘积须逐一安全，非零因子下溢到零、非正规数、极端正规数及非有限结果仍在提交四元组前转标量。相等时保留原选择顺序，歧义零仍交给 Python oracle；不改变 SSA、溢出 witness 和诊断顺序。`HEFRA_CPU_SIMD=off` 可对拍标量。
- **验证与摘要**：保留两次 Gate 1A 和新上下文 Gate 1B。Generic ASM 仍按完整函数顺序打印，单函数哈希原 UTF-8，多函数哈希原规范 JSON 数组；只对转义、编码与摘要分块，不复用自报摘要。私有离线批次不代替 Gate 1B 后的 QP 验证：按已核准的有序句柄逐项打开一次、对同一流核长度与 SHA-256，按句柄顺序报告首错。
- **资源边界**：分片复制和 QP 验证按 `HEFRA_JOBS`、`HEFRA_COMPILE_MEMORY_MIB` 与文件描述符软限额选窗口，最多 32 个并发流，每流复用至多 1 MiB 载荷缓冲；I/O 深度单独限制传输，不占用哈希的并发额度。`HEFRA_JOBS=1` 串行处理。工作内存额度不是进程 RSS 上限。跨轮使用缓存见[Agent 操作规范](../../compiler-cache-runbook.md)。

### 3.5 单卡 CUDA Basis Conversion 选形

`stage2_fusions={'basis_conv': 'auto'}`（CLI `--stage2-fusion basis_conv=auto`）只在目标 **SM70、N=65536、u32 且完整 Q‖P 的最大素数为 32 位、D=11、24≤L≤54** 时选单发射。默认仍为 `off`；显式 `on` 对全部合法 D=2..12 请求融合。CPU、多 rank 或指定 SDK 缺少对应字宽的导出时关闭。其他 SM、N、字宽、30/31 位特化镜像及范围外形状没有自动开启的依据。这里的 SM 来自离线目标，不探测编译机。

- D 是 ModRaise 的全部源行、ModUp 的**实际选中**行（全局分组后与活跃行相交），或 NTT-CRT 去除的后缀长度；L 是投影目的行数，不是源 Q 的大小。D=1 的 suffix 仍用 `ntt_crt_center`。普通 ModDown/Rescale 不套用 lift 规则。
- Python 和原生 Stream 构造后统一标记，实际发射仍校验索引、类型和跨度。融合不物化 Garner 的 W；suffix 单发射的 U/C 必须不重叠，物理规划照常核算峰值，C2C1 复核绑定。定长分支与通用实现共用同一静态入口、字运算、符号判定和 sidecar。
- 只有 `auto` 的策略键追加选择器版本；目标、格式和受验图仍分别入计划键。静态镜像按 §3.3 复用，不按 D/L 生成多个 CUBIN。复测方法与范围见 [Basis Conversion 留出实验](../../basis-conv.md)。

### 3.6 静态 CUDA 镜像的 NTT 与累加特化

- 仅当目标为 SM70、环维数 N=65536、u32 且 Q‖P 的最大素数为 32 位时，Stage 2 传 `-DHEFRA_NTT_64K=1`。其他环维数共用不含该分支的通用镜像，避免未执行的特化改变寄存器分配。编译选项已纳入 §3.3 的镜像键。运行时仍检查 N 和向量读写端的对齐，不满足时走原路径。正逆两遍的顺序、精确原位别名、根表和归一化约定不变。
- `poly_mac4/8` 与多 digit `key_switch_inner_d2/3/4` 的 u32 路径对原先逐字检查的输入按线程取无符号最大值，在该线程写回前检查 `<q`。检查前这些值只参与无符号算术，不决定地址。u64 继续逐值检查。入口、绑定、累加规则和 sidecar 不变。

### 3.7 源图到参数库的编译内优化

以下工作只在当前编译内进行，不改变缓存键、产物格式或执行计划。MLIR、SSA、原始 ID、参数序号与发布仍由主线程按原顺序处理。工作窗口服从 `CompileLimits`，I/O 深度限制传输而不串行化哈希；不能凭路径、只读权限或文件时间戳认定载荷已验证。

- **DSL raw**：只有主 DSL 的私有 Pack 可以暂存已归入源表的不可变字节。纯掩码生成器可显式使用内部 `_prepare_literals`，每批最多 32 条，逐条拷贝后再推进生成器。按序取得 SHA-256，立即发射带真实摘要的操作；前瞻错误不能盖过较早的 DSL 错误。普通字面量仍同步确定摘要。按首次出现顺序去重、分配偏移，不同分片可并行，同一分片仍按字节顺序哈希。同步文件源和离开主 trace 前排空；共享 CAS、host、后续规划不进入这个批次。计时需包含排空写片。
- **C2S 匹配**：只读模板候选显式声明 `match = template_only` 并实现 `match_template(self, template)`。逐站确认实际绑定，提供独立模板及其插入点，前后核对快照；旧式或覆写的 `match(main, template)` 保留独立主图副本和双图检查。仍核对原始主图。仅 native 的同一检查作用域、同一 MLIR Context 可按实际模块字节、密码上下文、层、步长、槽数和 Reference/Witness 角色复用不可变线性项，每层每角色至多一个 64 KiB 以内的模块快照。每站仍运行候选回调、硬门禁、边界和实现绑定检查，既不缓存 SSA，也不缓存授权。
- **Stage 2 系数**：按批读取 raw，逐条核长度、SHA-256，原序提交不可变快照。无持久缓存且需要落盘时，超过 8 条的原生输出窗口按批共用一个私有文件，按 `i × 8N` 写定长 i64 区间；小窗口保留单文件路径。只有整批成功、文件身份和长度核对且写端关闭后才交给规划器。可精确重试的数值拒绝重算整批，shadow 仍逐项独立对照。该临时文件不是 §3.3 的跨进程系数缓存。
- **普通 PT**：最终 Flow 验证后，仅预取存活、可窄化的普通 Pack PT。按源区间、摘要、N 和有序基去重；逐行检查 u64 长度、摘要和规范余数，转换为 u32 并计算目标摘要，按序写入私有快照。预取不分配参数序号，错误延至相应引用按原顺序报告；使用点仍核对逻辑描述符。单任务、资源不足、loose、无需窄化和 QP 保留各自原路径。私有快照交付 CPU 挂载或 CUDA 分片时，除范围和文件状态外，还核对实际消费字节的摘要；外层 Slab 另算摘要。

## 四、外部硬件配置 TOML 与 L0 只读 `HwQuery` API

### 4.1 `target.toml` 示例（单机双卡 NVLink）

```toml
schema_version = 1
name = "2x_h100_nvlink"
spmd_multi_node = false

[[devices]]
id = "cpu"
backend = "cpu"
exec_targets = ["llvm-cpu"]
node_id = 0
profile = "xeon_8480"
limits = { memory_bytes = 274_877_906_944, compute_units = 64, queues = 2 }

[[devices]]
id = "gpu0"
backend = "cuda"
exec_targets = ["cuda-sm90"]
node_id = 0
profile = "h100_sxm"
limits = { memory_bytes = 85_899_345_920, compute_units = 132, shared_mem_per_block = 232_448, queues = 3 }

[[devices]]
id = "gpu1"
backend = "cuda"
exec_targets = ["cuda-sm90"]
node_id = 0
profile = "h100_sxm"
limits = { memory_bytes = 85_899_345_920, compute_units = 132, shared_mem_per_block = 232_448, queues = 3 }

[[collective_domains]]
id = "gpu_mesh"
ordered_members = ["gpu0", "gpu1"]
transport = "nvlink"

[[links]]
src = "gpu0"
dst = "gpu1"
transport = "nvlink"
peer_access = true
profile_key = "nvlink4"

[[links]]
src = "gpu1"
dst = "gpu0"
transport = "nvlink"
peer_access = true
profile_key = "nvlink4"

[[links]]
src = "gpu0"
dst = "cpu"
transport = "pcie"
peer_access = false
profile_key = "pcie5_x16"

[[links]]
src = "cpu"
dst = "gpu0"
transport = "pcie"
peer_access = false
profile_key = "pcie5_x16"
```

### 4.2 L0 只读硬件查询 API（`include/hefra/Hardware/HwQuery.h`，C++ 与 Python 同名暴露）

严格分离**硬合法性**（Pass 必遵）与**软代价**（启发式参考）：

```cpp
namespace hefra::hw {

class HwQuery {
public:
  // === 硬合法性查询 ===
  bool supports_exec_target(llvm::StringRef dev, llvm::StringRef exec_target) const;
  DeviceLimits device_limits(llvm::StringRef dev) const;
  LinkLegality query_link(llvm::StringRef src_dev, llvm::StringRef dst_dev) const;
  bool has_collective_domain(llvm::StringRef domain_id) const;
  std::vector<std::string> domain_members(llvm::StringRef domain_id) const;

  // === 软代价查询（来自外部 profile.toml） ===
  double estimate_move_us(llvm::StringRef src_dev, llvm::StringRef dst_dev, uint64_t bytes) const;
  double estimate_collective_us(llvm::StringRef domain_id, llvm::StringRef op, uint64_t bytes) const;
  double estimate_kernel_us(llvm::StringRef dev, llvm::StringRef op, uint32_t limbs, uint32_t logN) const;
};

} // namespace hefra::hw
```

---

## 五、Python DSL（清晰边界）与 Python Pass

- **Python DSL (`hefra.dsl`)**：构建在 `hefra._mlir.dialects.*` 自动生成绑定之上，明确区分 **FHE 数学体（纯 Stage 1）** 与 **顶层同步宿主编排（连接 `flow.ext_call`）**，杜绝在未定链 FHE 中混入非法具体 RNS 或副作用：

```python
from hefra import dsl
from hefra.dsl import fhe, host

@dsl.fhe_func(scheme="ckks", logN=16, input_bounds={"x": 8.0})
def poly_branch(x: fhe.Ciphertext):
    w0 = fhe.encode(fhe.const_raw("w0", path="weights/w0.f64", shape=(32768,)))
    u = fhe.rotate(x, step=1) * w0
    # 通用非线性（fhe.relu/gelu/silu 等均为 fhe.nonlinear 语法糖，Pass 1.1 按注册配方展开）
    u = fhe.nonlinear(u, fn="hefra.silu@1", profile="ext.act.silu_poly@1")
    # 跨深度合流 x^4 + x：Stage 1 规划器按 rel_tol 自动选零开销 reinterpret_scale 或乘编码 1 + rescale 精确对齐
    u2 = fhe.square(u)
    u4 = fhe.square(u2)
    return u4 + u

@dsl.host_pipeline
def pipeline(x_ct, plain_meta):
    y_ct = poly_branch(x_ct)
    # 同步宿主 C++ 外调（来自 benchmarks/<name>/ExtOps.cpp，仅收发普通宿主张量/标量）
    stat = host.ext_call("bench_my_exp_summary", plain_meta)
    return y_ct, stat
```

- **Python Pass**：直接复用现有 `hefra.mlir.rewrite` 与 `passmanager`，配合 `hefra.hw.load_query(target_path, profile_path)` 快速验证自定义重写与放置策略，收益稳定后再 Hoist 为 C++ Pass 进 `extensions/`。

---

## 六、v0 发布验收门禁（三步全部属于 v0，缺一不可）

| 里程碑 | 必过真机/端到端验收（不可用上一层或合成拓扑替代） |
| :--- | :--- |
| **M0：CPU 黄金闭环** | **删除前端源码与原始权重文件后**跨进程重载同一紧凑 `model.s1/`，无源码运行 CPU AOT 包；验证已入库大 Blob 缓存命中/启动校验阶段 **payload 读取为 0 字节**，且原始权重同刻度等长改写不误命中旧 Stage 1；与独立大整数参考库逐系数对比并真实加解密验收（**同时覆盖 64-bit 单素数目录与真实路线 B 双素数目录**）：覆盖 `relin`、正负旋转（`switch-first`）、共轭、`x⁴+x` 跨深度合流（小差距走零开销 `fhe.reinterpret_scale` 且不改原值他用，大差距走明文 1 + Rescale 并核验 $U$ 与最终 `scale_bits`）、**`fhe.nonlinear` 多段复合配方展开/未注册配方拒编/两层串联 `ReLU(ReLU(0))` 域负测及夹带算术后的非恒定配方回归**、**`fhe.custom_call` 路线 A（标准 RNS 模板）与研究态路线 B（`rns.opaque_call` → CPU `flow.extern_kernel`）零改上层对拍、20 次自加 `2^{20}x` 配非零输入误差上界回归、以及已审批核原地替换为 ABI 合法但未经数值审批的新核（断言 Stage 1 命中、Kernel/Plan 失效且 Plan 数值结论降为 `Unknown`）**、**路线 B 双素数“一步除 $pq$”与“连续两次 `rescale_last`”逐系数等价、居中边界/负数、底层 $B_0$ 多素数 headroom 与非法非子集 `mod_drop` 拒编负测**、**25 步连续平方链 `scale_bits` 固定宽度不膨胀且 1-ULP 差异不误命中缓存/类型**、**`N=4, q0=41, q_top=17` 常数 1 `rescale_last → 0` 回归**、同 raw 权重多 scale 克隆编码、**两个同形不同值的动态明文入参不被误合并**、`coeff_gpu` 的 `i64` 越界回退/拒编、**三态数值分析验收（确定常数翻倍回绕 `Proven Broken` 拒编、`Enc(0)` 连续自加保守超界 `Unknown` 告警并放行、声明实槽 $T_{16}$ 判 `Proven Safe` 且 $T_3$ 不被误拒）**、合法乘法后 `~2⁸⁰` 乘积不被稳态漂移带误拒、**`32771 × (2⁴⁰+1)` 误差为 3 的编码契约样例**，以及一个**极简 host-only 有理数重缩放单测夹具**（验证新加入素数负号 $-t|D|^{-1}\bmod\tau$ 与模提升不变性，为 v1 Cheddar 锁死契约）；VM 测非连续寄存器、`in == out` 同槽、callee 半途失败零泄漏。 |
| **M1：单卡 GPU 闭环** | 严格 AOT CUBIN + 可选 `NVPTX` 生成逐元素核（**同时跑通 64-bit 与真实 `u32` 缓冲的路线 B 双素数目录**）与 M0 CPU 按素数 ID 逐 limb 一致；对含负数与舍入边界的常量强制分别跑 `offline_rns` 与 `coeff_gpu` 验收逐 limb bit-exact 一致，并验证路线 B 触发精确编码回退的大权重与 `online_gpu`（含动态入参 `external` 通路）`E_enc <= E_enc_allow` 契约；验错 SM / 错对齐 / **`u64/u32` `binding_format` 错配** / 原位部分重叠拒绝；延迟 D2H 验证同步外调不早读；**小事件池压力测试覆盖每队列 1 事件池的 `A→B→C` 跨队列交替提交（持旧 B Fence 不死锁）**、远超 256 次提交、注入提交失败与 DMA 超时验证无假成功、无早复用、无泄漏。 |
| **M2：单机多卡异步闭环** | **≥2 张真实 GPU**：强制同一密文实际走 **非对角 EVK 项非零的 Limb + Digit Hybrid KeySwitch** 跨卡归约（覆盖 64-bit 及 **`u32` 路线 B Profile，含一对双素数跨卡归属**、不同 batch 输入、非均匀 `Q_slice` / 尾部不满块 digit、非平凡 $P$、紧槽预算与判环，并**在同图内混用 `offline_rns` 与 `coeff_gpu` 按素数 ID 拼回与 M0 逐系数核对**，同时验证 `online_gpu` 跨卡取模前整数系数一致）；强制实测 `u32` 扩宽 `u64` 归约或分块 `AllGather` 路径，并**以对抗性 $m-1$ 部分和验证 8-rank 溢出决策逻辑**（双卡 CI 下如实标明仅验决策不冒充 8 卡性能）；**研究态双卡增测 4→2 素数降层 `custom_call`（覆盖空分片默认布局、重均衡布局、拒绝过期 4 素数 `placement.toml`，另附双不同输出基的逐返回值布局校验夹具）**；实测可用 NVLink/PCIe peer 路线与强制禁 peer 的 `host-staged` 路线；验单进程 NCCL 成组提交顺序、communicator 故障全组隔离与资源回收；并报告冷启动、实际 H2D 字节、每卡峰值显存与稳态耗时。 |
| **L0 扩展与打包门禁** | 干净环境分别验证 `aot-cpu` 与 `aot-cuda` 构建；验证一个**只有 host function、没有 pass** 的扩展能通过源码/预处理/`nm` 审计、打入 Wheel、在无源码无工具链环境安装并成功链接调用；通过 `tests/test_packaging.py`、`scripts/build_wheel.py --verify` 与 `manylinux` `auditwheel` 检查。 |

> **发布红线**：只有 M0、M1、M2 与 L0 打包门禁全部通过，才可发布“Hefra v0 单机多卡完备版”；CPU 回退通过不抵扣多卡验收。
