# Hefra 编译器 C++ 下沉、结构性加速与确定性多线程改写计划

**Astra-ArchPlan · 设计基线 `main@d31f30385be11675a95263148dc20c8b2efab842`**  
适用角色：获明确库级维护授权的 Library Design Agents。本文是外部施工计划，不是已落地的接口或性能报告。只做源码、构建和归档数据核查，未构建大环、未运行 GPU。下文 `F0…F4` 是**拟提交名**，不是虚构的 Git SHA。路径均相对仓库根；大括号表示有限文件集合。

## 0. 拍板建议

1. **现在开三条线：S3 快药、C1 Stage 1、S2 离线参数。** 先串行冻结公共入口，再给三人互斥写集。Step 7d 继续独占当前 Stage 2、静态核及其验收链；不在融合规则尚变化时复制一套 C++ 规则。`d31f303` 是 backlog 文档提交，前一提交 `e5827f1` 已有 7d.2 NTT-domain ModDown/RescaleLast，不能把“已有实现”当作“Phase 3 已收官”。
2. **收官后按 C2 → C3 → S1 的价值顺序、在不同文件中并行。** C2 先做等价平铺引擎，再消掉重复的物理 MLIR 物化；C3 在与 C2 约定的 typed Flow 边界上替换 Pass；S1 首先证明能复用哪些子图，默认不改 Runtime。C1/C2 的长期隔离面是独立重载并验证的 `.s1`，不是共享 Python SSA 对象。
3. **两处重要纠偏。** HVM1 已有 `CALL=14`、私有函数、局部寄存器帧和调用预算，欠缺的是编译器多函数发射、可复用的物理绑定和异步边界。`ParamPlanner` 不持有秘密、也不生成 EVK；EVK 生成属于客户端，编译器只接受经验证的内容目录。不得以提速为由移动信任边界。
4. **先少做，再移到 C++，最后并行。** 先对相同模板字面量做一次编码、对多个目标共享已验证的只读输入；再把逐 Op/逐站点循环移出 Python。批量边界按阶段计，不能换成 17 万次更薄的 nanobind 调用。预期目标见 §8；backlog 的 5× 体积缩减和 30×–50× 加速是待验证假设，不是排期承诺。

## 1. 证据、工作量和成本模型

### 1.1 分清版本、执行次数与静态记录数

|数据源|可以采用的基线|不能据此推断|
|---|---|---|
|`docs/roadmap/compiler-performance-backlog.md`|`36f30f2`，188Server，48 核、755 GiB，整网约 1,550 s + 655 s；已有原生 Pass 秒级|不是 `d31f303` 的分函数火焰图，机器总内存也不是峰值 RSS|
|`benchmarks/resnet20_native/b466-6g-c2s-results.{md,json}`，JSON `resnet20.{stage1,audit,runs,traces}`|D3，`4d9ad4d`，N=65,536，Q43/P11；Stage 1 1,550.299 s、另重载 14.056 s；首组 SM80 655.617 s、SM70 683.012 s；第二组 667.391/680.225 s|历史有并发编译；SM80 发布参数而第二目标可以只规划。不是同一轮串行端到端，也不是当前 7d 的站点数|
|`benchmarks/ckks_bootstrap/q43-c2s-6f2-results.{md,json}`，`host.D3`|单刷新 D3，Stage 1 306.803 s，CPU u32 编译 130.087 s、供钥 36.975 s；SM70/80 编译 129.605/139.723 s；357 PT、42 EVK，推理 5,384 launches|`q43_6f2.py::_stage1` 还显式重载；不能拿双站 `q43_twice`、CPU 编译或 Invoke 时间代替单站 CUDA 编译|

整网 `full.py::audit` 的 148,352 含 module、4 个函数、4 个 return；函数体计数 148,347，其中 **148,343 个非 return**。静态 KS 2,094、动态 2,740、唯一 EVK **225**（221 rot、1 relin、1 conj、2 cross）。应用 7,890 次 PT 使用、7,474 个 `rns.encode_ckks`；模板 3,740 个静态 `pt_ref`，但仅 357 份内容，含 158 份 QP。展开后 14,316 次 PT 使用，7,831 份逻辑 PT，不能按 7,831 个新 FFT 或 7,831 个物理槽计时。

首组 SM80：HDS1 v4 **177,460** sites = 1,702 初始化 + 175,758 推理；38,113 个完整描述符。HDS 11,187,610 B = 32 B 头 + 10,477,738 B 字典 + 709,840 B 调度 ID；HFR0 `.hefra` 11,913,025 B，HDS 占 93.9%。HVM1 仅 9,137 B，982 条指令中初始化 971 条，导出 11 条（一次 upload、一次 `hal.dispatch_range_async`、一次 download 等）。**不要把 177k launches 当成 177k VM 指令、177k 独立 kernel 或 177k 次 Python→Runtime 调用。**

设备参数 333 槽（108 slab + 225 EVK），PT 6,712,197,120 B、EVK 7,143,948,288 B；arena 1,574,699,008 B、workspace 28,311,552 B、persistent 402,329,072 B。16 GiB 是该试验的参数预算，不是编译期 RSS 或整卡总限。未打包的等效 u32 NTT PT 内容去重前后 67,623,714,816 / 19,113,705,472 B，实际是 `coeff` + slab，参数文件在包外。

### 1.2 Stage 1：真实调用链与优先级

以下简写 `S1py=python-core/stage1/`、`S2py=python-core/stage2/`，与轨道编号无关。优先级是静态判断，**没有**把总秒数按猜测分配给函数。

|顺序与入口|反复进行的工作、对象和可观测量|责任|
|---|---|---|
|`S1py/native.py::compile_stage1` → `_native_plan.py::fhe_expand_and_inline`, `_Expand.visit/poly`, `_Plan.function/visit/get/align`, `fhe_level_and_scale_plan`|trace、raw 内容表、非线性展开、SSA 重建、显式/自动 rescale、level/scale 对齐。`_ops`、uses、values、typed port 字典和 `ir.Operation.create` 同时存在；`_select_plan` 对 context/候选/region 做整图试算，bootstrap 目标搜索最多 128 轮，失败需丢弃整轮|C1/S3|
|`_native_bootstrap_plan.py::BootstrapPlan.freeze/materialize`, `input_origins`, `_native_s2c_first.py::S2CFirst.build`, `_native_c2s_plan.py::propose/implement`|生成/解析冻结 bytecode，按 SSA 计算字符串及摘要，重放理想表达式、schedule、keys、输入来源和 Witness。18 站不代表 18 个不同分解；`literals`、模块快照与候选副本比小元数据昂贵。外部候选只能见隔离副本|C1|
|`_native_analysis.py::verify_fhe_crypto_contract → _hard_gate → _walk`|先运行 `hefra-verify-fhe-crypto-contract`，再用 Python `_type`、`_closed_rescale_pair`、`Fraction`、`_slot_binary`、`capacity`、recipe anchors 重放。带 trial 的成功 D3 在 `_select_plan` 有一次静默验证，最终未命中再验证一次；`plan_keyswitches` 还在选择、验证、转换前重放。`_walk` 已按 remaining 释放向量，不能声称每个 Op 常驻全槽|C1|
|`native.py::convert_fhe_to_rns` → `_native_keyswitch_plan.py::annotate` → `hefra-convert-fhe-to-rns` → `_native_templates.py::finish_templates` → `_native_bootstrap.py::BootstrapSite.inline`|转换框架和 `src/Transforms/FheToRns/KeySwitch.cpp` 已原生；Python 逐站转换、切段、移 Op、替换 uses、接 SSE，插 C2S 调用。`_native_s2c_first.bind_constants` 每站处理普通 PT；`Region.persist → _native_c2s.bind_qp` 按唯一私有定义处理 QP|C1/S2|
|`_native_artifact.py::serialize_stage1_artifact/_scan/verify_rns_artifact`, `_native_keyswitch_verify.py::verify_keyswitches/_primitive`|`_scan` 先跑 `hefra-verify-rns-artifact`，再收集 ports/digits/roles/dependencies、逐引用校验；重载时独立重建 Bootstrap/KS/Region 对应关系。序列化前推导一次、写后新 Context 重载一次，Stage 2 再独立重载；启用缓存的 `_publish` 可能再验。`_scan.port` **已按类型去重**，`finish_templates` 末也有原生 Gate 1B|C1|

**高价值结构项**：普通模板 PT `199×18=3,582` 次绑定，对同内容只需 199 份编码；另有 158 份独立 QP，不能再乘 18。按历史普通 PT u32 合计 `2,793,668,608−2,187,067,392=606,601,216 B`，若每站以相同 u64 表示经过 `bind_constants → ContentStore.put`，共约 **20.34 GiB** 的普通输出，按唯一内容只需 1.13 GiB，差约 19.21 GiB 的编码输出/临时写哈希工作量。`put` 先写临时文件、校验、fsync，后检查目标存在，文件最终去重不等于生成去重。不是磁盘实际写入量或 RSS；须实测每种来源（复标量 `_constant` 与向量 `WideEncoder` 分开）。

### 1.3 Stage 2：两套 Stream/HAL，不止一个 pack

|真实顺序|热点和约束|责任|
|---|---|---|
|`S2py/native.py::compile_stage2` → `verify_stage1_artifact` → `_native_c2s.expand_c2s` → `lower_planned`/外部绑定|即使传 `VerifiedNativeArtifact` 也从目录重开；D3 `_clone` 为每次调用重建整段含 PT/EVK refs，删除私有函数；`cse_boundary` 标记/复验闭合。`_native_mlir._host` 只允许一个 host + `flow.executable`。当前 QP 要求单设备|S1/C1|
|`ParamPlanner.stage_qp_plaintexts` → `simplify_rns` → `requirements`/EVK 目录 → `cancel_inverse_pairs` → `materialize_passthrough` → `contract_multiply_add_rns` → `outline_ntt_crt` → `outline_mac_trees` → `hefra-flow-fuse-pointwise`|`_fold_zeros` 调 `encodes_zero → _constant`，因此**编码可能早在融合前**。目录回调在化简之后调用一次。多轮 Python use-def 遍历、检查 affinity、构造 typed executable；不能按文件名猜顺序|S2/C3|
|`_native_stream.to_stream/_sites/_pt_readers` → `_native_schedule.pack` → `_native_hal.to_hal` → `_native_vm._resolve`|starts/ends/sizes、aliases、readers、entries、几何、参数和多层 tuple/dict；建逻辑 Stream SSA，再建含 subspan/CB/fence 的 HAL SSA，再解析回表。每个普通逻辑 dispatch 至少有 `execute + dispatch + create + dispatch + finalize + execute` 六次构造，尚未算常量、views、block、属性|C2|
|`native._cuda_bundle` → `_native_multigpu.parameter_uses/bind_parameters/plan_rank_sites` 或 `_native_cuda_kernels.plan_cuda_sites`|单 GPU 异步也走 rank planner；投影 EVK、`ParamPlanner.finalize_cuda`、分 slab、物理槽重绑、`_Planner.site/primitive/flow/ntt/crt_rows/key_switch/ntt_crt` 展开，建 Mod/twiddle/pair 表与 init。`_native_residency.auto_slots` 已做热度、模式与二分，不是朴素全图重算|C2/S2|
|`_native_async_schedule.schedule` → `_order/_transfer_edges/_minimal_waits/_prefetch` → `_native_async_stream.scheduled_stream/_execute` → `_native_async_hal.lower_schedule/_resolve` → `native._link_async_schedule`|物理 Task、FIFO/通信/版本边、批次、slot/fence 校验；`_execute` 又为每个推理 kernel 建一个 `stream.cmd_dispatch`，HAL 重新扫描后摘要为 range。`_minimal_waits` 已用活跃 lane 时钟而非全传递闭包|C2|
|`_native_vm.build_vm`、`_native_emit.emit_vm/_emit_function/_cuda_tables/emit_cuda_bundle`、`_hds.encode_static`、`_native.ffi.serialize_sections`|活跃寄存器、HIM1/HVM1、HCK1、HDS1、HCG1、PARAM_INDEX、PLAN_META 与 HFR0；末层已有 Runtime 序列化。`params.publish()` 再发布文件。CPU 单独走 `to_vm → compile_elf → emit_bundle`|C2/S1|

### 1.4 跨 nanobind 次数：可复算的静态计数，不是假装采样

`python-core/mlir.py` 直接绑定 `_registration.inspect_type/inspect_attr`；`src/Bindings/RegistrationCAPI.cpp::hefraInspectType/Attr` 返回 Context 所有的属性，`PythonRegistration.cpp::inspectValue` 递归生成 Python dict/list 和标量。**一次 inspect 不等于每个字段一次 Python→C++ 往返**；反之 MLIR Python 的 `.name/.type/.operands/.uses`、序列迭代、创建、属性转换也是跨界，不会被只统计 inspect 的计数器捕获。

|计量模型|历史图代入 `d31f303` 路径的估计|边界|
|---|---|---|
|`_scan.functions` + 主循环，每非 return Op 仅计 location、operands、name、results 更新、name 去前缀、attributes、再次判 name、operands/results 两次取序列这 9 个显式属性读取|`148,343×9=1,335,087` 个属性访问点/遍；冷编译→一次 Stage 2 三遍约 **400.5 万**|源码访问次数，不计元素枚举、结果 `.type`、分支和额外 KS 重放；不是精确 C ABI 调用数。分开报 `inspect_type`：`_scan.port` 主要随不同类型数 U，而 `_hard_gate._type` 对非 tensor 结果近似按结果数 F 重复|
|D3 `audit.regions.definitions[*].ops` 扣除 `func.return` 为 289/535/535|18×1,359 = **24,462 次 `_clone` 的 `_op` 创建**；主块非 return 预计 `148343−1359−54+24462=171392`，在 CSE 前|调用实例数 54，不是 54 个整 Bootstrap。每次 `_op` 还查注册；marker 写入/移除各约 24,462 次|
|逻辑 dispatch 数 L；物理推理 kernel 数 P|普通逻辑路径约 `6L` 次 Operation 创建；历史异步 P=175,758，仅物理 `_execute` 就有 P 次创建和 P 次注册查询，`_command_buffer` 再扫 P 条；7 个几何参数共 **1,230,306** 次 Python scalar 查询|L 必须插桩，不能令 L=P；scalar 有常量缓存，查询次数不是常量构造次数。`_Planner`/`_hds` 大量工作纯 Python，不计入 nanobind|
|按绑定 B、任务边 E 分解|`_command_buffer` 每绑定检查外层 type 与字符串；HDS 编码每站一个头、每绑定一条 48 B record，字典命中前仍需构造完整记录|按 `ΣB`、`ΣE` 记录；区分 ctypes Runtime、nanobind 和 Python 内循环|

**只计自有 `inspect_*` 入口时的校准点**：`_native_s2c_first.bind_constants` 每个普通 PT 参数有一次 `info(arg.type)`，上述 D3 模型为 3,582 次；`_native_analysis._hard_gate` 每遍对每个非 tensor 参数/结果调用一次 `_type → info`，额外计闭合检查等分支，不能用 148k RNS Op 替代早期 FHE 结果数。Stage 2 `_constant` 在查 `_encodes` **之前**调用 `inspect_type`，所以若 7,474 个 encode 均经历一次 `encodes_zero` 和一次活跃 `encode`，仅此两处就有 14,948 次，实际按化简前后两次存活数计；每次 `external` 另一次。`_affinity` 找到有效放置时每次一次 `inspect_attr`，按匹配尝试次数而非最终融合数计。以上不是总量，也不是命中优化后的实测。

**内存数量级**：本地 64 位 CPython 3.14.10 用等字段空壳 `sys.getsizeof` 得带 slots 的 11 字段 Launch 120 B、5 字段 Task 72 B、空 dict 64 B、四元组 80 B、空 set 216 B。假设每 Launch 4 个绑定、2 常量，且 grid/block/bindings/access/aligns/constants 和绑定元组各自独立，浅层约 888 B/站，177,460 站约 150 MiB；Task 带空字典和两个一元组约 248 B/个，约 42 MiB。共享 tuple 会降低、整数/字符串/字典扩容、MLIR 原生分配和 wrapper 会提高；非真实峰值。C2 以 64 B site 头 + 4×32 B Span 预算，同口径约 32.5 MiB，另算常量、边与索引，要求 `sizeof`/计数实核。

N=65,536 时每个非均匀槽上下界 `2×32,768×8=512 KiB`，100 个同时活跃约 50 MiB，不能乘全图 Op。`_native_params._encodes/_payloads/_sources` 可共同持有 7,474 份 i64 系数的 **3,737 MiB** 有效载荷（多张表可能指向同一 bytes），到 `finalize_cuda` 末才清空；已有 32 MiB spool 判定主要管**最终 mount**，不是编码阶段的上限。64 MiB slab 的 `bytearray → bytes` 还可能瞬时双份。QP 源约 4,171.5 MiB u64，现有 `consume_qp_plaintexts` 是流式，不能再整库读入。

### 1.5 P0 量测合同（实施时先做）

- 固定提交、LLVM profile、扩展、Python/CPU、亲和性、可用内存、文件系统、target TOML、编译器/汇编器、输入与输出摘要。先对 `d31f303` 的 Python 原路径、再对 Step 7d 冻结点的 Python 原路径各留一份，不用 6g 的旧性能验收新策略。`benchmarks/resnet20_native/{full,run_full}.py`、`benchmarks/ckks_bootstrap/q43_6f2.py` 为夹具来源。
- 分进程分段记单调墙钟和 CPU：trace、每个 trial、Gate 1A、模板 build/replay、普通/QP 编码与写入、转换、Gate 1B 各遍、reload、化简/各融合、逻辑 pack/Stream/HAL、EVK 投影、slab、rank 展开、异步 DAG/物理 IR、VM/HDS、工具链、publish。嵌套计时输出 self 和 inclusive，禁止相加重复。另记 provision、审计、打包、传输、Session，不并入编译。
- 诊断构建按阶段统计 inspect 请求/命中/唯一句柄/返回字段、`_op` 与 `Operation.create`、Op/Value/use 访问代理计数、模板重放、encoded/hash/read/write bytes、live vectors、free-list 步数、L/P/B/E、fence 高水位。绑定入口计数在绑定前安装或在 C++ 入口计，不对已经 `from ..mlir import …` 的模块事后猴补；MLIR 上游访问用采样/小图精确代理校准，不把代理数冒充总调用数。计数开关仅诊断，禁入产物。
- 独立进程 `/usr/bin/time -v`/`VmHWM` 记单进程峰值；进程树按同一时刻采样 RSS、PSS，另在独立 cgroup v2 记 `memory.peak` 与 `memory.stat` 的 anon/file，区分页缓存与 RSS。`tracemalloc` 仅解释 Python 分配，另跑，不能代替主机峰值。不能把子进程峰值简单相加。

## 2. 公共底座和跨语言边界（F0/F2 冻结）

### 2.1 沿用现有构建，不增加第二套 MLIR

`CMakeLists.txt` 显式列出 `hefraCompiler STATIC`，PIC、C++17、`HEFRA_MLIR_TARGETS + LLVMSupport`，随 LLVM 关闭 RTTI。顶层以 `HEFRA_ENABLE_CUDA=OFF` 纳入 `runtime`；只有 `aot-cuda` 加 `src/Codegen/NVPTX/*` 和 NVPTX 依赖。`cmake/PythonBindings.cmake` 中 `_hefraRegistration` 来自 `HefraPythonRegistration`，`HefraPythonCAPI` 编入 `RegistrationCAPI.cpp`，链接 `hefraCompiler` 和唯一 `hefra_runtime`。`runtime/CMakeLists.txt` 已有 C++17、`Threads::Threads`、`-ffp-contract=off`，**不代表** `hefraCompiler` 的数值源文件自动继承该选项。

- F0 在根目标上接 `src/Compiler/{Common,Stage1,Offline}/Sources.cmake`；F2 再接 `src/Compiler/{Physical,Subprogram}/Sources.cmake` 和 `src/Transforms/Stage2/Sources.cmake`。每个 fragment 只对现有目标 `target_sources(hefraCompiler PRIVATE …)`，相对本文件用 `CMAKE_CURRENT_LIST_DIR`，显式清单，不扫描仓库；每轨只有自己的清单可改。额外上游 MLIR target 要在 `hefra_add_python_bindings()` 计算上游依赖**之前**冻结。需要线程时显式 `find_package(Threads REQUIRED)`；仅离线适配源私有可见 Runtime 头，不把 LLVM 引进独立 Runtime。
- 继续使用单个 `NB_MODULE(_hefraRegistration, …)`。`src/Bindings/PythonRegistration.cpp` 只做 Python 校验、借用保活、GIL 和结果包装；在 `HefraPythonCAPI` 增 `src/Bindings/CompilerCAPI.{h,cpp}`，沿用 `RegistrationCAPI.h` 的 `MLIR_CAPI_EXPORTED extern "C"`、`MlirModule`、`MlirStringRef`/回调模式。若新增绑定端源，加入 `declare_mlir_python_extension(... SOURCES …)`；不把实现重复链接进两个 DSO。C++ 内部用 `llvm::Expected/Error` 或 `LogicalResult`，不得跨 DSO 传 STL、C++ 异常或让调用方 delete 对方内存；确须捕获异常的 TU 仿 `HwQueryCAPI.cpp` 局部开例外，不能全局打开 RTTI/异常。
- Python 继续管 DSL、策略/候选与自定义回调、Target TOML、`FusionPolicy`、CLI、目录授权与发布、benchmark 驱动。Python `compile_stage1/2` 的参数、异常族、research opt-in、缓存语义不改。选择 `python|shadow|native` 仅供内部试验，F0 默认 python；未支持组合在进入新路径**前**整段分流，校验失败、数值拒绝、损坏输入不得降级成成功。shadow 输入独立副本、独立输出目录，不重复执行外部回调或供钥。

### 2.2 拟冻结的接口（内部 ABI v1，不是 Wheel 公共 API）

|入口|输入 → 输出与生命周期|
|---|---|
|`_registration._s1_run_v1(phase, module, control, sources, limits)`|`phase ∈ {plan, analyze, expand, derive, replay}`；`ir.Module` + 已校验的版本化控制字节 + 只读 source 表（区分 inline/file/生成物）→ `report_bytes, optional_module_bytecode, requests`。只读相位不改图；改写在独占 clone 完成，成功才换根。不让已擦除 Op 的 Python wrapper 留在外面|
|`_registration._offline_run_v1(tasks, inputs, outputs, limits)`|按 ordinal 的定长 task + 变长 basis/scale/布局池，输入为不可变 buffer 或借用的只读文件描述符/范围，输出为预建私有临时文件或限额内结果；返回按 ordinal 的状态、长度、SHA-256、统计。不返回整库 bytes，不接收密钥或任意 Python 回调|
|`_registration._physical_begin_v1(flow, control, params, limits)` / `_physical_finish_v1(handle, images, mounts)`|F2。已验证 Flow + target/策略/外部契约 + 逻辑参数视图 → 私有计划句柄、批量参数/代码请求；用 `finish` 绑定已审计 image、最终 mounts → sections/报告/可选 dump。若需要中间 slab 规划，冻结一次 `_physical_bind_v1(handle, layouts)`，禁止每站回调。句柄在 CAPI 创建与释放，不保存 Python 借用指针；深拷控制和表，所需 IR 独占克隆或保持 owner 到 close，异常也 close|
|C3 `passmanager.PassManager.parse('builtin.module(…)').run(module.operation)`|不加逐 Pattern 绑定。配置走已验证的 Pass Option、受控临时分析表；统计通过批次报告或 Pass instrumentation 取回。仅在独占图上改写，清除临时数据，不污染 `.s1`|
|C++ 私有 CAPI 形状|`HefraCompilerRunV1(request*, result**) → status`、`HefraCompilerResultViewV1`、`HefraCompilerReleaseV1`；请求有 `abi_version, struct_size, phase, flags, module, control, buffers/count, jobs, memory_bytes`，句柄不暴露裸地址给 Python。新增阶段走同一适配层。完整字段、enum 值、长度上限、借用规则与负例在 F0/F2 对应头中一起冻结|

控制表小数据复用 `python-core/cache.py::canonical_json`，`scale_bits` 保持既有 binary64 位串、整数不经 double，必须保留字段类型/未知字段检查。大表使用带版本、count、offset、长度的连续 POD 视图，跨持久边界明定 LE，检查乘加溢出、区间、重复 ordinal、尾字节；不把 C++ struct padding 写盘。不传百万个 Python 元组。诊断按 `(phase, trial, function, op, port, code)` 保留首因，映射为原 `Stage1Error`、`PlanningUnsat`、`NumericWarning`、Stage 2 `ValueError` 等；只有明确 UNSAT 可试下一候选。

## 3. 第一波：立即与 Step 7d 并行

### 3.1 S3：不改 Stage 2 主线就能做的快药

**S3a 句柄缓存。** 在 `python-core/mlir.py` 保留原绑定 `_inspect_*_raw`，新增内部编译作用域；F0 在 Stage 1 入口挂 scope，Stage 2 入口等 F2。以作用域所持 Context + 原生 Type/Attribute 等价的强引用 wrapper 为 key（验证同 Context 不同 wrapper 相等），分 type/attr，不能用 `id(pyobj)`、字符串或脱离 Context 的裸地址。正/负结果可缓存，仅限不可变的受支持类型，拒绝 mutable/resource 属性和超大数组；建议起步 4,096/8,192 项、合计 32 MiB，可配置降到 0。作用域 `finally` 清空，线程/异步任务隔离；跨 Context、嵌套调用、异常、Context 释放均测试。

`inspectValue` 返回可变嵌套字典/列表。**公共调用不能共享可变结果**：公共出口保持原形状、每次独立副本；内部已审计只读消费者可借用私有快照，不能把 tuple 偷换成要求 list 的字段。复制成本过高则不缓存该类；先接 `S1py/_native_mlir.py::info/unpack`，后接 `_native_stream._info` 等。分别报告原生命中率、`inspectValue` 实际构造数和总耗时；已有 `_scan.port` 局部缓存保留。禁止进程级无限 `lru_cache` 钉住旧 Context。

**S3b 消除重复扫描，先做不冲突部分。**

|位置|当前最坏代价|等价改法与门禁|
|---|---|---|
|`S1py/_native_bootstrap_plan.BootstrapBindings.resolve`，`_native_keyswitch_plan.KeySwitchBindings.annotate`|每次 resolve `next` 扫 plans；每个 scope 过滤完整 sites，约 `O(R²+R·K)`|构造一次 `symbol→plan` 与 `scope→按原次序的普通 site 索引`，只计无 contract 且非 cross；拒绝重复 symbol；`replace/renumber` 新实例重建，不进 dataclass 比较、manifest 或摘要。C1 调用，S3 独占这两个 Python 文件|
|`S1py/_native_plan._Plan.function`|反向每条候选线性边枚举每个操作数的全部 uses，高扇出最坏 `Σdeg²`|C1 按 S3 固定算法落在自己文件：预建每值未同意 consumer 数，`rescales` 首次增加某结果才更新其定义的入边；计重复 operand、显式 rescale、return；反向只走一遍，不擅自变成新 fixed point。高扇出、分支与残差图对拍|
|`S2py/_native_stream.to_stream:232`，`_native_hal.kernel:86`|每个 `flow.dispatch` 重新建 `ir.SymbolTable(flow.operation)`；HAL `_resolve` 已按 ordinal 缓存，但新 ordinal 仍重建 HAL 顶层表。MLIR `SymbolTable` 构造扫描当前符号域，最坏 `O(D·S+K²)`|**等 F2**，C2 在只读阶段一次建表，按 `(symbol,entry)` 查；模块发生增删则重建。继续验证每次 launch/ref，一次建表不是跳校验。`_native_mac/_native_ntt_crt` 已有局部 symbols 模式|
|`_native_schedule.pack`，`_native_cuda_kernels.slot_schedule`|反复 `sorted(free)`、合并、线性 first-fit；淘汰时 `min` 扫 resident，约 `O(misses·slots)`|**等 F2**，C2 执行 §4.1。LRU 保留 `touched` 同值时原 resident 插入次序，先钉住全 read set；没有驱逐时无须付维护成本|

`_native_c2s_plan._linear` 的 `pts.index`、`_native_c2s_verify.validate.summands` 的递归列表相加可用索引/反向栈，但 32/63 项受限，低于全图扫描。不得把 `_verify_bootstrap` 已推进的 `end` 游标或 `_minimal_waits` 小入度检查误判为全图平方。

**S3c 跨轮复用，不重写已有 CAS。**

- `compile_stage1(cache_dir=…)` 已有 `StatIndex`、`ContentStore`、`stage1_key`、原子 rename、`_check_cached`、硬链接 payload + 复制控制 + 重验；**命中查找在 `_select_plan` 和 extra passes 之后**。当前立刻可做的是在评审驱动中一次生成不可变 `.s1`，按已批准的 root digest 直接交给多个 Stage 2 重开。受控预索引 `request_sha → {final_stage1_key,root_digest}` 只对确定性已登记 producer 生效：绑定规范化源、raw 完整摘要/形状与 inline 性质、输入界、context 候选顺序、profile、recipe/contract、host、passes/options 与候选实现、storage、research/版本、构建/扩展/编码器指纹。任意 Python candidate、未给稳定实现 ID 的回调、动态路径、一处字段缺失均走原计划或只允许显式 pin 的已验证 `.s1`；不把 `repr()` 当实现标识。
- `native._native_identity` 哈希注册模块、CAPI DSO 和扩展；还要覆盖 Python 语义版本及被用到的 encoder Runtime 身份。C2 修改同一 CAPI 可能使旧 build key 整体失效，先接受保守 miss，不屏蔽 build ID。旧 `.s1` 作为明确输入与“检测到同一源码的缓存命中”是两种语义。读取时独立 Gate 1B、核对 key/根/授权及 QP store，`stage1_root_digest` 不是所有 blob 已被逐字节读取的证明；外来缓存导入须全量核验。跨设备不能假设 `link` 成功，先在目标文件系统验证后再发布。
- `S2py/native._static_cuda` **已缓存**：`cache_dir` 或 XDG 下 `hefra/cuda-kernels`，键含 nvcc/可选 ptxas 路径和版本、参数、`.cu/.meta.json`、部分头与 `rns_u32.h`，命中校验 SHA 并重新 audit。现在固定同一 `cache_dir`、工具链和 SDK，拆分冷/热命中；F2 后才由集成人补齐传递 include、工具二进制/汇编器身份、影响编译的环境、SM/u32 位宽与审计版本。命中当前仍需查工具版本，不承诺无工具即可编译。
- `python-core/mlir.py::compile_flow_pointwise_cubin` 每次写 PTX 调 ptxas，S3 可单独补 **生成 PTX → CUBIN** 缓存：精确 PTX、按序签名、SM、word width、flags、profile、汇编器指纹为键，复用 `kernel_key` 能表达的字段；命中核验字节和 `_audit_cuda_image`。要省 PTX 生成，另建以已验证 Flow 规范表示、entry 顺序及 codegen build 为键的二级索引。两类 CUBIN 分命名空间。原子 no-replace + 同 key 单飞，检测损坏拒绝/隔离，不信任远端可执行文件；无来源授权不得仅凭自报 SHA 使用。
- `~/hefra-eval-cache` 仅评审机示例配置，不能硬编码进 Wheel。快药验收：重复目标不重编静态/相同 PTX，改变任一语义字段必 miss；显式热 `.s1` 不再试算。双目标评审 `<600 s` 是包含后续 C2/S2 的端到端挑战值，S3 单独只考核消掉的工作量及实际秒数。

### 3.2 C1：Stage 1 分析、模板及 Gate 1A/1B

**C1.1 先读后写。** 新 `src/Compiler/Stage1/{GraphIndex,Numeric,Analyze,Gate1A}.cpp`。按函数块顺序赋 `ValueId=(funcOrdinal,arg/resultOrdinal)`，以 `DenseMap<Value,Id>` 只作查询，`SmallVector`/连续数组保存 typed FHE/RNS port、producer、operand 范围、使用次数、basis ID 与 level 反查。直接用 ODS 类型/属性、`Value::getUses()`、`hasOneUse`，不在循环中 print/parse。原 `src/Transforms/VerifyFheCryptoContract.cpp` 仍先跑；移入 `_hard_gate/_walk` 的 Python 增量语义，而非再造 ODS。`analyze` 仅返回结论、首诊断、pending、有序端点和必要摘要；兼容低层 `Analysis.bounds` 的调试/基准调用允许按需批量回填，默认编译不回传全图 dict。

- **标量与向量必须分两套规则。** `_round` 先精确有理数，取最近 binary64，再仅在结果在界内时向目标方向 `nextafter`。用 LLVM `APInt`/`APSInt` 自适应扩宽的精确分子分母、整数商余与 ties-to-even 实现所需子集，`APFloat` 辅助二进制位处理；不能直接 `double(n)/double(d)`，也不能将 `Fraction` 换成 `long double`。保留 `_close` 精确容差、`rn64_div_ints`、既有逐步 RN64 计算顺序、`N/(2·scale)` 和 capacity 的严格比较。初期小环 `_small_coeffs` 等未覆盖项整相位走 oracle，禁止放宽边界。
- 向量照 `_vec_mul_outward/_vec_add_outward`：乘以真实零才跳过外移，非零下溢到零仍外移；加法零/精确抵消例外；平方跨零、四角、负数、广播、短字面量补零、rotate 方向、模长单边界、`ldexp`、溢出转 unbounded 且保留确定性 wrap 见证。禁 fast-math、FMA 收缩、FTZ/DAZ；测试次正规、±0、半 ULP、无穷边界。复用有上限的向量池，按最后 use（含 return）释放，标量不扩成全槽；不得把文件输入假装成已知 inline 值。独立记录 ideal、error、conditional、pending；未认证 Bootstrap、variable KS、SSE 不能因性能迁移从 `Unknown` 变 `Verified`。
- **封闭双删是漂移豁免，不是删除两条指令。** 只在第一 `rescale_next` 未满足 `_steady` 时检查 `mul/square(CT2→CT3) → relin(CT2) → mul_plain(encode(全槽精确 f64 +1)) → rs1 → rs2`；检查链内必要值单 use、输入稳态、keyset/context、真实 raw 内容与全槽长度、两个连续删末素数的 basis 及第二结果实际 level。第二商仍须稳态，旁路、重复使用、非单位、双素数跳跃均拒绝。历史整网 57 对作见证，不硬编码次数。

**C1.2 规划和模板。** `src/Compiler/Stage1/{Plan,Template,SwitchPlan}.cpp` 对应 `_Expand/_Plan`、`BootstrapPlan.freeze/materialize`、`BootstrapSite.inline`、`finish_templates`、`_native_keyswitch_plan`。先实现固定 profile 和 D3，按候选原顺序串行 commit；每 trial 保留独立 Module、raw 增量和暂存引用，失败不污染下一轮。`_select_plan`、recipe registry、外部策略/回调仍由 Python 串行编排。已有 `hefra-bootstrap-*`、`hefra-ks-*` 在 `src/Transforms/Passes.cpp` 操作隔离 proposal/problem，不给扩展写原图权限。

- 以 `(context_id, profile, 实际端口/scale_bits, keyset, target, lift, strategy/recipe/build, region+witness, KS 方案)` 建**纯模板**缓存；仅复用核实过的不可变字面量、解析骨架和不依赖 site 的分析。`site_id`、输入 DAG digest、scope、KS source ID、授权和候选回调次数不可复用。先支持固定内建；扩展若不能证明纯性，不跳其 match/witness/implement。保持 `propose` 在外图规划之后、`implement` 在首次 Gate 1A 之后、最终 Gate 1A 再核全表。
- 用 `IRMapping`、`OpBuilder`、类型化 Op 批量 clone/replace；保持 SSA 顺序、位置清洗、原 CT 主编号、`inner_sites` 与私有定义静态序。保留 `hefra-convert-fhe-to-rns` → 现有 FheToRns 原生 lowering，保留 SSE cross、`detach` 与 caller 的真实双分量 rescale、三私有定义和直接调用。字面量经 S2 批量任务返回 `(ordinal,length,digest,handle)` 再串行绑定 `rns.pt_ref`，不是 worker 写 MLIR。低层 `convert_fhe_to_rns`、Route A/B、自定义 transfer、planned v2 暂留兼容分支，覆盖后逐个开关。

**C1.3 独立 Gate 1B。** `src/Compiler/Stage1/{ArtifactScan,BootstrapReplay,SwitchReplay,RegionReplay}.cpp`。`VerifyRnsArtifact.cpp` 已区分 `Converted` 与 `Portable`；不把转换后验当 portable，也不让不知磁盘 manifest 的 Pass 宣称已完成整个 Gate。Python 保留 `_control/_json/_check_metadata/_check_files`、路径/存储授权、canonical JSON 与发布；`derive` 从图重建 manifest 所需表，`replay` 在**新 Context 从磁盘重读**的图上独立比对，不直接信任 planner 的证据。

- 按函数重置 SSA 活集，验证模块属性白名单、入口、私有定义顺序、位置、typed port、ordered Q/P、scale 位、CT 分量身份、PT/raw 元数据、opaque 依赖和 conditional proof；保留 `_verify_bootstrap` 的真实两条 lift、S2C 前后段闭合、`_rescale_pairs`、实投影、SSE `verify_lifts`、`CheckedDefinitions.add/verify_chain`。由已核对的实际 SSA 边界输出**内存侧** `VerifiedSlice` 供 S1，不写入 `.s1`，不接受磁盘自报 offset。
- `SwitchReplay` 逐条重算 requirement/方案绑定、原始 digit ID、同源高分量、residual、scope、方向/密钥、inner 次序、contract port、compact 覆盖、私有 Witness 锚点及敏感 Op 独占；不能用同型或相同计数代替同源。校验器与生成器可共享 schema 和纯算术，不共享“匹配成功”结果。保留 `verify_qp_store` 的 payload 验证。
- 交付顺序：分析只读 shadow → Gate 1B 只读 shadow → 模板改写与规划 → D3/通用分支逐一切换。每阶段 `module.operation.verify()`，重新从字节进入 Gate，比较端点位、异常类、诊断位置、输入/返回、计划和摘要。最小用例见 §8。

### 3.3 S2：先去重、再批量编码；EVK 留在客户端

**职责清单。** `S1py/_native_s2c_first.bind_constants`、`_native_c2s.bind_qp` 通过 `_native_wide_encoding.WideEncoder` 调 `runtime/src/rns_cpu.cpp` 的 `hefra_rns_create/cpu/destroy`；已有锁与 plan LRU。`S2py/_native_params.ParamPlanner` 负责 `_constant/encodes_zero/encode/external/stage_qp_plaintexts/finalize_cuda/publish`。`_CoeffEncoder` 大目录已用 CPU `ONLINE_ENCODE` 取 i64 系数；其余路径经 `_native_kernels` 导入 `_native_math.encode_constant → _native_encoding._encode_binary64 + _native_ntt.ntt`。**不是所有 FFT 都还在 Python。**

1. **S2.1（现在）** 新 `src/Compiler/Offline/{Batch,Encode,Spool,Slab}.cpp`、`python-core/_native/offline.py`、`S1py/_native_offline.py`。先从已校验字面量建按原顺序的 task 表，相同语义 key 单飞；worker 仅访问私有缓冲和只读输入，原生 per-worker RNS context/有界 plan LRU，避免共享带锁的 `WideEncoder`、`_CoeffEncoder.slots/ntt/coeff`。针对标量 `_constant` 的专用精确路径与复数向量分路。N=64/512、u32/u64、Q-only/QP 独立对拍，保留 `_encode_qp` 的 `COEFF_TO_NTT` 重放、原 literal 根与有序 payload 根；缓存不能免除授权校验。
2. **S2.2（F2 后接入）** 预收集化简阶段实际访问的 encode，按原 route/slot 容量做 `raw/coeff/pt/auto` 选择，按批返回 zero digest 位图供 `_fold_zeros`；只为仍活的参数按第一次语义使用分配 ordinal。`raw` 不提前读/补零，`coeff` 必须 fit signed i64；`pt` 现允许超 i64 的精确系数，不能统一塞进 i64 Runtime。能证明等价的走原生，其他在原 Python 精确分支处理直至所需整数路径移植；认证失败、非 canonical 残数、溢出等不能当普通 miss。`stage_qp_plaintexts` 保持一次快照、逐行检查 `< q` 再缩窄，禁止“取模修复”。
3. **S2.3 布局和流式发布。** 逻辑 identity 仍用 `_native_wire.parameter_identity`，不把 digest 相同但 descriptor 不同的参数当成一个 typed port。先串行决定 first-use、rank 切片、64 B 对齐、`min(64 MiB,slot_bytes)` slab、别名和零填充；按 slab 独立写私有文件、顺序 SHA-256，再按 ordinal 归并。编码后即 spool，以路径/受控 fd + 摘要替代 `_encodes` 长期持有 bytes；纯规划模式也校验长度与摘要，不强制持久发布。EVK 不装进 PT slab；`project_evk` 保留 `[stored digit][stored Q||P limb][b,a][N]`、每 rank 活跃坐标、原 digit 顺序、source 文件身份与 slot 长度区别。
4. **持久缓存。** 复用 `cache.py::{coeff_key,pt_key,ContentStore,StatIndex}`，不另建数据库。i64 coeff key 绑定 raw SHA、dtype/shape、context/N、slot_map、scale_bits、编码约定/版本；basis 无关仅在该路径成立。PT key 再加有序 prime ID、实际上下文、domain、格式、布局；复数、宽整数、QP 成立条件不同，另设版本化来源 key，加入 Q/P、recipe、预旋转、literal digest、认证与 Replay 版本，禁止伪造 i64 `coeff_key`。slab key 绑定有序 item digest+offset/length、分片、rank、padding、宽度和版本。**派生 key → 长度/内容 SHA → 不可变 blob**，最终 wire 仍用内容 SHA；索引更新在 blob 校验、fsync、原子发布之后。命中核长和 SHA，`ContentStore.validate` 只查路径类型/长度，不是哈希。仅可信本地来源可走现有 stat 快路；与远端交换时重新校验全部内容与授权。按 key 互斥、失败回收、并发不同内容拒绝、GC 不删活动租约。
5. **EVK 是独立客户端子项目。** `benchmarks/_ckks_client.py::CkksClient.provision_evks` 已按 `_keys` 去重/校验，索引和 `_valid_file` 验长验 SHA、临时发布、spawn 进程池（未显式指定时上限 16）；历史整网 8 workers 约 48–49 s。先复用、计时，不把这 49 s 从 655 s 中扣掉。若供钥自耗仍显著，另做**客户端可选 C++ 批后端**，一个逻辑 key 一个任务，调用已授权客户端现有等价实现，按原 `_evk_chunks` 顺序流式出文件并校验 expected digest；独立任务状态、无共享可变随机流。固定公开测试夹具逐 key 对拍 v0、compact、cross；生产使用外部客户端提供的不可变目录，不为重现性固定生产随机性。没有经批准且可等价复用的 C++ 客户端时保留现有进程池，将“原生供钥”单列未完成，不能伪称只并行 SHA 就是生成并行。
6. 供钥的派生索引限定在客户端受控域，含不泄密的 keyset/version 身份、context、方向、scheme/partition、storage_Q、ordered_P、digit_ids、格式及实现版本；不同 keyset 不能按名字复用。不得把秘密、原始随机状态、生产种子或敏感标识放入 Wheel、共享 CAS、`.s1`、`.hefra`、日志。`compile_stage2(..., evk_content_ids=mapping|callable)` 仍只消费目录，callable 在化简后由 Python **一次**调用。`benchmarks/` 不成为 L0/L1 的运行期或构建期依赖。

**客户端 C++ 化的最小独立交付。** 只在另获授权的离线工具目标 `scripts/offline_client/` 中定义 `ClientBatchV1::provision(verifiedRequests, clientSession, privateOutputs, limits)`，不加进 `_hefraRegistration`。Python `_keys` 先校验每个使用点、完整 compact 轴与 pin，生成稳定 `requestOrdinal`；预热阶段将 `_valid_file` 按独立文件并行，按序形成 misses；一个有界 native worker 池为每个线程创建私有客户端实例，`generate_one(request, sink)` 经原有客户端契约逐块交给只写当前临时文件的 sink。仅在调用方已提供原生生成能力或经独立对拍的原生参考客户端后启用；不能在 C++ worker 中套 Python `_evk_chunks` 再宣称无 GIL。输出 `{ordinal,size,sha256,status}`，先核所有 expected digests，再按序发布索引与目录。保留 v0 可按已 pin 文件快取、compact 冷索引不能仅凭 pin 证明布局的区别。做旧 Python 单进程、现有进程池、新 C++ 1/N 三方逐文件比对，分报 warm 验证、cold 生成、写盘、RSS；任务少或原生后端缺失，沿用旧客户端。任何客户端实现、会话句柄均不进入编译器 ABI。

## 4. 第二波：Step 7d 收官后才能启动

### 4.1 C2：从逻辑 Flow 到可核查的物理表，再到 wire

**原则：先移植，后消除中间层。** 第一版用 C++ builder 构造与旧路径等价的 Stream/HAL/VM，逐层通过 verifier 及结构对拍；稳定后在不请求 dump 的快路直接从同一不可变表生成 wire，独立验证器必须证明所有原约束。若某项检查只能由 dialect verifier 完成，该阶段仍物化并验证。`ir_dump_dir` 保持逻辑及 scheduled Stream/HAL 可读；dump 和非 dump 的 `.hefra` 必须相同，不维护两套规划器。

**共同数据模型** `include/hefra/Compiler/Physical.h`（F2）：`ValueId/KernelId/ParamId/SiteId/TaskId` 为受界 u32，字节 offset/length 为 checked u64；`Span{root,format,offset,length,access,align}`，`Interval{begin,end,size,stableId}`，`KernelSpec{symbol,typedPorts,attrs,route,geometry,scratch}`，`Launch{image,entry,rank,queue,flags,grid,block,shared,bindingsRange,constantsRange}`，`Task{kind,lane,edgesRange,slotVersionRange}`。用连续表 + 切片；只在只读索引阶段借用 `mlir::Value`，出阶段保留 ID；`pt_readers/first_read_parent` 是规划证据不是 wire 字段。按生命周期释放分析表、逻辑 IR、物理临时表，禁止 shadow 默认双驻留大图。

|子提交与新文件（`src/Compiler/Physical/`）|原路径与实现要求|独立验收|
|---|---|---|
|C2.1 `Index.cpp,Intervals.cpp,Arena.cpp,Logical.cpp`|`_native_stream/_native_schedule/_native_hal/_native_vm._resolve`；一次建 SymbolTable、typed signature interning、追踪 cast/PT aliases 和 materialized 值；读写及 workspace、返回位置、外部调用全部参与。先只替换 pack，再连逻辑图|逐值 starts/ends/offset、高水位、readers、entry 及 HAL resolve 对表。空/无输出、重复 return、死结果、极限尺寸、同站别名、slot 不足测试|
|C2.2 `CudaExpand.cpp,RankPlan.cpp,Residency.cpp`|移植 `_Planner`、`plan_cuda_sites/plan_rank_sites`、`_native_multigpu` 和 `_native_residency`；静态和 NVPTX、u32/u64、单 rank 先行。全局 init 表按首次请求编号；站内 scratch 每站重置。原有 Mod/Pair/indices/twiddles、跨 rank CRT/KS、gather、transfer、HCG、PT view 证明不变|逐 launch 比 image/entry、rank/queue、常量、grid/block/shared、binding、表首用与持久根。初始化写权限、RO/RW 不重叠、basis/长度、参数预算、HCK sidecar 逐项校验|
|C2.3 `Schedule.cpp,Hazards.cpp,Fences.cpp,VerifyPlan.cpp`|移植 `schedule → scheduled_stream → lower_schedule → _link_async_schedule`。先保序构建 DAG，再确定 batch 与编号，最后 fence 分配。保留独立实际 operand→slot/param/ordinal 复核|逐边/向量时钟/slot occupant/terminal 对拍；错 wait、过早覆盖、通信错序、设备/queue 错、512 槽耗尽必须失败。带 host buffer 的 call 不吞不复制|
|C2.4 `StreamHal.cpp,VmLower.cpp,VmEmit.cpp,DispatchEmit.cpp,BundleEmit.cpp`|先 `_cuda_tables/_hds`，后 `_emit_function/emit_vm`、HIM/HCG、PARAM_INDEX、META；HFR0 复用 Runtime section writer。C2 统一拥有 VM emitter；S1 只提交指定的函数/调用表。CPU v1、CUDA v2、v3/v4 逐分支替换|同构平铺路径每 section 字节、SHA、import 表、寄存器、资源、完整包一致；Runtime 独立 verify/link；超界、截断、错误 ordinal、溢出拒绝|
|C2.5 `FastPath.cpp`|去掉不必要的第二套物理 MLIR wrapper/往返；保留独立表验证、dump 重建及小图 dual-run。`compile_elf`/离线 nvcc/ptxas 外部调用仍先由 Python 按目标一次完成|有无 dump 对拍；统计物理 Op 构造数、峰值和 `begin/bind/finish` 次数。CPU/外部/多卡未覆盖前走明确旧路径，不丢能力|

**分配算法。** 输入 `begin=-1`，返回延长至 `len(sites)`；区间闭合，只有 `old.end < new.begin` 才能释放，包括最后一次读和本次写。按 `(start, 原 sizes 插入序号)` 稳定排序，live 小根堆按 `(end,offset,size)`。free 使用按 offset 的平衡树，节点维护子树最大可用连续尺寸；插入时只看邻居合并，向左优先找最小可容纳 offset，切剩余尾段；保持原已对齐的整字节尺寸与 `%4` 契约，不偷偷改 best-fit/64 B arena 对齐。可先 `std::map` 邻接合并+线扫作为对照，最终增强树或等价索引，目标 `O(V log V)`，测碎片对抗图，必须输出相同 offset。slot LRU 用 `(上次站点, 本次驻留插入序, param)` 和临时 pin 集；CPU `prefetch` 还原 `TopologicalSorter` 的 ready 批稳定顺序和不可行环拒绝。

**调度不变量。** 区分逻辑 slot、mount、每 rank 物理 slot 与版本。按 `parameter_uses → finalize_cuda → rebind → initialized_slots` 后确认常驻，才允许消掉 fallback PT copy；一次 consumer 多个切片按原 parent 生命周期处理。保留 compute FIFO、复制队列、通信 domain 顺序、transfer 两端读写依赖和 host call 屏障；prefetch 必须在旧版本最后实际 reader 之后、首个新 reader 之前；初始 upload 非空依赖。按原序剪枝被时钟支配的 wait，不能构造 `P²` 传递闭包。只有同 rank、前驱唯一使用、无新增 wait/导出 signal、数量及展开字节未超限才可合并。fence 0 表空/丢弃，1..511 全 Session 共享，按真实最后使用回收；初始化 await/drain 后重置。同步 host 调用每点一次，不越过黑盒、捕获借用设备 buffer 或省掉错误路径同步。

**wire 兼容。** `_native_emit._cuda_tables` 按 image 内首次使用给 HCK1 编号，核对访问、格式、min_align、in-place、块形状、共享内存、≤4 常量。HDS1 逐字段 LE，v1 CPU ≤2¹⁸/64 MiB，v2 ≤16,384/16 MiB；静态 v3 与 v4 先比较合法尺寸，相等选 v3。v4 按**完整记录字节**首次出现分配 ID，≤2¹⁸ 描述符、≤2²¹ sites、总 ≤64 MiB，范围按重复次数计展开字节，sync/async 上限分别 2¹⁴/2¹⁸。禁止以哈希碰撞替代全等。VM 以闭区间分配双寄存器 bank、先分结果再释放操作数，保持 `RELEASE`、返回所有权和所有预算。既有 `serialize_sections(sorted(sections))`、canonical JSON 和 section SHA 顺序不改。`runtime/include/hefra_rt/{bundle,vm,runtime}.h` 和 `runtime/src/bundle.cpp::parse_dispatch_table` 是最终对照，测试要让独立 Runtime 消费新产物，而不只自读自写。

### 4.2 C3：定型融合移植成标准 MLIR Pass

F2 在 `include/hefra/Transforms/Passes.h` 与 `src/Transforms/Passes.cpp::registerPasses` 一次性注册下表工厂，仿 `FlowFusePointwise.cpp` 的 `PassWrapper`、TypeID、依赖方言声明和 `getArgument()` 一致性检查。普通局部变换用 `OperationPass<func::FuncOp>`，用 `builtin.module(func.func(…))` 调度；需创顶层符号的 outline 用 `OperationPass<ModuleOp>`，先只读匹配，再按函数/根顺序串行写符号。使用 `OpRewritePattern` + `PatternRewriter` 或显式有序 driver，避免 unconstrained greedy 改变 Python 单遍优先级；选项是 `Pass::Option<T>` 而非全局 `llvm::cl`。不改变已注册 `hefra-flow-fuse-pointwise` 的默认语义。

|新文件 `src/Transforms/Stage2/`、工厂和 Pass|要保持的语义|
|---|---|
|`CancelInverse.cpp` · `createCancelInversePass` · `hefra-rns-cancel-inverse{mode=auto}`|先逐字迁移 `_native_simplify.cancel_inverse_pairs`：系数来源在 canonical 白名单，直接同块前向 `ntt→intt`，精确 context/basis/domain/类型及有效 affinity，未知属性拒绝。替换消费方，仅最后用户才删 NTT；统计 pairs 与 bypass 分开。保留 off/auto/on|
|`ContractMadd.cpp` · `createContractMaddPass` · `hefra-rns-contract-madd`|按 add 原顺序先左后右，`poly_mul` 唯一使用、四个端口和结果类型一致、合法放置，原 add 处新建 `poly_madd`。禁止吞多用户、改变模算术或把旧的 multi-rank `madd=None` 当成全开|
|`OutlineNttCrt.cpp` · `createOutlineNttCrtPass` · `hefra-flow-outline-ntt-crt`|照 `_native_ntt_crt.match_ntt_crt/outline_ntt_crt/checked_ntt_crt_body`。仅已批准 `intt → mod_down/rescale_last → ntt [→ add]`，内部独占、同段、支配，ordered prefix + suffix D=1..64，ModDown 是 P 前缀、RescaleLast 仅 1，绝不顺便匹配 `rescale_basis`。add 可选且独占，在真实输出定义处插入；保留 `hefra.ntt_crt` 与可复核 typed body。C2 决定物理 suffix 和 scratch|
|`OutlineMac.cpp` · `createOutlineMacPass` · `hefra-flow-outline-mac`|照 `_native_mac.match_mac_trees/plan_mac_chunks/outline_mac_trees`。保留有序乘积、单用内部节点、残差、重复因子、barrier、blocked PT、尾部 fallback。DP 先最少尾项、再最少 launch、再宽块优先；不得补假输入。`hefra.mac_width`、4/8、`2k+3` 个物理绑定和 `N,acc` 不变；RO 可重叠，输出必须新鲜|

F2 策略顺序严格按 §1.3；`resolve_fusions`、`_static_fusions` 继续在 Python 校验 CPU/多卡、sidecar 缺符号降级及预算。`pt_view`、`ks_digits` 的物理证明属于 C2，不在 C3 猜测。`_slot_plaintexts` 输出按稳定 ValueId 编成临时只读 blocked 表，不让 Pass 回调 `ParamPlanner`；无证明时保守拒绝，outline 失败不得留下半个符号。`FlowFusePointwise` 之后重新计算所有捕获活跃区间，再做 pack。

**通用逆元规范化是后续独立开关，不能混入等价移植。** 以 `(算子对, domain, canonical 来源, 上下文, 有序 basis, 排列/归一化约定, 读写效果, 放置)` 定义证明表，默认只开已验证的单向规则。候选 `ntt(intt(x))`、双 neg、互逆 permutation 逐条给出逐余数证明、非 canonical 反例与严格递减代价；不要把有舍入的 rescale、ModUp/Down、raise、跨 call/pack/opaque 的组合当逆元。无完整证明不匹配。保留 Python 纯参考求值器，迁移后删除生产路径双写，不删除测试 oracle。

## 5. S1：私有子程序，先证明物理复用，再决定 ABI

### 5.1 已有能力、缺口和收益上界

- `include/hefra/Dialect/VM/VMDialect.td` 有 `vm.call` 与 `vm.call_import`；`src/Dialect/VM/VMDialect.cpp::verifyCall` 检查符号与签名。`runtime/include/hefra_rt/vm.h` 和 `runtime/src/vm.cpp` 已支持 `HEFRA_VM_CALL`（14）、`CALL_IMPORT`（15）、`RETURN`（16），整数算术、条件/受限 repeat、全局与 ref。所有函数头先于函数体，`CALL` 只能指向更高 ordinal、不可调 initializer，不能递归。执行 `run` 创建局部 `Slots` 帧，按 i64/ref 输入、i64/ref 输出寄存器列表转交，借入与 +1 返回，复用调用预算。**有 VM 栈帧，没有设备 arena 栈帧。**
- 上限：32 函数，64 imports，每 bank 64 寄存器/全局及参数/结果，模块 262,144 指令，调用共享 2,097,152 指令预算，repeat 1..1024，section 64 MiB，累计 list/view 分配 64 MiB。`runtime/tests/test_vm_abi.cpp` 已有 VM 验证基础。`vm_visit_static_builtins` 碰到私有 CALL 返回 false；`c_api.cpp::inference_file_bytes` 仅为 staging 流量估计，未知时不可沿用部分结果，需计量回退的影响。
- 限制在编译器：`_native_vm.build_vm` 仅构造可选 initializer + 单导出，`_native_emit.emit_vm` 用 `func, = …`，`_emit_function` 将非导出按空签名处理且只发 const/import/return 等。`_native_runtime._export_nargs` 只读第一/第二头。先固定 `[initializer?][唯一 export][私有函数按调用 DAG 正向拓扑]`，不改变现有导出 ordinal。`native._link_async_schedule` 还假定 `first == next_site` 和推理区正好线性覆盖一次；压缩后必须分开验证**静态存储覆盖**与**动态调用序列**，不能简单删断言。
- 限制在物理层：`runtime/src/bundle.cpp::parse_dispatch_table` 和 `c_api.cpp::load_schedule/bind_spans` 装载时确定 rank、queue、resource、offset、length 并创建 subspan。0=arena，1=workspace，2+i=参数槽，`0xffffffff`=persistent（只许 init 写）。`hal.dispatch_range_async(first,count,wait,signal)` 只选择已绑定范围；动态常量不重定位指针。`param.load_slot_async[_on]` 可换指定槽的内容，不会自动换 HDS 指向的槽。fence 属于 Session，**VM RETURN 不是设备完成**，不能把内部 Buffer 作为 HOST_VIEW 传给 VM。

**校正 3 万站点预测。** 6g 整网实测按真实 DAG 归因：推理 175,758 中刷新 93,529（S2C 27,158，SSE 1,314，C2S 含外部重缩放 27,594，EvalMod 37,463），非刷新 82,229。按该版**只压缩刷新**，即使其余 17 份完全等价，静态 `177460−93529+93529/18≈89,127`，约 **1.99×**；即使免费移除全部刷新仍余 83,931。只压 C2S 含重缩放的乐观值约 151,399（1.17×），真正私有体还不含 caller rescale。动态 launch 不因此减少。已有 v4 字典使重复 schedule 的全部 ID 也仅占 HDS 6.34%；只有同时压缩不同绝对偏移导致的描述符、少做规划才有明显收益。7d 收官后重算分母，想达 3 万还需卷积等重复块或更多融合，不能由 18 次 CALL 推出。

### 5.2 首选 P0/P1：不改 Runtime

**P0 可复用性审计**（F2 后）。从 C1 的 `VerifiedSlice` 或独立重放 `_verify_bootstrap/_s2c_boundary/_closed_half/verify_chain` 的成功结果取得真实边界。只接受单 CT 入出、外部依赖全列举、无内部逃逸和未声明副作用的候选。规范化内部 ValueId，比较类型、Op、属性、端口 scale bits、Q/P、digit、KS/EVK 绑定、PT、策略、rank/queue、scratch、跨边界活跃值、alias 与同步摘要；哈希命中后结构全等。区分代码相同、slot 布局相同、完全可重放三个等级。输出等价类数、拒绝原因、字典差异、复制字节、预计额外 CB 提交数与 arena 增量，**不改 `.s1`**。

**P1a 编译期复用。** 在 `expand_c2s` **之前**分支，为一个经验证的私有体创建独立单 host 子模块，复用 `C3 → C2` 按 specialization 生成一次局部 plan；外层以带读写摘要的 call 节点参与 liveness，禁止 CSE/融合穿越边界。保留调用实例和真实 caller rescale，按实际对象重新绑定引用。先将局部表按实例串行重定位、展开成旧 HDS 输出，验证动态轨迹，不强求 VM CALL。阶段只能节省编译，不能宣称包已变小。扩展到整个 Bootstrap 必须另外证明 S2C、SSE、C2S、EvalMod 和末端恢复的**整段**闭合，不能只搜索 `func.call`，也不能从相同 Q6→Q24 类型推断可复用。

**P1b 固定帧 + 真正共享 HDS range。** 首批仅单卡、常驻、静态常量、无外部调用/collective、顺序不重入。父 arena 为每类预留固定 I/O 和私有工作区，跨调用活跃的残差不放入其中；局部地址变成一次确定的绝对地址，workspace 按不重叠时间复用；PT/EVK 固定槽与切片，persistent 仅初始化一次。优先让父分配器把输入/结果直接放在兼容位置，否则以 `hal.copy_rank(rank,src,srcOff,dst,dstOff,n,wait,signal)` 做有界 D2D 桥接。无法证明不相交、超预算、需要过多复制或布局不同则分特化或退回 P1a/平铺。

```text
导出: upload → 外层 range → [copy-in] → vm.call @boot(wait,signal) → [copy-out] → 外层 range → download
私有 @boot(i64 wait, i64 signal) -> ():
    vm.call_import @hal.dispatch_range_async(fixedFirst,fixedCount,wait,signal)
    vm.return
```

- 若私有体只剩一次 import，可直接多次引用同一 HDS range，省掉 CALL；多段/复制/参数命令才值得抽私有函数。超过展开预算分段并串接 signal。子程序可约定内部保留 fence 子集，调用方在区间内不得复用；每次调用必须等待前次读写完成及上一帧 copy-out，下一次覆盖和父 scratch 复用必须受返回 signal 保护。参数变体可用显式 `param.load_slot_async_on` 向固定槽按版本加载，必须纳入全部读者依赖；首版不承诺 streaming/auto。
- 由 C2 VM emitter 按真实签名生成函数头、符号→ordinal、CALL 操作数和返回列表；保留唯一导出、申明 imports、allowlist、引用释放及寄存器上限。对压缩布局以 call DAG 计算执行上界，验证每段 phase、read-set、版本、首用与终态，独立解释器有限展开对拍。CPU 平铺和 C2S-only 测量 ABI 原样保留。必须测旧 Runtime 真加载、invoke、错误隔离、staging 估算回退和 profiler attribution；旧分析脚本不懂 CALL 时先升级解析器而不是漏计。
- 瓶颈风险：原导出只有一次推理 range，18 次子程序会拆大批次、增加提交和拷贝。按 6g Q6→Q24、两分量 u32、N=65,536，若整段每次都双向桥接，输入 3 MiB、输出 12 MiB，共 36 次 copy、270 MiB 逻辑复制量（未计读写双向流量）；还可能保留额外跨调用残差。先设开关，按 §8 的推理门禁决定。若 P1a 足够、P1b 反而降速，停在 P1a。

### 5.3 P2 备选：完整可重定位子程序，优先扩 HDS/Session，不先造 HVM2

**触发条件**：P0 证明大量代码相同但绝对 arena/slot 不同，P1b 因额外复制、固定帧峰值或提交开销不能达标，且微原型证实有净收益。必须另立 F4 格式审查。建议保留 HFR0、HIM1、HVM1 的语法，增加有独立 required feature 的 **HDS1 v5 + 一个显式 allowlist Session builtin**；不是给现有 v4 保留位偷偷换语义。

- 拟议 `hal.dispatch_frame_async(template_id, frame_id, wait, signal) -> ()`，四个 i64。`vm.call @boot(frame_id,wait,signal)` 中调用它，不把任意设备指针、未验证偏移或整张 slot 表塞进 VM。frame ID 只选装载时已核对的静态实例；签名可覆盖各调用点基址/参数不同的整段，任意运行时传裸地址不在需求内。第一版单 rank 单 compute lane；多段可由私有函数串几个模板、显式 load/join，跨 rank 另立版本。
- v5 设计草案：显式 LE 头含版本、全局段大小、模板/实例数和区段长度。全局段沿用 v4 的字典/顺序和 init；模板表 `{id, local_sites_range, port_schema_range, local_arena_bytes, workspace_bytes, rank,queue}`；相对 binding `{kind,index,relative_offset,length,format,access,align}`，kind 限 `arg/result/local/workspace/slot/persistent`；实例表 `{template_id,local_base,port_spans[],slot_map[]}`，映射含物理 root、基址、容量、预期参数 ordinal/版本约束。重复实例只存重定位表，不复制整段 HDS。顺序、具体宽度、flags、最大个数、静态/展开预算、测试向量在 F4 先冻结，不能裸写 struct。
- `bundle.cpp` 先校验所有索引、版本、区段完整性、溢出、HCK、静态常量、无嵌套模板、显式 feature；`c_api.cpp` 链接时对每个允许实例核查 rank、root、`off≤cap && len≤cap−off`、对齐、RW/RO、全程活跃、persistent 禁写、slot 尺寸与布局。执行时按已验证实例构造临时 span/命令，禁止改共享 descriptor；提交前校验整个范围及版本/等待，命令持有资源至 fence 完成。计入动态展开次数、字节、VM/Session 工作预算，不能用小索引绕过上限。记录 `(callOrdinal,template,localSite)` 供追踪。不得把未验证的 caller 特化当成通用地址计算器。
- 新旧兼容：F4 由 Runtime owner 冻结未占用 bit、支持掩码及版本协商，同时更新 compiler wire、Runtime、Python FFI/allowlist、离线 verifier、trace 和规格。旧 Runtime 遇新 feature/v5 必须拒绝；新 Runtime 仍读 v1–4；未显式选择新目标继续发旧格式，不自动授予 import。若需要真正的运行时栈帧分配、嵌套/递归或新的 VM 控制语义，才评估 HVM2/新 opcode，需另做 reader、validator、预算、解释器与版本矩阵；**仅新增 CALL opcode 不能重定位 HDS**。

## 6. 确定性多线程与资源封顶

### 6.1 唯一线程与内存预算

当前 `python-core/_build/{build,profile_runtime}.py` 使用 `HEFRA_JOBS`（正整数，默认 2）控制构建；`python-core/mlir.create_context()` 注册并加载 dialect，没有按此值约束编译 Pass。新增 `python-core/_native/compile_limits.py` 供安装态使用，**不导入 `_build`**，每次顶层编译读取一次；非法值清晰报错。F0 新增内部 `CompileLimits{jobs,memoryBytes,ioDepth}`，每个任务域借同一预算，不允许 Python 进程池 × LLVM 池 × 工具链各取 J。

- 建议 `J=min(HEFRA_JOBS 或 2, 可用 CPU affinity/配额上限)`，后端不可用则降为 1 并记录理由。新增可选 `HEFRA_COMPILE_MEMORY_MIB`（正整数，**拟议**），默认取 `min(8 GiB, 可用主机/容器余量的 1/2)` 为临时工作预算；无法探测默认 2 GiB。实际限制还要扣掉不可回收 IR、输入表、保留输出、工具子进程和安全余量。分开记录受控分配与进程 RSS；硬 RSS 上限由 CI cgroup 保证，不能声称一个计数器能管 LLVM/外部工具全部内存。
- 均质任务 `workers=min(J,task_count, floor((budget−fixed−reserve)/peak_per_task))`；异质任务以字节令牌加 CPU 令牌按稳定队首准入，限制排队 bytes、fd、写入深度和未归并结果窗口。单任务放不下先流式/分块，不可能则启动前给出所需字节；禁止 `max(1,…)` 强行超预算。Q43 QP 单输出最大 `54×65536×8=27 MiB`，重放可能再 27 MiB，另计 FFT、plan、输入；单 slab 64 MiB，多副本需单算。先把 spool 提前，再开到 8/16 workers。磁盘临时空间、`RLIMIT_NOFILE` 和取消清理也要压测。
- 优先使用已链接的 LLVM `ThreadPoolInterface`/`StdThreadPool` + 有上限的 `ThreadPoolStrategy`，线程不可用走串行；独立客户端可用 C++17 `std::thread` + `Threads::Threads` 的固定池。**不用 OpenMP、TBB、并行 STL 隐式后端**，不加 libgomp/libomp，不用每任务 `std::async`。嵌套阶段竞争同一预算，持续占用 worker 的任务不得等待同池子任务；阶段 barrier 或内层串行。

### 6.2 三类必须实现的并行，及禁止区

|并行域|任务、归并和线程安全|
|---|---|
|① 离线 PT / 客户端 EVK|按去重后的 encode/key ordinal 分任务，worker 私有 RNS plan、scratch、文件和 SHA 状态；先完整准备不可变输入，结果写定槽。客户端和编译端分进程时由上层分配总 J，避免与原 spawn 池叠乘。测试同一授权 keyset 的固定内容，不改变生产客户端随机策略|
|② MLIR 函数级 `PassManager`|F0 在 C++ 自有的 Context 上先禁默认池，再 `setThreadPool` 注入限额 LLVM 池，池寿命长于 Context；J=1 禁多线程。预注册 pass/dialect、加载依赖，不在运行中改 registry/全局选项。只在 `IsolatedFromAbove` 的独立函数上跑嵌套 `func.func` pipeline；每个 Pass 实例独立、可复制，不能创建兄弟符号、跨函数 RAUW、读写共享 analysis map。outline 符号统一按稳定序提交。外借 Python Context 不偷换线程池，必要时在自有 Context 重载 bytecode。当前经 `expand_c2s` 后基本单 host，先测实际可并函数数，不能许诺单函数 N 倍|
|③ 多目标代码生成 + 独立 slab SHA-256|按稳定序列 `(targetOrdinal,sm,width,imageOrdinal)` 隔离 Flow clone、Context、LLVMContext/TargetMachine、临时目录和工具命令；先串行初始化 NVPTX 等全局设施。一次编译仍一个目标/包，批驱动共享只读 `.s1` 和相同布局的参数清单，不并发写同一个输出；是否共享由内容与布局证明。单 slab 内顺序哈希，跨 slab/文件并行；不能把分块 digest 拼成新 SHA-256。HFR0 总布局和目录哈希按最终顺序串行|
|禁止盲并|单块 SSA 的 planner、重写、CSE/贪心冲突、候选首个可行策略、arena first-fit、slot 淘汰、DAG tie-break、fence 着色、寄存器/符号/descriptor 首次编号、最终发布。可并行只读提案，不并发改同一块或同一 symbol table；一个巨大 `func.func` 不按 Op 分线程写|

**池的生命周期实现约束。** `MLIRContext::setThreadPool` 借用池，不能在短命 CAPI 调用中把局部池挂到 Python 长寿命 Context。自有 `CompileSession` 先构造 pool、后构造 Context，析构顺序相反；调用方 Context 原设置不变。上游 `ir.ThreadPool()` 默认构造不能替代显式 J 限额；使用本仓锁定 LLVM 版本的 `ThreadPoolStrategy` 硬限并核验实际最大并发，测试 `HEFRA_JOBS=1` 不创建额外并行区。多目标同时编译时各目标借到的 J 之和不超过总 J，避免线程池等待自身。

**GIL 与所有权。** nanobind 持 GIL 解析/保活 `MlirModule`、不可变 bytes、buffer owner/复制可变输入；只在纯原生阶段 `nb::gil_scoped_release`。不得从 worker 操作 `nb::object`、Python diagnostic handler 或调用 selector；外借 Python 图存在回调/并发编辑风险时先串行快照，在无 Python handler 的 C++ 自有 Context 运行，回到 GIL 后按序回报。MLIR Context 支持并发 uniquing 不等于同一 Operation 可并发修改。公开接口禁止跨调用保存 `Value*`；释放前 join，失败和取消也要收回临时文件、fd 与句柄。

### 6.3 逐字节确定性的归约协议

1. 串行规范化输入，按原 source/function/SSA/first-use 序赋稳定 ordinal。排序用完整 tie-break，`DenseMap`/unordered map/set 只查询，不按迭代次序发射；禁止指针、线程 ID、临时路径、时间和任务完成顺序进入名称、key 或字节码。
2. `result[i] = run(readonly[i], privateScratch)`；输出先放私有文件/固定槽。自由调度只影响完成时间，按 ordinal 校验、intern、合并，prefix sum 计算偏移，填充清零。writer 只提交已完成连续前缀；遇错选最小失败 ordinal，等待更早任务确定后再报告，禁止“谁先抛谁赢”。不得写半份可见 manifest。
3. 浮点固定原求值顺序和舍入模式，不做无序浮点 reduction；整数范围检查、原始 prime/digit/port 次序不变，字节大小端明确。`HEFRA_JOBS`、调度策略、缓存温度、诊断计数不能参与语义 key。外部工具固定构建身份、flags、环境和确定性输入；相同工具链重新生成随机 ELF/CUBIN 时先定位具体 section/构建 ID，修复生成过程，**不能剥掉不同字节后宣布哈希一致**。
4. 结果输出 canonical JSON、已知版本 bytecode、first-use HCK/HDS、稳定 HVM/HIM 和排序后的 sections；清单按相对路径排序，记录每个文件长度与 SHA-256。变更线程数、进程、输入目录、缓存冷热、任务延迟均跑 §8 矩阵；诊断和计时在产物树外。

## 7. 多 Agent 零重叠施工图

**授权与规则。** 此为 L0 维护项目，不可借 Benchmark/Hoist 身份修改 L0。所有并行分支从同一个已绿的冻结提交切出，使用独立 worktree、build/cache/temp/output。主干、共享注册、构建、公共 schema、开关和集成文档只由 Integrator（I）在串行窗口提交；其他人不得改公共文件“顺手接线”。只读引用不算写集。若 Step 7d 当轮实际改动超出下面的留守区，先用 `git diff --name-only` 更新锁表，重叠任务后移，不靠最后 rebase 猜测合并。

### 7.1 冻结提交和依赖（按顺序，非承诺日期）

|窗口 / 拟提交标题|唯一 owner 交付|解锁条件|
|---|---|---|
|P0 `test(perf): pin compiler baselines and artifact comparators`|I：新增 `scripts/compiler_perf.py`、`tests/compiler_diff.py`、`tests/test_compiler_determinism.py`、`docs/compiler-acceleration.md`；记录 §1.5 和已归档夹具 SHA、开关及 schema。若与 7d 的 benchmark 文件冲突，仅外层 driver 读夹具|Python 原路径可重复，按 §8 明示已有非确定项|
|F0 `build(compiler): freeze batch CAPI, limits and stage1/offline hooks`|I：`CMakeLists.txt`、`cmake/PythonBindings.cmake`、`src/Bindings/{PythonRegistration.cpp,CompilerCAPI.h,CompilerCAPI.cpp}`、`include/hefra/Compiler/{BatchABI,Limits,Stage1,Offline}.h`、`src/Compiler/Common/{Sources.cmake,Limits.cpp,Driver.cpp}`、`python-core/_native/compile_limits.py`；建 Stage1/Offline 两套 `Sources.cmake`、可链接 `Entry.cpp` stub；`S1py/native.py` 挂私有 backend/scope，`python-core/mlir.py` 预置 scope 空实现。明确 `OfflineTaskV1`、`LiteralBinding`、`GateReport`、`VerifiedSlice`、错误码及 capability 查询；不动 Stage 2 或当前 pass 注册|默认 stub 报 Unsupported、路径仍 python，default/空组件及 Wheel smoke 绿；分别交接各轨文件。后续每轨改自己的 Entry，不需再改根清单|
|W1 `S3 ∥ C1 ∥ S2`，同时独立 Step 7d|见下一表。单轨可仅凭 F0 stub 和本轨测试合并；C1 只依赖 S2 已冻结的请求协议，不依赖其分支完成|I 按 S3→S2→C1 逐个集成，在 I 窗口才接管 adapter；C1 未完可跨 W2 继续只改原写集|
|F1 `compiler: integrate first-wave shadow backends`|I：在 W1 文件交还后接 `S1py/native.py`、`python-core/_native/compile_limits.py`，固化 `.s1` v1/v2 无变更、三组回归与性能报告。Stage 2 仍不接管|S3/S2 可独立启用，C1 未达标仍 shadow。**F1 不是 Step 7d 收官证明**|
|F2 `compiler: freeze post-7d Flow, ParamCatalog, PhysicalPlan and VM functions`|先取得 Step 7d 最终 SHA、参数/sidecar、融合策略及 GPU 黄金归档。I 再改 `CMakeLists.txt`、`src/Bindings/{CompilerCAPI.h,CompilerCAPI.cpp,PythonRegistration.cpp}`、`include/hefra/Compiler/{Physical,ParamCatalog,Subprogram,VmProgram,FusionFacts}.h`、`include/hefra/Transforms/Passes.h`、`src/Transforms/Passes.cpp`；建 Physical/Subprogram/Transforms Stage2 三清单、可链接 Entry 和可禁用的四个工厂；`S2py/{native,_native_params}.py` 及新 `_compiler_bridge.py` 接 adapter。冻结 `VerifiedSliceV1 → CallGraphV1`、`ParamCatalogV1 → MountLayoutV1`、`Flow + FusionFactsV1 → typed executable`、`VmProgramV1{functions,imports,calls,ranges}`|工厂可注册、禁用时零语义变化，Python 路径重录 baseline。**未到 F2 不启动 C2/C3/S1 实现**|
|W2 `C2 ∥ C3 ∥ S1-P0/P1`|见下表。三个分支分别用 F2 的基准适配器/测试向量；先以旧 Flow、平铺单函数、合成私有图独立测|依赖关系：C3 与 C2 无互相链接前置；S1 可独立做审计和调用表，端到端必须等 C2 的多函数 emitter 和已验证边界|
|F3 `compiler: integrate flat parity, then fusion, then fixed-frame calls`|I 独占 `S2py/{native,_compiler_bridge,_native_params,_native_runtime}.py`、`src/Compiler/Common/Driver.cpp`，交还后按需修改各轨入口；按 C2-flat → C3-parity → S1-opt-in 分三个可单独回滚的提交。补 `tests/test_packaging.py`、`scripts/build_wheel.py` 仅在实际安装/审计需求时改|先全等再结构变化。未通过 P1 净收益门禁，仍默认 flat|
|F4 `runtime: approve optional relocated dispatch ABI`（条件项）|I/Runtime owner 串行：`runtime/include/hefra_rt/{bundle,runtime}.h`、`runtime/src/{bundle,c_api}.cpp`、`python-core/_native/ffi.py`、`S2py/{_hds,_native_wire,_native_runtime,_native_emit}.py`、`docs/roadmap/v0/04-runtime-spec.md`、`runtime/tests/{test_session_cpu,test_session_cuda}.cpp`。按需纳入 `runtime/CMakeLists.txt`。**默认不动** `vm.h/vm.cpp`，除非另批 visitor 或 HVM2|格式向量、feature 协商、旧包兼容与旧 Runtime 明确拒绝全部通过，再单独启用 P2|

### 7.2 每波独占写集（未列文件禁止并行改）

`新目录/**` 仅指本表预先分配的**新**私有实现目录，内含自己的 `Sources.cmake` 和 `Entry.cpp`；公共头一直归 I。`S1py/`、`S2py/` 展开见 §1.2。测试中 `*` 仅限所列新专属前缀。共享旧测试由各轨只读执行，新增测试另起文件。

|W1 owner|唯一可写文件/目录|明确不写|
|---|---|---|
|Astra-A / S3|`python-core/{mlir,cache}.py`、`python-core/_native/{inspect_cache,artifact_reuse}.py`、`S1py/{_native_mlir,_native_bootstrap_plan,_native_keyswitch_plan}.py`、`scripts/compiler_cache_probe.py`、`tests/test_cpp_s3_*.py`|`S1py/native.py` 和所有 `S2py`；不改 CAPI/构建|
|Astra-B / C1|`src/Compiler/Stage1/**`、`S1py/{_cpp_stage1,_native_analysis,_native_plan,_native_artifact,_native_keyswitch_verify,_native_bootstrap,_native_templates,_native_c2s_plan,_native_c2s_verify,_native_sse}.py`、`tests/test_cpp_c1_*.py`|S3 两个索引文件和 S2 编码文件。若需重构冻结/KS 的 Python 入口先在 `_cpp_stage1.py` 适配，交 I 串接|
|Astra-C / S2|`src/Compiler/Offline/**`、`python-core/_native/offline.py`、`S1py/{_native_offline,_native_wide_encoding,_native_s2c_first,_native_c2s}.py`、`tests/test_cpp_s2_*.py`。可选客户端另获授权后仅 `benchmarks/_ckks_client.py`、`scripts/offline_client/{CMakeLists.txt,ClientBatch.cpp}`，独立工具，不进 Wheel|Stage 2 参数接线留到 F2；不改 Runtime、核心构建或 7d 夹具。若主线正用客户端文件，客户端分项推迟|
|Step 7d 留守|保留整个 `S2py/`、现有 `src/Transforms/`、`runtime/`、`targets/`、融合/设备旧测试、`benchmarks/{ckks_bootstrap,resnet20_native}/` 及主线文档；I 只读其归档|公共构建若须调整，由 I 另排串行窗口。无任何非主线人员改主线文档|

|W2 owner|唯一可写文件/目录|边界与交付|
|---|---|---|
|Astra-A / C2|`src/Compiler/Physical/**`、`S2py/{_cpp_physical,_native_stream,_native_schedule,_native_hal,_native_vm,_native_cuda_kernels,_native_multigpu,_native_residency,_native_async_schedule,_native_async_stream,_native_async_hal,_native_emit,_hds}.py`、`tests/test_cpp_c2_*.py`|独占 VM **发射**和 `_link_async_schedule` 替代实现（放 `_cpp_physical.py`），不改 `native.py`；交付 flat/synthetic multi-function 两套向量|
|Astra-B / C3|`src/Transforms/Stage2/**`、`S2py/{_cpp_fusion,_native_simplify,_native_mac,_native_ntt_crt}.py`、`tests/test_cpp_c3_*.py`|不改 `Passes.cpp`/公共头、Flow ODS、`_native_fusion.py`、`_native_kernels.py`、设备核。不删除 C2 仍引用的 Python 检查函数|
|Astra-C / S1|`src/Compiler/Subprogram/**`、`S2py/{_cpp_subprogram,_native_c2s}.py`、`tests/test_cpp_s1_*.py`、`scripts/compiler_call_audit.py`|只交切片、模板/实例与 `VmProgramV1`，不改 VM 发射、Runtime 或 C2 的表。P1 拟改现有序号检查由 C2 实现|
|I 保留|`S2py/{native,_compiler_bridge,_native_params,_native_runtime,_native_fusion,_native_kernels,_native_wire,_native_mlir}.py`、所有共享头/注册/旧通用测试与打包脚本|W2 不与轨道同时编辑公共协议；S2 的 `ParamPlanner` 接入在 F2 或 F3 串行完成，S3 的静态 CUDA 缓存增强同理|

双人时 W1 让 A 做 S3 后接 S2，B 做 C1；W2 A 做 C2，B 先 C3 后 S1。三人按表全开。每次冻结写入实际 base SHA、接口头 SHA、输入 golden SHA 和允许路径列表；CI 对每分支 `git diff --name-only <freeze>...HEAD` 做 allowlist 和两两交集校验，含重命名两端及未跟踪候选；合并前同步最新冻结点。接口确需变化时暂停受影响线，由 I 单独发布 `F*.1`，禁止各自给同一结构加字段。无可链接 stub、无固定 oracle、无明确 owner 就不发车。

## 8. 验收、目标与停止条件

### 8.1 分层确定性与等价门禁

|门禁|操作与通过条件|
|---|---|
|G0 原图和拒绝语义|旧/新同一个输入独立编译，每阶段 `module.operation.verify()`，再以新 Context 重载。端点/误差的 binary64 位、首个失败位置、警告次数、UNSAT vs 非法、`Unknown`/conditional、recipe 与 KS/Region 锚点一致。破坏 unit、单 use、scale 1 ULP、digit 次序、EVK 来源、PT 内容、真实 rescale、SSA 跨函数、授权各有负例|
|G1 `.s1`|同一构建双后端、同一 cache 配置下比 `program.rns.mlirbc`、`manifest.json`、`stat-index.json`、所有 `raw/pt` 相对路径/长度/SHA 和 root digest；planned v2 走自己的 verifier。重载后的结构、typed port、计划、引用、状态和 payload 必须一致。不同 DSO 构建可能改变 `_native_identity`、计划绑定及传递摘要，先做同构建 A/B，再列出跨构建实际差异与绑定链重算；不得删字段冒充逐字节通过|
|G2 `.hefra`|C2-flat、C3 相同规则要求逐 section 与整包相同，核对 HVM/HIM/HCK/HDS/HCG、资源、mount、init/infer、VM 寄存器与参数目录。对显式开启的 S1、**新增**逆元规则等允许布局不同：独立解释 call/range/别名/版本，比较规范化动态 DAG、读写和结果；有新增 copy 时证明为不改变值的桥接。变更融合时另用逐余数 oracle，而非要求 launch 数相等。Runtime 重新 verify/open/invoke，拒绝非法包|
|G3 1=N|**相同构建、输入、策略、目标、工具链、供钥目录和输出模式**，`HEFRA_JOBS=1,2,8,16` 与可用上限；至少三次独立进程，交换完成顺序、`PYTHONHASHSEED`、工作目录、冷热 CAS、并发竞争和受限内存。同一模式下 `.s1`、`.hefra`、manifest、参数/镜像每个文件 SHA-256 必须逐字节一致，S1 压缩模式也独立满足此项。比较同一缓存配置的 miss/hit，不把 `cache_key=None` 与已启缓存、SM70 与 SM80 或 CPU 与 CUDA 的包互比哈希|
|G4 运行语义|小环 CPU 先跑，后续授权环境再做 Q43、整网及真 SM70/80，各用相同输入密文和相同 keyset。旧 CPU→新 CPU、旧 GPU→新 GPU、CPU→GPU 的每个返回、component、ordered limb、系数 **100% 逐余数一致**；合法 u32/u64 交叉先零扩展，报告首差索引与摘要。解密误差只作附加检查，不能替代。整网保留 seed 17/23、图像 0/1/2 与多次 Invoke，核查 init 一次、异步 drain、Session 失败隔离和多返回顺序|
|G5 规模/资源|历史夹具核对 18 次刷新、3 定义/54 调用、57 封闭对、Q25→Q2、KS/PT/EVK inventory；运行开关后以冻结点逻辑语义为准，不锁死历史物理计数。旧/新记录 arena/workspace/persistent/slots、fence 峰、launch/CB 提交、Session open、稳态与峰值 RSS。S1 若额外复制/提交导致稳态中位数退化 >2% 或 p95 >5%（交错复测确认）、超设备预算或编译无净收益，默认退回 P1a/flat|

**现有测试锚点**（均在 `tests/`）：

- C1：`test_mlir_passes.py`、`test_stage1_{native,planned,b47_gates,input_rules}.py`、`test_bootstrap_{native,strategy,contract,oracle}.py`、`test_keyswitch_{plan,strategies,lowering}.py`、`test_sse_native.py`、`test_region_c2s_{lowering,signed,oracle,exec}.py`、`test_b466_6g_multisite.py`、`test_b473_resnet20_full.py`。增加数值边界、错来源同类型、trial 回滚、候选次数、重复重载、内存泄漏。
- S2/S3：`test_cache.py`、`test_wide_encoding.py`、`test_ckks_{compact,cross}.py`、`test_stage2_{parameter_identity,pt_width,pt_view,ks_storage}.py`。增加同句柄不同 wrapper、跨 Context 析构、可变值污染、索引撞错、等长坏 blob、并行相同 key、断写恢复、旧 SDK、冷热缓存、宽系数不可窄化。
- C2/S1：`test_hds_indexed.py`、`test_stage2_{capacity,outputs,residency,async_stream,async_hal,async_ranked,async_buffers,multigpu,transfers,sync_host,sync_host_buffers,external_cpu,external_cuda,cuda}.py`、`runtime/tests/{test_vm_abi,test_session_cpu,test_session_cuda,test_session_multi_gpu}.cpp`。增加闭区间随机差分、HDS 阈值相等、旧包、新旧 Runtime、重复 range、前向/逆向 CALL、非空私有签名、预算、frame 越界/槽错/早覆写/错误后 drain。
- C3：`test_stage2_{fusion_policy,simplify,cancel_ntt,madd,mac_tree,mac_cuda,ks_multi,ntt_crt,ntt_crt_cuda}.py`。正反例覆盖同型非 canonical、multi-use、跨 affinity、late add、缺失 sidecar、流式 PT、宽度余数、D=1/2/11、u32/u64。保留 Python 引用求值器与真设备门禁分离。

### 8.2 性能预算（设计目标，未在本次执行）

先在 188Server 或固定等价主机重测。单目标以 `HEFRA_JOBS=8`、指定同一构建、单 rank SM80、D3、u32、常驻为主表；整网 `async_queues=True, pack_slabs=True, encode_route='coeff'`，16 GiB 参数上限，另列 SM70、CPU raw、预算/streaming、关闭 NVPTX 与实际默认策略。**冷**指独立空派生缓存、同样的可用 SDK 和已给定 EVK 目录，含该阶段正常重验、工具和发布；**热**指复用已验证 `.s1`/PT/slab/CUBIN，不直接返回缓存好的 `.hefra`。显式额外重载单列，Q43 另给包含该次重载的历史兼容列。供钥单列。不同 pack/publish、不同版本和 `param_store_dir=None` 不能混样。

|场景|归档前值（秒）|首个可发布目标（秒）|挑战目标（秒）|旧编译峰值 RSS → 新目标（进程树，GiB）|
|---|---:|---:|---:|---|
|单次 Q43 D3 Stage 1（含历史等价重载）|306.803|≤90|≤40|未归档，P0 测 `Q1` → ≤4 且不高于 Q1|
|单次 Q43 D3 CUDA Stage 2 SM80 / SM70|139.723 / 129.605|各 ≤45|各 ≤20|未归档 `Q2` → ≤4 且不高于 Q2|
|整网 D3 Stage 1|1,550.299|≤180|≤75|未归档 `R1` → ≤8，且目标 ≤0.70 R1|
|整网 D3 CUDA Stage 2 SM80 / SM70|655.617 / 683.012|各 ≤90|各 ≤22|未归档 `R2` → ≤8，且目标 ≤0.60 R2|
|整网 Stage 1 + 首个 SM80（分项之和）|2,205.916|≤270|≤97|串行取峰值非相加；双目标并行另测，目标 ≤12|
|整网 EVK 独立供给，8 workers|48.955 / 48.060|冷 ≤45，热验 ≤12|冷 ≤30|未归档 `RE` → ≤4 且不高于 RE|
|整网热复用：pin `.s1` → 单 SM80 重规划并校验|无同口径历史值|≤60|≤25|未归档 → ≤6；另报完全复用与重新发布的差异|

这些是工程预算，不是从旧总秒数线性外推出的保证。`P0` 若发现基线本就很低、外部工具或文件吞吐下界超预算，先公布分段数据、固定新门限并审批，不能事后静默改口径。以归档重载 14.056 s 为例，若保持原验证时间，22 s 目标只余约 8 s 给其余全部工作，所以 C1 Gate 1B、提前 spool 和去重是 C2 冲刺的前置条件。额外报告 `读写字节/实测吞吐` 下界、冷/热命中率、J=1→8 加速、串行比例、总 CPU 秒和峰值。重复大图至少 3 轮取中位数与范围，热轮至少 5 次，固定负载、同条件 A/B 交错；长任务不从三轮样本伪造 p95。每个合并点要求正确性全绿、没有未解释的编译或内存退化；未达性能目标可保留实验开关，不直接默认启用。

### 8.3 构建、Wheel 与 ABI 红线

- 维持 `MLIR_BINDINGS_PYTHON_NB_DOMAIN=hefra`、`MLIR_PYTHON_PACKAGE_PREFIX=hefra._mlir.`、唯一 `libHefraPythonCAPI`/Runtime 所有者、C++17、无 RTTI 假设。`default`、`aot-cpu`、`aot-cuda`、最小 `--dialects none --passes none`、packaged 扩展共存分别验收；不因新 Pass 引入未选的 upstream `RegisterEverything` 或强制 NVPTX。离线 CUDA 编译可要求用户显式提供 SDK/工具，不让 import、CPU 执行或预编译 Wheel 启动要求驱动。
- `AGENTS.md §5`：`python-core/layers.py::LAYERS` 仍是唯一层注册表；C++ L0 不伪装成自动发现扩展。`pyproject.toml` Python ≥3.12，现有运行依赖 Jinja2/nanobind/numpy，不加 Boost/GMP、OpenMP、外部 FFT/哈希库或 Python 运行依赖。复用 LLVMSupport、Runtime 和标准库。新 Python 文件放已有 `_native/stage1/stage2` 包，注意 `scripts/build_wheel.py` 根模块白名单；安装态不导入 `_build`、不读源码树/`.deps`/`CMakeLists.txt`、不调 cmake/ninja/git。新增安装产物必须 `COMPONENT HefraPythonModules`，RPATH 只允许合法 `$ORIGIN`，manifest 不泄漏宿主路径，保留 LLVM/MLIR 与 nanobind 许可证和 `_build_backend.py` 空壳保护。
- 默认不改 `HefraPlanResources`、`HefraBundleSection`、`HefraBundleMetadata` 或 `HefraRnsCall`，检查 C/C++ `sizeof/offsetof` 与 Python ctypes、导出符号、HDS/HVM 版本及 feature mask，动态库无新增不合规 `DT_NEEDED`，无重复 LLVM/Runtime、无 CUDA driver 强依赖。CAPI 私有结构带 version/size，未知版本失败。F4 新 feature 必须同时打通调用方显式授权与 Runtime 支持表，不能借现有 research bit。
- 实施期建议命令（**本次设计未执行**；需在授权的独立工作区按环境拆分）：

```bash
uv run --locked --with pytest python -m pytest -q tests/test_cache.py tests/test_hds_indexed.py tests/test_packaging.py
HEFRA_JOBS=4 uv run --locked hefra --build-only
HEFRA_TEST_NATIVE=1 HEFRA_JOBS=1 uv run --locked --with pytest python -m pytest -q tests/test_mlir_passes.py tests/test_stage1_native.py tests/test_stage2_cancel_ntt.py tests/test_compiler_determinism.py
HEFRA_TEST_NATIVE=1 HEFRA_JOBS=8 uv run --locked --with pytest python -m pytest -q tests/test_compiler_determinism.py
uv run --locked python scripts/build_wheel.py --verify
```

原生测试必须检查 skip 原因；`HEFRA_B473_WORK` 指向预先生成的整网夹具才运行相应归档检查；真 GPU 由独立设备验收作业设置 `HEFRA_TEST_CUDA_STAGE2=1` 等，不能用离线 mock 顶替。Runtime 独立构建 `BUILD_TESTING=ON` 后运行对应 CTest；打包链改动必跑 `tests/test_packaging.py` 与 `scripts/build_wheel.py --verify`，在无 checkout、无构建工具的干净环境实装复验。正式 Linux 发布另在 `manylinux_2_28` 经 `auditwheel repair` 认证，检查修复后的 Wheel。

### 8.4 风险与停线条件

|风险|发现信号|处置 / 责任人|
|---|---|---|
|把重复编码误算成 Python 遍历，或缓存把冷耗时藏起来|S2 去重后分段排名改变；同一 key 多次临时写|P0 每波重计，S2 先关重复生成，C1/C2 按 self time 重排，不叠乘加速比|
|数值、验证或授权悄然变宽|1 ULP 偏差、旧拒绝变通过、`Unknown` 提升、错误的 raw/slot 身份|C1/S2 立即停止默认切换；保留拒绝与重放，修复后全矩阵重测|
|Context 被缓存钉住、worker 重入或 RSS 超限|多轮 RSS 台阶上升、J=1 卡死、fd/临时文件增长|S3/I 缩 scope，S2 降并发和提前 spool；不通过增加主机内存掩盖|
|S1 破坏一次大 range 的提交优势，或同型但不可重定位|CB 数、复制、峰值、p95 上升，模板等价类过多|S1 停在 P1a；只有量化证明可赢才开 F4，绝不为达 3 万目标削弱验证|
|C3 改了匹配边界，C2 同时改布局，无法定位差异|首差从 Flow 即出现，旧 sidecar 不兼容|I 先锁原 Python Flow 喂 C2，再单开 C3，最后开 S1；按首个不一致阶段二分|
|线程数或缓存污染产物、跨 DSO ABI 泄漏|相同输入不同 SHA、原生模块重复注册、安装态回到源码构建|I 阻断合并，逐 section 定位，修正首用编号/工具链/链接；禁止白名单忽略未解释差异|

**首个里程碑的完成定义**：F0 绿色、三条 W1 任务可各自只改独占文件构建测试；能回答每轮实际跨界多少、模板编码究竟重复多少、哪一段持有主机峰值。**最终完成定义**：平铺新引擎具备可独立重放的等价证据、相同输入 1=N 字节一致、CPU/GPU 全余数一致、编译及内存预算达标、Wheel 通过；S1 是否升级 Runtime 由实测决定，不把格式升级本身当作成功。
