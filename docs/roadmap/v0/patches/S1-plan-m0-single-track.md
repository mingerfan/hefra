# S1 实施规划草案：收口 M0 单轨原生 MLIR 闭环（供跨 AI 审阅）

> **基线提交**：`origin/main` @ `b49e58d`（S0 已闭环，[P04-single-track-mlir-and-path2-scope.md](./P04-single-track-mlir-and-path2-scope.md) 生效）  
> **状态**：COMPLETED（S1a–S1e：默认 DSL/CLI 已切换至原生 MLIR → CPU HDS1/HVM1，平行影子 IR 已删除。留给 S2/S3 的 ABI 约束：v1 `param.load(i)` 加载条目 i 到固定物理资源 `2+i`；不能把不同条目轮换到同一物理槽。）

---

## 一、S1 核心目标与明确边界

### 1.1 S1 要完成什么（Done 定义）
按 P04 路线图，S1 的唯一主线是把 **M0（完整 CKKS Stage 1 + Stage 2 CPU 黄金闭环）** 彻底切到**单一原生 MLIR 轨道（`hefra._mlir` → 真 `.mlirbc` → 自描述 HVM1 `.hefra` → C++ `libhefra_runtime.so` 原生 VM）**，并**删除**平行 Stage 1/2 Python IR 与 `HVM0`：

1. **完整单轨 Stage 1（真实 `hefra._mlir` SSA）**：
   - `@fhe_func` 直接追踪生成注册的 `fhe` Dialect `ir.Module`；
   - Stage 1 规划 Pass（`nonlinear`/`poly_eval` 展开、`fhe.region` 内联、`ScalePlanner`、`reinterpret_scale`、三态数值分析、`custom_call` 路线 A/B、`stat-index` 0 字节校验）直接操作真实 `hefra._mlir` `ir.Module`；
   - C++ `hefra-verify-fhe-crypto-contract`（Gate 1A）与完整版 C++ `convert-fhe-to-rns`（补齐 `relin` / `rotate` / `conjugate` / `rescale_next`（单素数 `rescale_last` & 双素数 `rescale_basis`）/ `custom_call`）产出真实 `program.rns.mlirbc`；
   - 独立进程重载 `.mlirbc` 并通过 C++ `hefra-verify-rns-artifact`（Gate 1B）。
2. **C++ `HwQuery` 不可变快照（`S0-04`）**：
   - 实现 [HwQuery.h](../../../../include/hefra/Hardware/HwQuery.h) 的 C++ 具体类，与 [hw.py](../../../../python-core/hw.py) 共享单次 TOML 解析结果（不维护两套 TOML 校验逻辑），供 C++ Stage 2 Pass 直接查询。
3. **HVM1 规模化解除硬上限（为 M0/B1–B3 铺路）**：
   - 解除“每调用点 1 个 VM import”对 `vm.cpp` `64 imports` 上限的撞墙风险；
   - 发射器补齐活跃期寄存器复用（遵守 `vm.cpp` `64 regs/bank`、`8192 insns`、`65536 fuel` 硬上限）。
4. **完整单轨 Stage 2 CPU AOT + 自描述 HVM1 `.hefra`（M0 黄金闭环）**：
   - 真实 `rns` → `flow` → `stream` → `hal` → `vm` MLIR 降级覆盖 M0 全部算子（含 `ntt`/`intt`/`mod_up`/`key_switch_inner`/`mod_down`/`rescale_last`/`rescale_basis`/`encode_ckks`/`automorphism`/`drop_limbs`、明文混合编码路线选择、N 槽排程判环、Arena 静态打包、`PARAM_INDEX` 外部 EVK/PT/RAW 挂载）；
   - CPU 侧内嵌 PIC `.so`（`HefraCpuExportTable`）执行全部逐元素融合核与重算子核；
   - **M0 黄金样例 `x^4 + x`、旋转/共轭、BSGS 风格旋转累加、`fhe.nonlinear`、路线 B `u32` 双素数与 `u64` 单素数**在删掉 `model.s1/` 后的隔离进程中经 `hefra_session_open(..., deployments=NULL / mounts-only)` 原生运行，并与独立大整数 Oracle 逐位一致。
5. **切换 CLI 并删除平行影子 IR**：
   - `hefra compile`（[cli.py](../../../../python-core/cli.py)）与默认 `hefra.dsl` 切到单轨原生 MLIR；
   - 删除 [stage1/ir.py](../../../../python-core/stage1/ir.py)、[stage2/ir.py](../../../../python-core/stage2/ir.py)、[dsl/_reference.py](../../../../python-core/dsl/_reference.py)、旧 `HVM0` 编解码与字符串级 `parse_mlir`/`print_mlir`；清理过渡性的 `single_track.py` 命名，收敛为正式编译器模块。

### 1.2 S1 明确**不做**什么（防范围蔓延）
- **不做** GPU `.cubin` 重算子拆核、CUDA `vm.initializer` 常驻表派生与真实 `.cu` 扩展 `--cubin` 审计（归 **S2 / M1**）；
- **不做** `c_api.cpp` 多队列异步重叠时间线与 B1–B3 从 `runtime_bridge.py` 切换到 GPU HVM1（归 **S3 / M2**，因此 S1 暂保留 `runtime_bridge.py` 作为 B1–B3 硬件基线直至 S3 退场）；
- **不做** GPU NVPTX 逐元素代码生成（P04 明确为 v0 可选增量）；
- **不做** NCCL 后端（P01 明确 deferred）与 Bootstrapping（`boot` 分支独立演进）。

---

## 二、需审阅拍板的 4 项核心架构决策

以下 4 个设计点直接决定 S1 的接口稳定性和 S2/S3 复用度，请审阅时重点把关：

### 决策 1：未规划态 `fhe.ct` / `fhe.pt` 的原生 MLIR 类型表示
**现状冲突**：[FHEDialect.td](../../../../include/hefra/Dialect/FHE/FHEDialect.td#L22-L31) 与 [FHEDialect.cpp](../../../../src/Dialect/FHE/FHEDialect.cpp#L67-L152) 目前要求 `!fhe.ct` / `!fhe.pt` 在构造时即带有非负 `int32_t level` 与正有限 `f64 scale`，且算子 Verifier 立即强制 `level` 与 `scale` 逐位匹配。但用户 `@fhe_func` 源码阶段（如 `x * x + x`、`fhe.relu(x)`、`fhe.encode(raw)`）并不手写每步的 `level`/`scale`，必须由 Stage 1 `ScalePlanner` 推导并插入 `relin`/`rescale_next`/`mod_drop`/`reinterpret_scale`。

- **方案 A（推荐）**：在 `FHEDialect.td` 中将 `FHE_Ct` / `FHE_Pt` 的 `level`（`OptionalParameter<std::optional<int32_t>>`）与 `scale`（`OptionalParameter<::mlir::FloatAttr>`）设为可选参数（未规划态省略，如 `!fhe.ct<ctx=@ctx, keyset=@ks, ncomp=2>`）：
  - ODS Verifier 始终校验 `ctx`/`keyset`/`ncomp`（2 或 3），仅当操作数与结果均已定型时检查 `level`/`scale` 匹配；若参数存在则立即检查非负与正有限 `f64`；
  - **C++ Gate 1A（`hefra-verify-fhe-crypto-contract`）** 严格拒收任何未定型（`!level || !scale`）的 `fhe.ct`/`fhe.pt`，并新增拒收未展开的 `fhe.poly_eval`（当前 [VerifyFheCryptoContract.cpp](../../../../src/Transforms/VerifyFheCryptoContract.cpp#L17) 只拒收了 `NonlinearOp`/`RegionOp`/`BootstrapOp`，遗漏了 `PolyEvalOp`）；
  - **优点**：从 `@fhe_func` 追踪第一行起就是 100% 原生注册 MLIR，L2 C++ Pass 既可在规划前改写高层算子，也可在规划后/Gate 1A 前改写定型算子；完全忠实于 `02-ir-spec.md`。
- **方案 B（备选）**：保持 `FHE_Ct`/`FHE_Pt` 始终必填 `level`/`scale`，前端 trace 期间先保留轻量 Python AST 或引入 `fhe.unplanned_ct`，到 `ScalePlanner` 再物化为 `fhe.ct`。
  - **缺点**：实质又引入一层未注册/过渡 IR，L2 C++ Pass 无法在规划前直接改写源码图。

> **审阅确认项 1**：是否确认采用 **方案 A**？

---

### 决策 2：突破 `vm.cpp` `64 imports` 与 `64 registers` 硬上限的执行计划编码
**现状瓶颈**（从 [vm.h](../../../../runtime/include/hefra_rt/vm.h#L88-L91) 与 [c_api.cpp](../../../../runtime/src/c_api.cpp#L291-L315) 实证发现）：
- `vm.cpp` 存在硬上限：**64 imports**、**64 regs/bank**、**8192 insns/module**、**65536 fuel/invoke**；
- S0 中每个 `flow.dispatch` 调用点都生成独立 `EXEC_META` 与独立 VM import（`hal.dispatch.6.0`, `hal.dispatch.7.0`, ...）；
- `x^4 + x` 的完整 RNS 图已有 ~30–50 次 dispatch，B1 BSGS 有 ~80+ 次，B3 ResNet-20 有数千次，**1-import-per-site 在 M0 稍复杂图就会直接撞破 64 imports 上限**；
- 同时 `_single_track_emit.py` 当前单调递增分配寄存器，超过 64 条指令即爆寄存器。

**拟定方案（前向兼容 S0 且直接服务 S2/S3）**：
1. **解耦“可执行镜像（`EXEC_META`）”与“静态调度点表（`HDS1` / 扩展 `HCL`）”**：
   - 每个唯一编译产物（`.so` 或未来 `.cubin`）只对应 **1 个 `EXEC_META`**（可含多个 `kernel_ordinal` 入口，例如一个 CPU `.so` 同时导出所有逐元素核与重算子核）；
   - 在 `PLAN_META` 中新增可选字段 `"dispatch_table_id": u32`（引用专属 `RODATA` 中的紧凑小端 **`HDS1`（Hefra Dispatch Schedule v1）** 记录），顺序存储静态调度点 `site_id = 0 .. M-1`（上限如 16384）：
     - 每个 `site` 显式编码：`(exec_meta_id, kernel_ordinal, rank, queue, grid[3], block[3], shared_bytes, constant_count, bindings[], entry_name)`（并在 S3 无缝扩展 `wait_mask` / `signal_slot`）；
   - `hefra_session_open` 在打开时对全部 `M` 个 `site` 执行与当前 `load_code` 完全一致的**静态 dry-run 校验**（入口名匹配、格式/对齐/越界/别名、目标哈希、必传可信 `bundle_sha256`、`deployments=NULL` 或 mounts-only）；
   - VM 仅注册少量固定 builtin（**与图规模无关，恒定 $\le 12$ 个 import**）：
     - `hal.dispatch(i64 site_id)`（0 常量核，覆盖绝大多数静态核）；
     - `hal.dispatch_c1(i64 site_id, i64 c0)` / `hal.dispatch_c2` / `hal.dispatch_c4`（按需少量定长常量核，或从 `RODATA` 绑定只读常量）；
     - `hal.dispatch_range(i64 start_site, i64 count)`（可选：对连续无分支静态调度段批量提交，直接把 ResNet-20 的数千次调用压成几十条 VM 指令，同时解决 `8192 insns` 与 `65536 fuel` 预算，每次内部仍逐条执行已验证的 `s.ops[site]`！）；
   - 保留 S0 的 `HCL1` + `hal.dispatch.<exec>.<k>` 兼容（或直接统一升级并同步更新 `test_session_cpu.cpp`，建议在 S1 直接统一为单一 `HCL2`/`HDS1` 机制以避免维护两套 CPU 调度协议！）。
2. **HVM1 寄存器活跃期复用（Linear-Scan Liveness Allocator）**：
   - 在 `vm` → `HVM1` 发射器中按 SSA 最后一次使用（last-use）回收 `i64` 与 `ref` 寄存器槽位（释放 `ref` 前显式发出 `HEFRA_VM_RELEASE` 防止引用滞留）；
   - 支持常量池复用（`RODATA` + 复用低频常量寄存器）与 `vm.call` 私有子函数拆分（HVM1 已原生支持最多 32 个 `vm.func` + `HEFRA_VM_CALL` + `HEFRA_VM_REPEAT`！）。

> **审阅确认项 2**：
> - 是否同意在 S1 就引入 **`PLAN_META.dispatch_table_id`（`HDS1`）+ `hal.dispatch(site_id)` / `hal.dispatch_range(start, count)`**，直接取代 S0 的 `1-import-per-site`？
> - `hal.dispatch_range` 是否会削弱任何安全/审计边界？（注：区间内每个 `site` 在 `session_open` 已 100% 静态校验，且仍计入 `dispatch_submissions` 与受控执行预算，不会绕过 allowlist。）

---

### 决策 3：M0 CPU 重算子在自描述 `.hefra` 中的落盘与调度方式
**现状**：
- S0 仅把逐元素 `{poly_add, poly_sub, poly_neg}` 编译进内嵌 PIC `.so`；
- M0 需要完整执行：`poly_mul`, `poly_madd`, `drop_limbs`, `automorphism`, `ntt`, `intt`, `mod_up`, `key_switch_inner`, `mod_down`, `rescale_last`, `rescale_basis`, `encode_ckks`（且同时支持 `canonical_u64_le` 单素数与 `canonical_u32_le` 路线 B 双素数！）；
- [rns_cpu.cpp](../../../../runtime/src/rns_cpu.cpp) 已经实现了全部上述 RNS/NTT/KeySwitch/Rescale 核并通过 Oracle 逐位对拍。

**拟定方案**：
- **统一走 `HefraCpuExportTable` + `hal.dispatch`**（绝不把 RNS 数学核做成 VM builtin 旁路！遵守 `04-runtime-spec.md` 与 P04 §1.3）；
- Stage 2 CPU 后端对当前 Plan 编译 **1 个内嵌 PIC `.so`**（放进唯一 `CPU_ELF` 段），该 `.so` 的 `HefraCpuExportTable` 导出：
  1. 由真实 MLIR `flow.executable` 降级生成的全部融合逐元素核（含 `add/sub/neg/mul/madd/drop_limbs/automorphism`，`u64` 用 `__uint128_t` 精确取模，`u32` 用 `uint64_t`）；
  2. Plan 实际用到的重算子核入口（`ntt`/`intt`/`mod_up`/`key_switch_inner`/`mod_down`/`rescale_last`/`rescale_basis`/`encode_ckks`），直接复用提取后的**单头文件/共享核心源码**（将 `runtime/src/rns_cpu.cpp` 中的纯无状态算术/NTT/CRT 算法抽为 `runtime/include/hefra_rt/rns_cpu_kernels.h` 或由编译工具链编译成 `HefraCpuExportTable` 导出入口，绑定编译期确定的 `N`、素数表与预计算常量表，并通过 `bindings[]` 显式接收 arena 输入/输出 + workspace + `ParamStore` slot 指针！）；
- **关键校验收益**：
  - 所有重算子均显式声明自己的 `workspace` 绑定跨度与 `RO`/`RW` 权限，受 `c_api.cpp` 统一的别名/对齐/越界/格式校验保护；
  - `model.s1/` 删除后，单 `.hefra` + 受控 `ParamStore`（若有外部 EVK/PT/RAW）即可独立运行，零外部编译依赖、零 Python 运行时回调。

> **审阅确认项 3**：将 `rns_cpu.cpp` 里的纯 C/C++ RNS 核抽成可被 standalone runtime 与离线 CPU `.so` 代码生成器共同复用的无依赖核实现（同时保留 `HefraCpuExportTable` 严格 C ABI 包装），避免维护两套 NTT/CRT 算术实现，是否认可？

---

### 决策 4：旧平行 IR 下线节奏与非原生单测分层
**现状**：仓库现有 240 个非原生单测覆盖了 `stage1/ir.py`、`stage2/ir.py`、`cli.py`（它们刻意零导入 `hefra._mlir` 以便无 LLVM 机器秒跑）。一旦按 P04 删除平行 IR，编译器管线本身**必须**依赖已构建的 `hefra._mlir`。

**拟定方案**：
- **S1a–S1d 期间**：旧 `stage1/ir.py` & `stage2/ir.py` 暂留在仓库中作为**差分对照基线**（新建或迁移到原生 MLIR 的模块独立通过 `HEFRA_TEST_NATIVE=1` 验收，绝不互相 import，杜绝双向适配器）；
- **S1e 正式切换与清理**：
  1. `hefra.dsl` 与 `hefra compile`（`cli.py`）统一切换至原生 MLIR 单轨实现；
  2. 删除 `python-core/stage1/ir.py`、`python-core/stage2/ir.py`、`python-core/dsl/_reference.py`、旧 `HVM0` 编解码与文本 MLIR `parse_mlir`/`print_mlir`；将 `single_track.py` 整合入正式 `stage1` / `stage2` / `cli`；
  3. 测试明确分为两层（写进 `README.md` 与测试文件头）：
     - **纯 Python 无 MLIR 层（本地轻机秒跑）**：`test_oracle.py`, `test_hw.py`, `test_v0_invariants.py`, `test_extensions.py`, `test_packaging.py`, `test_launcher.py`, `test_cache.py`；
     - **原生 MLIR 单轨层（`HEFRA_TEST_NATIVE=1`，`qdai` 必跑）**：`test_dialects.py`, `test_mlir_passes.py`, `test_native.py`, `test_hw_cpp.py`, `test_stage1_native.py`, `test_stage2_native.py`, `test_cli_e2e_native.py`, `test_m0_golden.py`, `test_single_track_demo.py`。

> **审阅确认项 4**：是否在 `S1e` 一次性彻底删除 `stage1/ir.py`、`stage2/ir.py`、`dsl/_reference.py` 与 `HVM0`？（而不是长期保留兼容层）

---

## 三、S1 子切片拆解、并行编排与验收门禁

S1 拆分为 **5 个小步快跑、独立验证、独立 commit+push 的子切片**；其中 **S1a** 与 **S1b**、以及 **S1c** 与 **S1d 的运行时部分** 高度正交，可开独立 `git worktree` 并行推进。

```mermaid
flowchart LR
  S1a["S1a: FHE可选类型 + C++完整fhe->rns + Gate 1A补全"]
  S1b["S1b: C++ HwQuery(S0-04) + 运行时HDS1调度表与hal.dispatch(site_id)"]
  S1c["S1c: 原生MLIR Stage 1规划器与.s1落盘/缓存"]
  S1d["S1d: 原生MLIR Stage 2规划 + CPU完整AOT + HVM1寄存器复用 (M0黄金闭环)"]
  S1e["S1e: CLI/DSL切单轨 + 删除平行IR与HVM0 + 更新验收矩阵"]

  S1a --> S1c
  S1b --> S1d
  S1c --> S1d
  S1d --> S1e
```

### 切片 S1a：原生 FHE/RNS 底座补全（C++ MLIR 侧）
- **改动文件**：
  - [include/hefra/Dialect/FHE/FHEDialect.td](../../../../include/hefra/Dialect/FHE/FHEDialect.td)、[src/Dialect/FHE/FHEDialect.cpp](../../../../src/Dialect/FHE/FHEDialect.cpp)：`FHE_Ct`/`FHE_Pt` 支持可选 `level`/`scale`（方案 A）；
  - [src/Transforms/VerifyFheCryptoContract.cpp](../../../../src/Transforms/VerifyFheCryptoContract.cpp)：Gate 1A 强制所有 `fhe.ct`/`fhe.pt` 具备具体 `level` 与 `scale`，并拒收未展开的 `fhe.poly_eval` 与缺少合法契约的 `fhe.custom_call`；
  - [src/Transforms/Passes.cpp](../../../../src/Transforms/Passes.cpp)：补全 `convert-fhe-to-rns` 支持 `fhe.relin`、`fhe.rotate`（遵循 `RNSDialect.cpp` switch-first `s -> inv_sigma_s` + `automorphism`）、`fhe.conjugate`、`fhe.rescale_next`（自动按 `basis_at_level` 差集选 `rns.rescale_last` 或 `rns.rescale_basis`）、`fhe.custom_call`（路线 B `rns.opaque_call` 校验与路线 A 模板对接）；
  - [tests/test_dialects.py](../../../../tests/test_dialects.py)、[tests/test_mlir_passes.py](../../../../tests/test_mlir_passes.py)：新增上述全部算子正向/负向与 `.mlirbc` 跨进程 Gate 1B 单测。
- **验收门禁**：`qdai` 上 `test_dialects.py` + `test_mlir_passes.py` + `test_single_track_demo.py` 全绿；`relin`/`rotate`/`conjugate`/`rescale_next`（单素数 + 双素数）经 `convert-fhe-to-rns` 后全部通过 C++ Gate 1B。

### 切片 S1b：C++ `HwQuery`（`S0-04`）+ 运行时自描述 `HDS1` 调度表与 `hal.dispatch(site_id)`（可与 S1a 并行）
- **改动文件**：
  - 新增 `src/Hardware/HwQuerySnapshot.cpp` 与 Python/CAPI 绑定：实现 [HwQuery.h](../../../../include/hefra/Hardware/HwQuery.h) 全部纯虚接口，直接接收 [hw.py](../../../../python-core/hw.py) 验证后的不可变快照（严格遵守无隐式转发、未标定代价返回 `+inf`）；
  - [runtime/include/hefra_rt/bundle.h](../../../../runtime/include/hefra_rt/bundle.h)、[runtime/src/bundle.cpp](../../../../runtime/src/bundle.cpp)、[runtime/src/c_api.cpp](../../../../runtime/src/c_api.cpp)：
    - 定义并校验 `PLAN_META.dispatch_table_id` → 专属 `RODATA` 中的 `HDS1`（支持 1 `EXEC_META` 多 `kernel_ordinal`、最多 16384 个静态调度点、可选 `ParamStore` slot 资源号 `>= 2`、严格边界/格式/对齐/入口名/目标哈希校验）；
    - 注册固定数量 VM builtin：`hal.dispatch(site_id)`、`hal.dispatch_c1..c4`、`hal.dispatch_range(start, count)`（总 import 数恒定 $\le 12$，不再受 `64 imports` 限制）；
    - 同步更新 [04-runtime-spec.md](../../../../docs/roadmap/v0/04-runtime-spec.md)；
  - [runtime/tests/test_session_cpu.cpp](../../../../runtime/tests/test_session_cpu.cpp) & 新增 `tests/test_hw_cpp.py`：测试 >100 个 dispatch 点的单 `.hefra` 自描述执行（验证远超旧 64-import 上限）、越界 `site_id` / 篡改 / 缺少 `bundle_sha256` 拒载，以及 C++ `HwQuery` 与 `hw.py` 100% 一致性测试。
- **验收门禁**：`qdai`（A800）与 `188Server`（3×V100）`runtime/` CUDA CTest 全绿；`test_hw_cpp.py` 与 `build_wheel.py --verify` 全绿。

### 切片 S1c：Stage 1 完整规划器迁移至真实 `hefra._mlir`
- **改动文件**：
  - 扩充 [python-core/dsl/native.py](../../../../python-core/dsl/native.py)：支持 `@fhe_func` 完整源码语法（`add/sub/neg/mul/square/pow/plain/rotate/conjugate/const_raw/encode/poly_eval/nonlinear/relu/gelu/silu/exp/inv_sqrt/region/custom_call/bootstrap` 及 `@host_pipeline`）直接构建注册 `fhe` Dialect `ir.Module`；
  - 将 [python-core/stage1/passes.py](../../../../python-core/stage1/passes.py)、`nonlinear.py`、`custom_call.py` 的规划逻辑迁移为直接读写真实 `hefra._mlir` `ir.Module`（新模块如 `stage1/native_pipeline.py`，完成后在 S1e 取代旧实现）：
    - `fhe.nonlinear` 配方展开与 `fhe.poly_eval` BSGS/Paterson-Stockmeyer 展开；
    - `fhe.region` 内联；
    - `ScalePlanner`（单素数 `u64` & 双素数 `u32` 路线 B、`relin`/`rescale_next`/`mod_drop`/`reinterpret_scale` 自动插入，写出具体 `level`/`scale`）；
    - 三态数值分析（`Verified` / `Unknown` / `Unsafe`）；
    - L2 外部 C++ Pass 挂载点（规划前 / Gate 1A 前）；
    - 调用 C++ Gate 1A → C++ `convert-fhe-to-rns` → 写真实 `program.rns.mlirbc` + `stat-index`（0 字节读盘）+ `manifest.json` + 内容寻址缓存（复用 [cache.py](../../../../python-core/cache.py)）。
  - 新增 `tests/test_stage1_native.py`：覆盖 `x^4 + x`、`reinterpret_scale`、三态分析、`fhe.nonlinear`、`custom_call` 路线 A/B、`stat-index` 0 字节校验、L2 C++ Pass 实改与跨进程 `.mlirbc` 重载 Gate 1B。
- **验收门禁**：`qdai` 上 `HEFRA_TEST_NATIVE=1` 全部 Stage 1 场景（含 `u64` 单素数 & `u32` 双素数）与独立大整数 Oracle 数学语义逐项对拍通过。

### 切片 S1d：Stage 2 原生 MLIR 规划 + 完整 CPU AOT + HVM1 寄存器复用（达成 M0 单轨黄金闭环）
- **改动文件**：
  - 将 `runtime/src/rns_cpu.cpp` 中的无状态 RNS/NTT/KeySwitch/Rescale/Encode 算法抽取为可复用核心头文件 `runtime/include/hefra_rt/rns_cpu_kernels.h`（同步打入 wheel `include/hefra/` 或编译时包含，standalone runtime 与 CPU AOT 共用同一份实现）；
  - 将 Stage 2 规划逻辑（[sharding.py](../../../../python-core/stage2/sharding.py)、[encode_plan.py](../../../../python-core/stage2/encode_plan.py)、[scheduler.py](../../../../python-core/stage2/scheduler.py)、Arena 打包、`PARAM_INDEX` 生成）迁移为直接操作真实 `rns` → `flow` → `stream` → `hal` → `vm` MLIR `ir.Module`（并复用 C++ `hefra-flow-fuse-pointwise` 与 C++ `HwQuery`）；
    - 保留多卡放置规划与 `8x_u32` 溢出校验、混合编码路线（`raw`/`coeff`/`pt`）、N 槽排程与判环、静态 Arena 打包；
  - 升级 CPU 代码生成器与 HVM1 发射器：
    - 从真实 `flow.executable` + 重算子 op 生成单个内嵌 PIC `.so`（含 `HefraCpuExportTable`）；
    - HVM1 发射器支持 **活跃期寄存器复用**（线性扫描 + 及时 `HEFRA_VM_RELEASE`）、`HDS1` 调度表与 `hal.dispatch` / `hal.dispatch_range`、`PARAM_INDEX` + `param.load`；
  - 新增 `tests/test_m0_golden.py`（三进程隔离验收）：
    - 在隔离 Wheel 环境中编译并部署：① `x^4 + x`（`u64` 与 `u32` 双素数）；② 旋转/共轭 + 密文乘明文 + `const_raw` 外部权重（走 `ParamStore` 0 字节校验挂载）；③ 含 `fhe.nonlinear`（如二次近似激活）与 L2 C++ Pass 改写 + L1 `ext_hefra_host_summary_l2_stats` 混合调用；
    - 全部在删除 `model.s1/` 且 `PATH=""` 的独立进程中经 `libhefra_runtime.so` 原生 HVM1 执行，输出密文逐位对拍独立大整数 Oracle，且检查 `live_allocations == 0`、`validation_bytes_read == 0`。
- **验收门禁**：`qdai` `HEFRA_TEST_NATIVE=1` `test_m0_golden.py` 全绿；`188Server` 与 `qdai` `runtime/` CTest 7/7 全绿；`build_wheel.py --verify` 全绿。

### 切片 S1e：CLI/DSL 正式切换 + 删除平行影子 IR & `HVM0` + 矩阵更新
- **改动文件**：
  - [python-core/cli.py](../../../../python-core/cli.py) 与 [python-core/dsl/__init__.py](../../../../python-core/dsl/__init__.py) 切到原生单轨实现；
  - **删除**：`python-core/stage1/ir.py`、`python-core/stage2/ir.py`、`python-core/dsl/_reference.py`、`python-core/stage2/fusion.py`、旧 `HVM0` 代码路径与 `python-core/codegen/cpu_codegen.py`（S1 时暂留 `cuda_codegen.py` 与 `runtime_bridge.py` 作 S2/S3 迁移对照；现已全部退休，旧 `python-core/codegen/` 包不再打包，CUBIN 审计使用 `check_extension.py`）；
  - 收敛 `python-core/single_track.py` / `_single_track_*.py` 至正式 `stage1`/`stage2` 模块，保留 `tests/test_single_track_demo.py` 通过；
  - 更新 [acceptance_matrix.md](./acceptance_matrix.md)（`S0-04`、`M0-01`、`M0-02`、`M0-03` 单轨发布路径全部转 **PASS**）与 `README.md` 测试分层说明。
- **验收门禁**：
  - 静态守卫测试确认仓库 `python-core/` 不再存在 `HVM0`、`stage1/ir.py`、`stage2/ir.py` 或文本级 `parse_mlir`；
  - 本地无 MLIR 纯 Python 回归全绿；
  - `qdai` 全量 `HEFRA_TEST_NATIVE=1` + `runtime/` CUDA CTest + `build_wheel.py --verify` 全绿；
  - `188Server` 3×V100 `runtime/` CUDA CTest 全绿。

---

## 四、S1 完成后验收矩阵预期跃迁

| 验收 ID | 当前单轨发布路径状态 | S1 完成后预期 |
| :--- | :--- | :--- |
| `S0-04`（C++ `HwQuery`） | PENDING | **PASS** |
| `M0-01`（6 Dialect + 完整 C++ `fhe→rns` + 删平行 IR） | PENDING | **PASS** |
| `M0-02`（Stage 1 完整规划 on 真 MLIR） | PENDING | **PASS** |
| `M0-03`（Stage 2 + CPU AOT + 自描述 HVM1 黄金闭环） | PENDING | **PASS** |
| `M1-01` / `M1-02` / `M2-01` / `B1–B3` | PENDING | 留待 **S2 / S3**（届时直接复用 S1 的 `HDS1`、寄存器复用与原生 Stage 1/2） |

---

## 五、主要风险与规避措施

1. **RNS `rns_cpu_kernels.h` 引入 C++ ABI 膨胀或编译耗时**：
   - **规避**：CPU AOT 生成的 `.so` 仅包含当前 Plan 实际使用的核入口，纯 C11/无异常/无 STL 依赖（`-fno-exceptions -fvisibility=hidden -march=x86-64`），编译耗时控制在 <0.5s，且与 `runtime/src/rns_cpu.cpp` 共用同一核心公式，不产生双份算术漂移。
2. **MLIR Python 绑定缺少自定义类型字段读取器**：
   - S0 已观察到 `hefra._mlir` 尚未为 `!rns.ct`/`!rns.poly`/`!fhe.ct` 暴露专用 Python 字段访问器，靠有限正则读类型文本。
   - **规避**：在 **S1a** 中直接通过 `RegistrationCAPI` / nanobind 暴露少量只读类型/属性辅助查询（如 `fhe_ct_info(type)`、`rns_poly_info(type)`、`rns_ct_info(type)`、`rns_evk_info(type)`），彻底消除 Python 侧解析类型字符串的脆弱性！
3. **双素数 `u32`（路线 B）与单素数 `u64` 的 `rescale_next` 语义差异**：
   - `u32` 路线 B 每级丢弃 2 个素数，必须走 `rns.rescale_basis`；单素数丢弃末尾 1 个素数，走 `rns.rescale_last`。
   - **规避**：在 **S1a** `convert-fhe-to-rns` 与 **S1d** `test_m0_golden.py` 同时把 `u64` 单素数与 `u32` 双素数作为必过用例，全部与大整数 Oracle 逐位对拍。
4. **`HDS1` 扩展到 S2/S3 GPU/多卡时的二进制兼容**：
   - **规避**：`HDS1` 头部显式带 `version=1` 与 `flags`，每个 `site` 预留 `rank`、`wait_fence`/`signal_fence` 或可扩展段尾，确保 S2（CUDA `.cubin`）与 S3（多卡异步多队列）无需推翻重写 `HDS1` 解析器。
