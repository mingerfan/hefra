# P04. 单轨原生 MLIR 收口方案（Path 2）与 NVPTX 可选能力裁决

> 本 Patch 取代并废止已删除的旧 `P00-implementation-staging.md`。

## 动机

前期为快速验证数学正确性与真机多卡算子，仓库形成了三套脱节路径：
1. **原生 C++ MLIR 侧**（6 套 ODS Dialect + 4 个基础 Pass）仅在独立单测中运行；
2. **Python 平行编译器侧**（`stage1/ir.py`、`stage2/ir.py`、`codegen/`、`cli.py`）使用自定义 `@dataclass` IR 与 `HVM0` 规划包，未调用 `hefra._mlir`；
3. **B1–B3 真机基准侧**通过 `runtime_bridge.py` 同步调用 `hefra_rns_cuda()`，绕过了 MLIR 与 C++ HVM1 VM。

同时，原文 `03-lowering-spec.md §3.5` 将 GPU 逐元素 NVPTX 生成写为标准分支，而 `README.md` 与 `05-compiler-system-spec.md §六 M1` 则将其写为“可选 `NVPTX` 生成逐元素核”，存在轻微表述分歧。

## 修订与收口裁决（Path 2：一个 MLIR 编译器，不强求全 C++ 语言）

### 1. 绝不妥协的 5 条单轨核心红线（严守原文，不打折）
1. **唯一可执行 IR 为注册的原生 MLIR**：从 `hefra.dsl` 追踪起即构造真正的 `hefra._mlir` `ir.Module`（6 套原生 Dialect），Stage 1 落盘真 `.mlirbc`，Gate 1B 跨进程重载后校验。L2 `benchmarks/` 中通过 `Extension.h` 注册的 C++ MLIR Pass 必须能真实改写最终执行的程序。现有 `stage1/ir.py` / `stage2/ir.py` 平行 SSA 图、`HVM0` 与 `runtime_bridge.py` 明确降级为 **Reference / 迁移对照路径**，按切片逐层删除，绝不维护永久双向适配器。
2. **进程唯一 `HefraHostFnRegistry` + C++ `HwQuery`**：消除 `src/Runtime/HostFnRegistry.cpp` 与 `runtime/src/vm.cpp` 的双表分裂，统一由 Runtime 拥有唯一注册表、`HefraPythonCAPI` 链接共享同一份实现；补齐 `include/hefra/Hardware/HwQuery.h` 的 C++ 不可变快照实现（与 `python-core/hw.py` 共享单次 TOML 解析结果）。
3. **自描述 HVM1 `.hefra` 与统一 Dispatch ABI**：补齐 `.hefra` 自身序列化计划（kernel launch 几何、资源/偏移/长度/format 绑定、per-rank 资源与 collective 操作数），部署端打开 `.hefra` 时仅传信任策略、设备绑定与不可变 `ParamStore` 挂载，**不得**要求调用方在 C 结构体里重建编译器调度；重算子与扩展核统一走 Dispatch ABI（`.cubin` / CPU `.so`）由 VM `hal.dispatch` 调度。
4. **异步多队列与 `vm.initializer`**：将编译后的 `wait/signal` 依赖边真正接到 `fence.cpp` 的多队列事件池，消除 `c_api.cpp` 单 `State::last` 串行化，并通过 `vm.initializer` 派生常驻表；HVM1 发射器支持活跃期寄存器复用与可复用 import（遵守 `vm.cpp` 64 寄存器 / 64 import / 8192 指令 / 65536 fuel 硬上限）。
5. **真实 `.cu` 扩展审计与发包认证**：至少一个真实 `.cu` 扩展走通 `extensions.cmake.j2` 的离线 `--cubin` 编译与 sidecar 审计；对外发包前完成 `manylinux_2_28` `auditwheel repair` 与干净安装验收。

### 2. 明确采纳的 2 项务实边界（消除过度工程）
1. **Pass 语言按 05-spec §5 混合分工**：规划与启发式选择（展开、ScalePlanner、三态数值分析、放置、编码路线决策、N 槽排程选择）继续用 Python **直接操作真实 `hefra._mlir` SSA**；结构 Gate 1A、受信 `fhe→rns` 转换、重载 Gate 1B、ABI/Provider 校验与最终调度/打包验证留在 L0 C++。仅按实测编译耗时瓶颈按需 Hoist 到 C++。
2. **GPU 逐元素 NVPTX 生成明确为 v0 可选能力**：统一收敛 `03-spec §3.5` 与 `README` / `05-spec §六`——
   - **必选**：CPU 侧由真实 MLIR `flow.executable` 降级生成 PIC `.so`（含 `HefraCpuExportTable`）；GPU 侧对支持算子以受审离线 `.cubin` 经 `hal.dispatch` 严格 AOT 调度；
   - **可选增量**：GPU 侧融合逐元素体经 `MLIR → NVVM → NVPTX → ptxas` 生成 `.cubin`（不支持的融合必须合法拆分或拒编）；Python 字符串拼 CUDA 源码仅作迁移期差分测试夹具，不作为永久后端。

## 推进顺序（先用极瘦切片验明正身）
1. **S0 单轨垂直验证 Demo**：真 `hefra._mlir` 构造 `add/neg` → 挂真实 L2 C++ Pass 改写 → 真 `.mlirbc` 落盘与跨进程 Gate 1B → 真 `flow/stream/hal/vm` + 内嵌 CPU ELF `.so` → 自描述 HVM1 `.hefra`（删 `.s1/` 后独立进程无外部部署结构体运行）+ 同 VM 内解析调用 Wheel 注册的 `ext_hefra_host_summary_l2_stats`；
2. **S1 收口 M0**（规划器迁真 MLIR、补全 C++ `fhe→rns`、删平行 Stage 1/2 IR）；
3. **S2 收口 M1**（重算子拆成显式 `.cubin` + workspace + `vm.initializer` + 真 `.cu` 扩展）；
4. **S3 收口 M2 与 B1–B3 切换**（多队列异步重叠时间线 + 编译态 HVM1 跑通 B1–B3）。

## 影响条款
- 废止旧 `P00-implementation-staging.md`；
- 澄清 `03-lowering-spec.md §3.5` 中 GPU NVPTX 生成与 `README.md` / `05-compiler-system-spec.md §六` 对齐为可选能力；
- 细化 `04-runtime-spec.md §一` 明确 `.hefra` 自描述执行计划记录边界。
