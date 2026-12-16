# Hefra v0 验收追踪矩阵（严格区分三栏，拒绝假绿）

按 [P04-single-track-mlir-and-path2-scope.md](./P04-single-track-mlir-and-path2-scope.md) 严格将验收状态拆为三栏：
- **组件通过（Component）**：独立单元测试 / 独立 Dialect / 独立 Runtime / 平行原型通过；
- **硬件基线通过（Bridge/HW）**：通过独立 `runtime/` CTest 或 `runtime_bridge.py` 在真机 A800 / 3×V100 跑通；
- **单轨发布路径通过（Shipping Path）**：真正经由 **原生 MLIR (`hefra._mlir`) → `.mlirbc` → 自描述 HVM1 `.hefra` → C++ `libhefra_runtime.so` 原生 VM** 端到端闭环通过（仅此栏决定 v0 正式发布）。

## 一、单轨底座与架构收口（P04 S0–S3）
| ID | 条目 | 组件 | 硬件基线 | 单轨发布路径 |
| :--- | :--- | :--- | :--- | :--- |
| S0-01 | 唯一进程级 `HefraHostFnRegistry`（删除 `HostFnRegistry.cpp`，唯一 owner `runtime/src/vm.cpp`，Wheel 安装 `libhefra_runtime.so` + `$ORIGIN` RPATH + 无 CUDA 依赖，`build_wheel --verify` 与原生 VM 均验证解析调用） | **PASS** | **PASS** (`qdai` Wheel & ELF audit) | **PASS** |
| S0-02 | 自描述 HVM1 `.hefra`（`EXEC_META.cpu_launch_id` → `HCL1` RODATA，`hefra_session_open(..., deployments=NULL)` 直接校验/加载内嵌 CPU ELF，零外部部署结构体） | **PASS** | **PASS** (`test_session_cpu` A800 & 3×V100 7/7) | **PASS** |
| S0-03 | 极瘦单轨 CPU 垂直 Demo（`tests/test_single_track_demo.py`）：真 `hefra._mlir` → L2 `bench-single-track-neg-opt-fold` → Gate 1A & `hefra-convert-fhe-to-rns` → 真 `.mlirbc` 重载 & Gate 1B → `flow/stream/hal/vm` + PIC CPU ELF → 删 `model.s1/` 后 `PATH=""` 独立进程原生 HVM1 执行（`u32`/`u64` 逐位一致 Oracle + 同 VM 内执行 L1 `ext_hefra_host_summary_l2_stats`） | **PASS** | **PASS** (`qdai` 3-process wheel test, 44/44 native pytest) | **PASS** |
| S0-04 | C++ `HwQuery` 不可变快照实现（`HwQuerySnapshot` + `HwQueryCAPI`，与 `python-core/hw.py` 共享单次 TOML 解析，3 套目标 TOML 全量一致性校验） | **PASS** | **PASS** (`qdai` `test_hw_cpp` & Wheel) | **PASS** |

## 二、W0 / M0 / B0：底座、Stage 1 与 CPU 黄金闭环
| ID | 条目 | 组件 | 硬件基线 | 单轨发布路径 |
| :--- | :--- | :--- | :--- | :--- |
| W0-01 | 独立大整数 CKKS/RNS Oracle（64-bit + 路线 B + 有理数重缩放 + 朴素卷积） | **PASS** | — | **PASS**（真值基准） |
| W0-02 | 冻结 C ABI & 64B Bundle 头文件 + TOML `HwQuery` Python 解析 | **PASS** | — | **PASS**（ABI 冻结） |
| W0-03 | L0 Build Profile 隔离 + 扩展能力位 + manifest v2 + L1 host-only Wheel (`qdai`) | **PASS** | **PASS** | **PASS**（已合唯一注册表并过 `build_wheel --verify`） |
| M0-01 | 6 套原生 Dialect、Gate 1A/1B、`fhe→rns` 与 `flow-fuse` | **PASS**（S1a `test_dialects` / `test_mlir_passes`：含 relin、旋转/共轭、单/双素数 rescale） | **PASS**（既有 `qdai` 原生 MLIR 基线） | **PASS**（S1e 默认 DSL/CLI 产出真 `.mlirbc`；`test_v0_invariants` 禁止平行 IR、文本解析器及 HVM0 回流） |
| M0-02 | Stage 1 原生 SSA 规划、数值三态、nonlinear / custom_call A/B、内容缓存 | **PASS**（S1c `test_stage1_native`：含 `x⁴+x`、`reinterpret_scale`、stat-index 零载荷读取） | **PASS**（既有 S1c `qdai` 原生验证） | **PASS**（L2 C++ Pass 改写实际程序；S1e `hefra compile --stage1-only` 落盘，独立 Stage 2 重载并通过 Gate 1B） |
| M0-03 | 单 CPU Stage 2：编码路线、槽依赖、Arena 与 CPU ELF / HDS1 / HVM1 | **PASS**（S1b `HwQuery` / HDS1；S1d 原生规划检查 N 槽环、8×u32 溢出，拒编不支持的多卡计划） | **PASS**（既有 A800 / 3×V100 主机上的独立 Runtime CTest 基线，含 `test_session_cpu`；不表示 GPU HVM1） | **PASS**（S1d `test_m0_golden` 三进程 Wheel：删 `.s1` 后 mounts-only / 无挂载 VM 与 Oracle 逐位一致；S1e `test_cli_e2e` 从默认入口编译、检查并执行实包） |

## 三、M1 / M2：单卡与单机多卡 GPU 闭环
| ID | 条目 | 组件 | 硬件基线（P03） | 单轨发布路径 |
| :--- | :--- | :--- | :--- | :--- |
| M1-01 | 独立 CUDA RNS 核（`u64` & 路线 B `u32` 至 $N=65536$）+ 独占事件池 Fence 压测 + 严格 SM/格式/别名校验 + 统一 3D Workgroup 网格与单卡 GPU 单轨 HVM1 闭环 | **PASS**（S2-0 统一 3D 网格 + CPU 多核 24/24；S2a `HCK1`/`HDS1` v2/`persistent_bytes`/`param.load_slot`；S2c 69 核静态受审 `.cu` + `aot-cuda` 真 C++ MLIR→NVVM→LLVM23 NVPTX→`ptxas` 零字符串拼接） | **PASS**（A800 `sm_80` CUDA 11.8 & 3×V100 `sm_70` CUDA 12.2 独立 Runtime CTest **8/8**，含 `test_session_cuda`） | **PASS**（S2d `test_m1_gpu_golden`：`qdai` A800 `aot-cuda` 12/12 + `default` 12/12；`188Server` V100 `sm_70` 纯标准库 `--verify-exported` 双模式全绿，含 `x^4+x` `u64/u32`、`pt/coeff/raw` + 1 槽复用、`fhe.nonlinear` + L2/L1 同 VM 混跑、$N=32768$ 196,608 词逐位一致 Oracle & CPU、零推理期 `cudaMalloc` 与 `sm_80`↔`sm_70` 跨架构拒载） |
| M1-02 | 真实 `.cu` 扩展走通 `extensions.cmake.j2` `--cubin` 编译与 sidecar 审计 | **PASS**（S2b `extensions/hefra_cuda_pointwise/`、`check_extension.py` ELF64/SM/8 字节参数槽/sidecar 审计与 `build_wheel.py` 零 host CUDA `DT_NEEDED` 守卫） | **PASS**（`qdai` `HEFRA_PROFILE=aot-cuda HEFRA_CUDA_ARCH=80` 离线 `--cubin` 编译 + A800 4096 点逐位对拍） | **PASS**（`test_cuda_extension` **45/45 0 skip**；默认 CPU Wheel `build_wheel.py --verify` 零 `.cubin`、零 `libcuda`/`libcudart` 依赖通过） |
| M2-01 | 3×V100 同密文非对角 EVK 非零 Limb+Digit KeySwitch（`u64` & `u32` 跨卡双素数，`p2p` + `host_staged` 与 M0 逐位一致）+ 异步三队列重叠 + 自描述 HVM1 | **PASS**（S3a `HDS1` v3 / `HCG1` / `State::fences[64]`；S3c 循环 Limb + 轮询 Digit 切分 + Packed Plaintext Slabs + 双槽 Queue-1 预取） | **PASS**（A800 & 3×V100 `runtime/` CUDA CTest **9/9**，含 `test_session_multi_gpu` 14 组全通） | **PASS**（S3d `test_m2_multigpu_golden`：`188Server` 离线 3×V100 纯系统 `python3 -IS` + 独立 CUDA `libhefra_runtime.so` 跑通 8/8 `2x/3x V100` × `p2p/host_staged` × `u64/u32` 逐位一致 CPU M0 & Oracle，2/2 异步三队列重叠静态 vector-clock 证明 + 真机逐位一致，6/6 负向安全门禁 fail-closed，`collective_count=0`，`live_allocations == 0`；A800 `aot-cuda` & `default` 全绿） |
| M2-02 | NCCL 后端（`ncclGroupStart/End` + `ncclCommAbort`） | **DEFERRED (P01)** | 无 `libnccl` 机 | **DEFERRED (P01)** |
| PKG-01 | `manylinux_2_28` `auditwheel repair` 与干净安装验收 | 本地 `build_wheel --verify` PASS | — | PENDING（待进容器） |

## 四、Benchmark 阶梯（B1 / B2 / B3 / B4-boot）
| ID | Benchmark | 明文对拍 | 硬件基线（历史 `runtime_bridge.py` 见 P03，已于 S3e 退休） | 单轨发布路径（编译态 HVM1） |
| :--- | :--- | :--- | :--- | :--- |
| **B1** | `benchmarks/bsgs_conv_block/`（$N=32768$, depth 4） | **PASS** (`1.11e-16`) | **PASS** (A800 `u64/u32`, 1/2/3×V100 `p2p/staged`, `3.52e-09` / `2.57e-12`) | **PASS**（S3d 单轨 HVM1：A800 `aot-cuda` `118.8/122.1 ms`；`188Server` `1x/2x/3x V100` `p2p/staged` 10/10 全绿，`1x V100` `86.5/87.2 ms`、`2x p2p` `229.2/288.4 ms`、`3x p2p` `375.7/418.3 ms`；跨全拓扑误差恒为 `3.709e-09` (`u64`) / `7.907e-12` (`u32`)） |
| **B2** | `benchmarks/resnet20_stage/`（2 BasicBlocks, depth 12） | **PASS** (`8.33e-17`) | **PASS** (A800 `u64/u32`, 1/2×V100 `p2p/staged`, `2.15e-09` / `1.35e-12`) | **PASS**（S3d 单轨 HVM1：A800 `aot-cuda` `518.7/511.8 ms`；`188Server` `1x/2x V100` `p2p/staged` 6/6 全绿，`1x V100` `399.7/424.0 ms`、`2x p2p` `1.253/1.386 s`；跨全拓扑误差恒为 `2.826e-09` (`u64`) / `5.978e-12` (`u32`)） |
| **B3** | `benchmarks/resnet20_staged/`（20 层 ResNet-20, P02） | **PASS** (`5.55e-17`) | **PASS** (A800 `u64/u32`, 1×V100, 2×V100 `p2p/staged`, `3.38e-09` / `1.53e-12`) | **PASS**（S3d 7 段独立 `.hefra` + 段间 P02 host refresh：A800 `aot-cuda` `6.696/6.827 s`（峰值 VRAM `2.71/2.86 GiB`）；`188Server` `2x V100 p2p` `14.891/16.681 s` vs `staged` `29.220/48.315 s`（`20.26/21.35 GB` P2P）；跨全拓扑误差恒为 `4.222e-09` (`u64`) / `6.259e-12` (`u32`)，`poly_top1=1/1`；`runtime_bridge.py` 已退休并由 `test_v0_invariants` 守卫防回流） |
| **B4** | [CKKS Bootstrapping](../../boot/README.md)，独立于 B3 的私钥刷新夹具 | 小环全槽复数 Oracle 两轮刷新通过 | `rns.mod_raise`：V100 1/2/3 卡 10/10 例、A800 1/2/3/4/8 卡 18/18 例 | N=8/16：dense、radix2 重载 `.s1` 和 CPU HVM1 与整数 Oracle 一致，dense V100 10/10 例。N=1024/4096：radix2 刷新 → 四次方 → 再刷新，CPU 最大槽误差 < `1e-5`；V100 1/2/3 卡单次及两次刷新 20/20 例与 CPU 逐余数一致。B4.4 SM80 小环、大环各 18 例仅离线验包。[B4.6.0](../../boot/B4.6.0-strategy.md) 新增 N=8 策略对照及 N=1024 连续刷新真机：V100 9/9、A800 5/5。[B4.6.1](../../boot/B4.6.1-keyswitch.md) 固定 KeySwitch 全图规划：V100 9/9、A800 7/7，含 N=1024 连续刷新 8 卡 P2P 与 host-staged。仅实验参数，数值 `Unknown` |
