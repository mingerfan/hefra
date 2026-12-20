# Hefra 编译器性能与架构演进备忘（Compiler Performance Backlog）

> 记录自 Phase 2 / Phase 3 大环（`N=65536`）实测中暴露的编译速度与编译期内存瓶颈，用于 Phase 3 推理性能优化收官后的专项演进（或其中与主线零冲突项的并行推进）。

最新进展见[编译加速实测索引](compiler-acceleration/README.md)和 [E1 / E4 整网结果](compiler-acceleration/e1_e4/README.md)。以下保留早期定位与设计，不代表当前性能。

## 历史基线（实测数据）

以 `main@36f30f2`（48 核 / 755 GiB RAM 编译机 `188Server`）编译完整 20 层原生 ResNet-20（D3，18 次刷新，148,352 个 MLIR Op，177,460 个 Stage 2 物理站点）为例：

| 阶段 | 当前耗时 | 主要瓶颈定位 |
|---|---:|---|
| Stage 1 全网编译 | ~1,550 s（25.8 min） | Python 逐 Op 遍历、跨 nanobind 反复解析 Type/Attr、区间传播与模板展开 |
| Stage 2 CUDA 编译 | ~655 s（11.0 min） | Python 侧 177k 物理站点活跃区间、arena 装箱、异步调度与 HDS1 二进制打包 |
| C++ MLIR Pass（如 `VerifyRnsArtifact` / `FlowFusePointwise`） | 数秒级 | 已在 C++ 原生实现，并非瓶颈 |

核心结论：**慢的不是 MLIR 本身，而是 Python 在 15 万～18 万条指令规模上的逐 Op 循环、高频跨界绑定与对象内存开销**（单个 Python dict/tuple 的内存占用远高于 C++ struct），叠加平铺内联展开放大了站点规模。

---

## 一、Python 重循环下沉 C++（按 ROI 排序）

### 1. Stage 2 物理规划与序列化引擎（目标：11 min → 十秒级）
- **当前位置**：`python-core/stage2/{_native_stream,_native_hal,_native_vm,_native_cuda_kernels,_native_async_schedule,_native_emit}.py`
- **下沉范围**：活跃区间扫描、闭区间 arena 装箱（`pack`）、静态 CUDA 核展开、依赖图与 slot 调度、HDS1/HVM1 二进制序列化。
- **预期收益**：30×～50× 编译加速，编译期内存峰值大幅下降。

### 2. Stage 1 分析、模板展开与校验重活（目标：25 min → 几十秒级）
- **当前位置**：`python-core/stage1/{_native_analysis,_native_plan,_native_artifact,_native_keyswitch_verify,native}.py`
- **下沉范围**：逐槽理想区间传播（outward-rounded interval propagation）、封闭双删检测、Bootstrap/KeySwitch 模板展开、Gate 1A/1B 大环结构校验。
- **预期收益**：10×～30× 加速，直接操作 `mlir::Operation*` / `rns::PolyType` 指针，消除百万次跨 nanobind 字符串与字典构造。

### 3. 通用 Stage 2 融合 Pass 下沉为标准 C++ MLIR Pass
- **当前位置**：`python-core/stage2/{_native_simplify,_native_mac,_native_ntt_crt}.py`
- **下沉范围**：`cancel_ntt`（含更通用的代数逆元/规范化规则）、单卡 `madd`、`multi_mac` 树匹配、`ntt_crt` 窗口匹配等，统一下沉到 `src/Transforms/` 作为标准 MLIR `OpRewritePattern` / Transform Pass（对齐已有 `FlowFusePointwise.cpp`）。
- **节奏原则**：探索期用 Python 快速验证真机收益与边界，待 Phase 3 规则定型后再统一下沉，避免双份维护。

---

## 二、3 个结构性耗时大头（不靠纯语言迁移即可成倍降耗）

### 1. 最大结构红利：Stage 2 / HVM1 支持「私有子函数调用」，不再把 18 次 Bootstrap 全内联展开
- Stage 1 已将 18 个站点的 C2S 抽为 **3 份私有 `func.func` + 54 次 `func.call`**；但进入 Stage 2 后 `expand_c2s` 将其全部平铺内联，导致整网膨胀为 177,460 个物理站点。
- 若 HVM1 支持带动态基址/参数偏移的子过程调用（把一次完整 Bootstrap 编译成 1 份可复用子程序，ResNet-20 仅需 `call` 18 次），Stage 2 站点数将从 **17.7 万骤降到 ~3 万**，编译时间、内存占用和 `.hefra` 体积同步缩小 **5× 以上**。

### 2. 离线明文编码与 EVK 生成（`ParamPlanner`）并行化 + 持久缓存
- 整网 7,800+ 份逻辑明文的离线 FFT/NTT 编码（含高精度认证编码）目前开销可观。
- 将离线编码下沉到 C++ 多线程（或支持 GPU 离线预编），并按内容哈希跨编译持久缓存，可由分钟级降至秒级。

### 3. 留在 Python 侧的低成本立效优化
- 为 `inspect_type` / `inspect_attr` 增加基于 `mlir::Type` / `mlir::Attribute` 句柄的轻量缓存，消除百万次重复跨界解析；
- 将 `rns_dispatch_kernels.cu` 编译产物（CUBIN）与不变的 Stage 1 工件按内容哈希跨轮复用（如远端评审缓存 `~/hefra-eval-cache/`，将单轮双卡验证从 ~25 分钟压至 ~10 分钟以内）。

---

## 三、应继续留在 Python 的模块

前端 `hefra.dsl`、Target TOML 读取、`FusionPolicy` 策略配置、CLI 入口、参数目录组织与 Benchmark 驱动。这些逻辑每轮仅执行一次、耗时 <0.1 s，保留在 Python 中最利于可读性与快速迭代。

---

## 四、并行可行性边界

1. **与当前 Phase 3（Step 7c/7d Stage 2 融合）主线的并行关系**：
   - **可 100% 零冲突并行**：**一.2（Stage 1 分析/校验下沉 C++）**、**二.2（离线编码并行与缓存）**、**二.3（`inspect_type` 缓存）** —— 全部位于 `.s1` 之前或参数编码层，与 Stage 2 CUDA 融合无文件交集。
   - **不宜在 Step 7d 期间并行**：**一.1（Stage 2 物理引擎重写 C++）** 与 **一.3 中未定型的 7c/7d Pass** —— Step 7d 仍在高频改动 `_native_stream.py` / `_native_cuda_kernels.py` / `_native_async_schedule.py`，同时 C++ 化必然引发大量冲突与返工。
2. **Phase 3 收官后，三项 C++ 下沉彼此的并行关系**：
   - **一.1（Stage 2 物理引擎）** 与 **一.2（Stage 1 分析/校验）** 以 `.s1` Artifact（Gate 1B 契约）为硬隔离边界，只需先冻结一次 `CMakeLists.txt` 与 nanobind 绑定注册入口即可**双线并行**；
   - **一.3（`src/Transforms/` MLIR 融合 Pass）** 在冻结 Op/Pass 签名后，可与一.1/一.2 形成三层独立模块推进。
