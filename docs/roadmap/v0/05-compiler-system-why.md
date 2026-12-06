# 05. 编译系统设计思路（Why）

前面四篇讲了语言（Dialect）、接口（ABI）、翻译（下降）和执行（Runtime），这一篇讲**怎么把整套单机多卡编译器真正严丝合缝地接进现有的 `hefra/` 仓库里——让人类工程师和多个并行 AI Agent 顺手写 Pass、加自定义 C++ 算子、编多卡离线包，同时绝不撞坏仓库现有的隔离与发包红线**。

具体 L0 文件改动清单、CLI 命令、纯 JSON Schema、L0 只读 `HwQuery` API、完备缓存键与 M0/M1/M2 发布门禁，请看配套规格文档 [05-compiler-system-spec.md](./05-compiler-system-spec.md)。

---

## 一、先保住 `hefra` 最值钱的工程资产：L0 / L1 / L2 三层隔离

先如实看清仓库起点：目前 `hefra/` 还没有 CKKS 编译器、CUDA 算子库或 Runtime，但它已经打好了最难得的一副工程底子（见 [AGENTS.md](../../../AGENTS.md)）：
- **L0（底座，只读）**：核心 Dialect、Gate 1A/1B、多卡基线与 Runtime、构建生成器与打包审计；
- **L1（`extensions/`，公共沉淀区，`packaged=True`）**：经过多 Benchmark 验证的通用优化 Pass（比如未来的 Cerium 水平融合、Limb-Slot Packing）和通用外部宿主函数，自动发现并随 Wheel 分发；
- **L2（`benchmarks/`，并行实验隔离区，`packaged=False`）**：多个工程师或 AI Agent 各自在自己的 `benchmarks/<name>/` 里并行折腾，靠构建期源码/预处理/`nm` 三层符号审计与命名空间前缀门禁保证**互相绝不打架、绝不修改底座**。

所以编译系统设计有一条最高红线：

> **无论是硬件拓扑感知、Python DSL 混编、Python 写 Pass，还是在 Benchmark 里直接加同步外部 C++ 函数（`flow.ext_call`）或手写 `.cu` 核（`flow.extern_kernel`），都必须自然长在这套自动发现体系上，绝不能让 Benchmark Agent 为了加一个实验算子去手动改核心 `CMakeLists.txt`！**

---

## 二、直面 `hefra/` 仓库的 3 个真实底座约束（不回避、不轻描淡写）

核对仓库真实代码后，我们发现了 3 个绝不能用“改四行代码就行”糊弄过去的真实工程断点——必须由 L0 维护者串行扎实补齐：

### 约束 1：`LLVMInitCache.cmake` 当前锁死了 `Native`，且 `.deps/ready.lock` 只有一份
- 翻开 [LLVMInitCache.cmake](../../../cmake/LLVMInitCache.cmake) 就能看到 `LLVM_TARGETS_TO_BUILD Native CACHE STRING "" FORCE`——默认编出来的 LLVM **压根没有 `NVPTX` 后端**，直接跑 `gpu → nvvm → PTX` 必然报错！
- 更隐蔽的坑在于：`scripts/init` 和 `python-core/dependencies.py` 只看单一 `.deps/ready.lock` 快速返回，而 `CMakePresets.json` 与 `build.py` 也默认共用 `build/llvm`。如果只在下游 CMake 传个开关，已有开发树根本不会触发 LLVM 重配，CUDA profile 还可能悄悄连到 CPU 版 LLVM！
- **扎实解法**：把编译机离线能力拆成两种清晰的 Profile——**`aot-cpu` (`Native`)** 和 **`aot-cuda` (`Native;NVPTX`)**（均不依赖 `ExecutionEngine`），让 `init`、ready receipt 指纹、`CMakePresets.json` 和下游构建**共用同一份 Profile 解析器**，按 `(deps.lock, profile, target, Python ABI)` 彻底隔离构建树！同时注意：运行库的 CUDA/NCCL 探测与“编译机本地有没有 GPU”解耦，CPU Wheel 绝不带强制 CUDA/NCCL `DT_NEEDED`。

### 约束 2：扩展注册链牵一发而动全身，不能只改 nanobind 模板
- 早期设想“加个 `HEFRA_REGISTER_EXT_FUNCS` 宏、改一下 `ExtensionBindings.cpp.j2` 就完事”——实际核对源码后发现处处强绑定：
  - `ExtensionBindings.cpp.j2` 和 `extension_module.py.j2` 都无条件假设有 `.cpp` 就一定有 `register_passes`；
  - `generate.py` 只用 `bool(sources)` 生成 `has_native`，`build.py::validate_bundle_manifest_payload` 会重建字典字段，不显式加进去的新字段会被静默丢掉；
  - `extensions.cmake.j2` 只向 `check_extension.py` 传了一个 `--register-symbol`；
  - `scripts/build_wheel.py` 的安装态 smoke test 会对每个 `has_native` 扩展**无条件调用两次 `register_passes()`**！
  - 而且所有扩展 `.cpp` 开启了 `-fno-exceptions`，不能在宏里直接 `throw`。
- **扎实解法**：一次性升级扩展元数据到显式能力位 **`has_passes` / `has_host_funcs` / `has_cuda_kernels`**，把发现（`layers.py / extension_spec.py / extensions.py`）、模板生成（`generate.py / *.j2`）、三层审计（`check_extension.py`）、manifest 校验（`build.py`）和 Wheel 验证（`build_wheel.py`）全部打通！这样只含宿主函数、不含 Pass 的扩展（host-only）也能顺利通过审计、打包和安装运行。
- 另外，`.cu/.cuh` 走独立的离线设备编译 target（产 CUBIN + 契约清单审计），绝不混进宿主机 `.cpp` 的 `nm` 符号审计里充数。

### 约束 3：为什么果断弃用 YAML，全线采用 Python 标准库 `json`？
- 查看 [pyproject.toml](../../../pyproject.toml) 可知，目前运行期依赖只有 `Jinja2`、`nanobind` 和 `numpy`，**并没有声明 PyYAML**！
- 按 `AGENTS.md` 红线，`packaged=True` 的发布包不能偷偷引入未声明依赖。所以 v0 果断规定：**所有 `target.json / profile.json / placement.json / interface.json` 统一用 Python 标准库 `json` 解析**（零新依赖），在入口严格校验 schema、重复键、非法 `NaN/Inf`、单位与有向链路成员，检验完再把规范结构交给 C++。

---

## 三、硬件感知“外置四件套 + L0 只读查询 API”：为什么硬合法性和软代价必须切开？

把 `if (is_h100) tile = 128;` 写死在 Pass 里，或者编译期强依赖本机 `cudaGetDeviceProperties`，都会迅速让编译器不可维护、不可单测。Hefra 把硬件感知彻底外置成四份清晰数据：
1. **`Target`**：设备静态限额（架构、精确 SM、SM 数、Shared Memory、显存上限、队列数）；
2. **`Topology`**：逻辑设备表、有序多卡通信域（`collective_domains`）与有向链路（`nvlink / pcie / host_staged`、`peer_access`）；
3. **`Profile`**：独立可热替换的微基准代价 JSON（带宽/延迟曲线、NTT/BaseConv 耗时估计）；
4. **`Placement / Plan`**：可选人工或 Agent 放置覆盖文件 `placement.json` 与最终编译出的离线部署包。

**L0 只读 `HwQuery` API 在设计上强行把两类查询劈开**：
- **硬合法性查询**（支持哪些精确 SM、设备限额、链路合法性、通信域成员）——所有 Pass 必须绝对服从，越界即拒编；
- **软代价查询**（估计搬运/通信/核执行微秒数）——供优化 Pass 和 AI Agent 自由权衡，换份 `profile.json` 就能做实验对比。

**合成拓扑 vs 真机验收的清晰界线**：在无卡笔记本或单卡 CI 上，拿一份合成的 `2x_h100_nvlink.json` 就能 100% 跑通编译器多卡切分、判环和合法性单测；但**合成拓扑只能测编译器，绝不能替代真机多卡发布门禁**（NCCL 顺序、真实 DMA 重叠和每卡显存峰值必须在真机上验证）。

---

## 四、离线 AOT 三级缓存：怎么防止“改了东西却错误命中旧产物”？

离线 AOT 要同时兼顾“部署端零编译”和“改拓扑/换明文编码策略/调亲和性只需毫秒~秒级重编”，靠的是清晰切分内容身份、派生参数身份与计划身份的内容寻址缓存：
1. **Stage 1 Cache（`model.s1/`，仅存紧凑 `raw_blobs/`）**：只看前端源码、原始权重真实字节与 FHE 密码学契约——换卡、换拓扑、切换 `--plain-encode` 策略（`offline_rns / coeff_gpu / online_gpu / auto`）或调多卡放置 **100% 命中**，完全跳过密码学下降；
2. **派生参数与 Kernel Cache（`coeff` / `pt` 派生块 + CPU `.so` / CUDA `.cubin`）**：
   - 派生 `coeff`（`i64[N]`）仅绑定 `(raw_sha256, ctx, scale, encoder_ver)`，可跨不同多卡 `Q_slice` 共享复用；
   - 派生 `pt` 绑定具体有序 `Q_slice`；
   - 单个核 IR + 目标精确 SM/triple 独立进 Kernel Cache，改调度或打包策略时完全跳过 LLVM/NVPTX/`ptxas` 编译；
3. **Stage 2 / Plan Cache（`.hefra`）**：按 Stage 1 根摘要 + 规范化拓扑/放置/编码策略/预算缓存最终部署包（Fat Bundle 按内容摘要去重共享，只打包所选 Plan 实际需要的 blob，绝不强制把 `raw`、`coeff`、`pt` 三份全塞进去）。

**最容易踩的缓存大坑不是 miss，而是“伪 hit（命中错误旧产物）”**：
- 如果你改了磁盘上权重文件 `w0.f64` 的内容但文件名和 shape 没变，或者替换了同名的手写 `.cubin`，或者更新了某个 Pass 的实现代码——只拼路径字符串当缓存 Key 就会把旧产物糊涂地直接复用出来！
- 因此 v0 规定：所有缓存 Key 均采用**带字段标签与长度前缀的规范 SHA-256**，必须囊括原始权重真实内容摘要、手写二进制摘要、Pass/Verifier 版本、ABI 与工具链版本，写完临时文件复验后再原子重命名发布。

---

## 五、Python DSL、Python Pass 与 `benchmarks/` 外部函数：打通研究到上线的闭环

1. **Python DSL (`hefra.dsl`) 划清阶段边界**：
   - 在 `mlir-tblgen --gen-python-op-bindings` 自动生成 6 个 Dialect 底层绑定（统一挂在 `hefra._mlir.dialects.*`、保持 `MLIR_BINDINGS_PYTHON_NB_DOMAIN=hefra` 隔离）之上，包一层极薄的 Python 语法糖；
   - 明确区分 **`@dsl.fhe_func`（纯 Stage 1 数学图）** 与 **`@dsl.host_pipeline`（顶层同步宿主编排，连接 `benchmarks/<name>/` 里的 `flow.ext_call`）**，既顺手写混编工作流，又绝不把未定链 RNS 或宿主副作用漏进密码学核心图。
2. **Python Pass 快速试错 → C++ Pass 沉淀**：
   - 直接复用仓库已有的 `hefra.mlir.rewrite` 和 `passmanager`，配合同名暴露的 Python 版 `HwQuery`，30 行 Python 就能验证一种新的融合或放置启发式；确认收益后再沉淀成高性能 C++ Pass 放进 `extensions/`。
3. **开发态 vs 发布态边界透明**：
   - `benchmarks/*` 是 `packaged=False` 的隔离实验区，本地跑 `hefra compile / run` 可以直接加载 `@bench_*`；
   - 真正要打包成独立可部署的 Wheel 时，依赖的外部宿主函数必须 Hoist 到 `extensions/`（`packaged=True`）或随包显式交付版本化原生插件——缺失 provider 时在加载链接期直接报错，绝不默默失效。
4. **CLI 保持完全向后兼容**：
   - 在 `python-core/__main__.py` 的旧解析器前分派保留子命令 **`hefra compile / inspect / run`**，同时完整保留现有的 `hefra [flags] script.py`、`--extra-ext` 和 `--build-only`。

---

## 六、为什么 v0 内部要立 M0 / M1 / M2 三步真机门禁？

再漂亮的蓝图，不落到真机和独立参考库上对拍都只是纸上谈兵。所以我们把 v0 的发布红线拆成层层递进、**全部属于 v0 必过验收**的三个里程碑：
- **M0（CPU 黄金闭环）**：删源码与源权重后重载同一紧凑 `model.s1/`，拿独立大整数参考库逐系数对拍 + 真实加解密，把密码学、Scale 对齐、`x⁴+x`、同 raw 多 scale 复用与 `i64` 越界回退、VM 所有权和 host-only Wheel 全部验证透；
- **M1（单卡 GPU 闭环）**：把 CUDA Dispatch ABI、精确 SM、对齐/别名拒绝、`offline_rns` vs `coeff_gpu` 逐系数一致（含负数与舍入边界）+ `online_gpu` 误差契约、延迟 D2H 不早读、事件池远超 256 次提交和注入故障无泄漏全部打穿，结果与 M0 逐 limb 一致；
- **M2（单机多卡异步闭环）**：在 **≥2 张真实 GPU** 上强制同一条密文走 Limb + Digit KeySwitch 跨卡归约（覆盖非均匀 `Q_slice`、紧槽预算、同图混用 `offline_rns` 与 `coeff_gpu` 以及强制 `host-staged` 回退），逐系数对齐 M0 并实测报告冷启动、实际 H2D 字节、每卡峰值显存与稳态耗时。**CPU 回退成功绝不抵扣多卡验收，只有 M2 通过才算发布 Hefra v0。**

具体修改触点、JSON Schema、API 签名与完整验收条目见 [05-compiler-system-spec.md](./05-compiler-system-spec.md)。
