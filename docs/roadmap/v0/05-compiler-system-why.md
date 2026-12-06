# 05. 编译系统设计思路（Why）

前面四篇讲了语言（Dialect）、接口（ABI）、翻译（下降）和执行（Runtime），这一篇讲**怎么把整套单机多卡编译器真正严丝合缝地接进现有的 `hefra/` 仓库里——让人类工程师和多个并行 AI Agent 顺手写 Pass、加自定义 C++ 算子、编多卡离线包，同时绝不撞坏仓库现有的隔离与发包红线**。

具体 L0 文件改动清单、CLI 命令、TOML 配置与校验规则、L0 只读 `HwQuery` API、完备缓存键与 M0/M1/M2 发布门禁，请看配套规格文档 [05-compiler-system-spec.md](./05-compiler-system-spec.md)。

---

## 一、先保住 `hefra` 最值钱的工程资产：L0 / L1 / L2 三层隔离

先如实看清仓库起点：目前 `hefra/` 还没有 CKKS 编译器、CUDA 算子库或 Runtime，但它已经打好了最难得的一副工程底子（见 [AGENTS.md](../../../AGENTS.md)）：
- **L0（公共底座，由获委派的库设计 Agent 维护）**：核心 Dialect、Gate 1A/1B、多卡基线与 Runtime、构建生成器与打包审计；对 Benchmark Agent 和 Hoist Agent 仍是只读；
- **L1（`extensions/`，公共沉淀区，`packaged=True`）**：经过多 Benchmark 验证的通用优化 Pass（比如未来的 Cerium 水平融合、Limb-Slot Packing）和通用外部宿主函数，自动发现并随 Wheel 分发；
- **L2（`benchmarks/`，并行实验隔离区，`packaged=False`）**：多个工程师或 AI Agent 各自在自己的 `benchmarks/<name>/` 里并行折腾，靠构建期源码/预处理/`nm` 三层符号审计与命名空间前缀门禁保证**互相绝不打架、绝不修改底座**。

所以编译系统设计有一条最高红线：

> **无论是硬件拓扑感知、Python DSL 混编、Python 写 Pass，还是在 Benchmark 里直接加同步外部 C++ 函数（`flow.ext_call`）或手写 `.cu` 核（`flow.extern_kernel`），都必须自然长在这套自动发现体系上，绝不能让 Benchmark Agent 为了加一个实验算子去手动改核心 `CMakeLists.txt`！**

---

## 二、直面 `hefra/` 仓库的 3 个真实底座约束（不回避、不轻描淡写）

核对仓库真实代码后，我们发现了 3 个绝不能用“改四行代码就行”糊弄过去的真实工程断点——必须由库设计 Agent 串行补齐：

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

### 约束 3：为什么用 TOML 编辑硬件配置，而工件继续使用 JSON？
- `target.toml`、`profile.toml` 和 `placement.toml` 面向人工编辑。TOML 支持注释和表数组（如 `[[devices]]`、`[[links]]`），足以描述 v0 的拓扑；仓库要求 Python 3.12+，可直接用标准库 `tomllib`。与 YAML 相比，这里不需要锚点等额外语法，也不用新增解析器依赖。
- 正式入口解析后仍校验 schema、字段类型、有限数值、单位和有向链路成员，C++ 只接收规范化结构。`interface.json`、`params.json` 和部署元数据维持 JSON：改编辑格式不必迁移工件契约。
- [AGENTS.md](../../../AGENTS.md) 限制的是发布包的**未声明运行期依赖**，不是开发时的文件格式。Benchmark、样例和本地工具仍可用 YAML，进入正式 CLI 前转成 TOML；若未来需要原生 YAML 支持，库设计 Agent 可以据此调整规格并正式声明依赖。

---

## 三、硬件感知“外置四件套 + L0 只读查询 API”：为什么硬合法性和软代价必须切开？

把 `if (is_h100) tile = 128;` 写死在 Pass 里，或者编译期强依赖本机 `cudaGetDeviceProperties`，都会迅速让编译器不可维护、不可单测。Hefra 把硬件感知彻底外置成四份清晰数据：
1. **`Target`**：设备静态限额（架构、精确 SM、SM 数、Shared Memory、显存上限、队列数）；
2. **`Topology`**：逻辑设备表、有序多卡通信域（`collective_domains`）与有向链路（`nvlink / pcie / host_staged`、`peer_access`）；
3. **`Profile`**：独立可替换的微基准代价配置 `profile.toml`（带宽/延迟曲线、NTT/BaseConv 耗时估计）；
4. **`Placement / Plan`**：可选人工或 Agent 放置覆盖文件 `placement.toml` 与最终编译出的离线部署包。

**L0 只读 `HwQuery` API 在设计上强行把两类查询劈开**：
- **硬合法性查询**（支持哪些精确 SM、设备限额、链路合法性、通信域成员）——所有 Pass 必须绝对服从，越界即拒编；
- **软代价查询**（估计搬运/通信/核执行微秒数）——供优化 Pass 和 AI Agent 自由权衡，换份 `profile.toml` 就能做实验对比。

**合成拓扑 vs 真机验收的清晰界线**：在无卡笔记本或单卡 CI 上，拿一份合成的 `2x_h100_nvlink.toml` 就能 100% 跑通编译器多卡切分、判环和合法性单测；但**合成拓扑只能测编译器，绝不能替代真机多卡发布门禁**（NCCL 顺序、真实 DMA 重叠和每卡显存峰值必须在真机上验证）。

---

## 四、离线 AOT 分层缓存：既防“伪 hit”，又绝不每次傻扫几十 GB 做 SHA-256

离线 AOT 要同时兼顾“部署端零编译”和“改拓扑/换明文编码策略/调亲和性只需毫秒~秒级重编”，靠的是清晰切分内容身份、派生参数身份与计划身份的内容寻址缓存：
1. **Stage 1 Cache（`model.s1/`，仅存紧凑 `raw_blobs/`）**：只看前端源码、原始权重内容身份与 FHE 密码学契约——换卡、换拓扑、切换 `--plain-encode` 策略（`offline_rns / coeff_gpu / online_gpu / auto`）或调多卡放置 **100% 命中**，完全跳过密码学下降；
2. **派生参数与 Kernel Cache（`coeff` / `pt` 派生块 + CPU `.so` / CUDA `.cubin`）**：
   - 派生 `coeff`（`i64[N]`）仅绑定 `(raw_id/digest, ctx, scale_bits, encoder_ver)`（16 字符 hex 比特级精确匹配，不含 `rel_tol` 与 `u32/u64`），可跨不同多卡 `Q_slice` 与 CPU/GPU 共享复用；
   - 派生 `pt` 绑定具体有序 `Q_slice` 与物理格式 `residue_format`（`u32/u64`）；
   - 单个核 IR + `binding_format` + 目标精确 SM/triple 独立进 Kernel Cache，改调度或打包策略时完全跳过 LLVM/NVPTX/`ptxas` 编译；
3. **Stage 2 / Plan Cache（`.hefra`）**：按 Stage 1 根摘要（仅由控制工件与规范引用清单拼出，绝不递归重读 GB 文件）+ 规范化拓扑/放置/编码策略/预算缓存最终部署包（Fat Bundle 按内容身份去重共享，只打包所选 Plan 实际需要的 blob，绝不强制把 `raw`、`coeff`、`pt` 三份全塞进去）。

### 为什么 v0 尽量不做大 Blob 的 SHA-256，也不设“全盘严格哈希模式”？
缓存既要防“改了权重内容却误命中旧产物（伪 hit）”，更要防“为了防伪 hit 把缓存本身做慢到不可用”：
- **性能账非常残酷**：FHE 大模型里原始权重 2~5 GB、派生 `coeff/pt` 5~50 GB、租户 `@evk` 20~80 GB。哪怕按 2 GB/s 有效带宽读盘算，每次查缓存或冷启动扫一遍 40 GB 的 SHA-256 就要白白卡死 **20 秒**，彻底摧毁“毫秒~秒级重编”和快速冷启动的目标；
- **换哈希算法也没用**：就算把 SHA-256 换成更快的 BLAKE3/XXH3，瓶颈依然在于把几十 GB 文件重新从磁盘读一遍——真正省时间靠的是**命中时 0 字节读盘**！
- **因此 v0 坚持极简务实的“元数据缓存优先，万不得已才算 SHA-256”原则**（参考 Git index / Ninja / ccache，不造多余的严格模式开关）：
  1. **小体积控制面与代码（几 KB~几 MB，耗时几毫秒）**：照常算轻量 SHA-256（Header/TOC、JSON 清单、IR、`VM_CODE`、`CPU_ELF / CUDA_CUBIN`）；编译器/Pass/工具链版本直接读构建期生成的静态 `hefra_build_id` 指纹，绝不扫描几百 MB 的 LLVM/CUDA 库；
  2. **本地可编辑的原始大权重**：维护一份轻量 `stat-index`（对实际打开的 `fd` 做 `fstat` 核对 `dev/ino/size/mtime_ns/ctime_ns` 并标记同时间刻度竞争记录）——元数据没变时 **0 字节读盘** 直接复用已记录的内容身份；**只有元数据变化、缺失、命中同刻度竞争，或真的需要把权重流式拷进 `raw_blobs/` 时，才顺手对流过的字节算一次 SHA-256**（零额外读盘）；
  3. **已原子入库的不可变大 Blob（`raw / coeff / pt / evk`）**：入库时写同文件系统临时文件、边写边算一次并原子 `rename`（绝不覆盖已有 ID）；之后无论是 Stage 2 命中还是 Runtime 启动，只检查清单 ID、文件存在性、字节长度与 Span 边界，**校验阶段读 payload 为 0 字节**！

---

## 五、Python DSL、Python Pass 与 `benchmarks/` 外部函数：打通研究到上线的闭环

1. **Python DSL (`hefra.dsl`) 划清阶段边界**：
   - 在 `mlir-tblgen --gen-python-op-bindings` 自动生成 6 个 Dialect 底层绑定（统一挂在 `hefra._mlir.dialects.*`、保持 `MLIR_BINDINGS_PYTHON_NB_DOMAIN=hefra` 隔离）之上，包一层极薄的 Python 语法糖；
   - 明确区分 **`@dsl.fhe_func`（纯 Stage 1 数学图）** 与 **`@dsl.host_pipeline`（顶层同步宿主编排，连接 `benchmarks/<name>/` 里的 `flow.ext_call`）**，既顺手写混编工作流，又绝不把未定链 RNS 或宿主副作用漏进密码学核心图；
   - **专为多 Agent 快速试错留好两个 L1/L2 免改底座的扩展口**：想加新非线性（如 `silu / sign / sigmoid`）直接注册 `fhe.nonlinear` 配方；想自研黑盒 FHE 算法直接挂 `fhe.custom_call`（前期可走研究态路线 B 接手写 CPU/CUDA `flow.extern_kernel` 快速跑通，后期在同一个语义 ID 下补写路线 A 的标准 `rns.*` 实现对拍替换，上层模型代码零改动！）。
2. **Python Pass 快速试错 → C++ Pass 沉淀**：
   - 直接复用仓库已有的 `hefra.mlir.rewrite` 和 `passmanager`，配合同名暴露的 Python 版 `HwQuery`，30 行 Python 就能验证一种新的融合或放置启发式；确认收益后再沉淀成高性能 C++ Pass 放进 `extensions/`。
3. **开发态 vs 发布态边界透明**：
   - `benchmarks/*` 是 `packaged=False` 的隔离实验区，本地跑 `hefra compile / run` 可以直接加载 `@bench_*`；
   - 真正要打包成独立可部署的 Wheel 时，依赖的外部宿主函数必须 Hoist 到 `extensions/`（`packaged=True`）或随包显式交付版本化原生插件——缺失 provider 时在加载链接期直接报错，绝不默默失效。
4. **CLI 保持完全向后兼容，且编译产物按 Benchmark 物理隔离在 `build/artifacts/` 下**：
   - 在 `python-core/__main__.py` 的旧解析器前分派保留子命令 **`hefra compile / inspect / run`**，同时完整保留现有的 `hefra [flags] script.py`、`--extra-ext` 和 `--build-only`。
   - **为什么模型编译产物放在 `build/artifacts/benchmarks/<bench_name>/`（缓存放在 `build/cache/`），而不是直接丢进 `build/` 根目录或仓库根的 `.hefra_cache/`？**
     1. **不和编译器自身构建树混杂**：`hefra/build/` 根目录已经被 `build.py` 用来存放 C++/LLVM 构建树（`build/llvm/`、`build/profiles/`、`build/release/`、`build/clangd/`、`build/hefra.lock`），模型工件统一收口进 `build/artifacts/`，清理或重编互不干扰；
     2. **保护多 Benchmark 并行隔离**：多个 Benchmark / Agent 同时编译时，如果都写进 `build/model.s1/` 会直接互相覆盖；按 `layers.py` 自动派生到 `build/artifacts/benchmarks/<bench_name>/`（与 `examples/<demo_name>/` 对称），天然零冲突；
     3. **天然兼容 `.gitignore` 与 `check_merge_gate.py` 门禁**：仓库根 [`.gitignore`](../../../.gitignore) 已忽略 `/build/`，而 `scripts/check_merge_gate.py` 会扫描所有未忽略的 untracked 文件校验目录边界——把模型产物放 `build/artifacts/`、本地缓存放 `build/cache/`（避免在仓库根生成未忽略的 `.hefra_cache/`），既不会误提交几百 MB 的 `.s1/` / `.hefra`，也不会触发合并门禁误报；
     4. **安装态彻底解耦**：通过 Wheel 安装的外部用户不会依赖源码仓的 `build/`——显式 `-o <path>` 可写任意目录，缓存默认落在 `$XDG_CACHE_HOME/hefra`（或 `--cache-dir`），完全遵守 [AGENTS.md](../../../AGENTS.md) 运行期不假设源码树存在的红线。

---

## 六、为什么 v0 内部要立 M0 / M1 / M2 三步真机门禁？

再漂亮的蓝图，不落到真机和独立参考库上对拍都只是纸上谈兵。所以我们把 v0 的发布红线拆成层层递进、**全部属于 v0 必过验收**的三个里程碑：
- **M0（CPU 黄金闭环）**：删源码与源权重后重载同一紧凑 `model.s1/`，拿独立大整数参考库逐系数对拍 + 真实加解密，**同步验通 64-bit 单素数与路线 B 双素数目录**，把密码学、确定性 `f64` Scale 对齐（含 `reinterpret_scale` 与 25 步平方定宽）、`x⁴+x`、双素数等价与底层多素数 headroom、非子集 `mod_drop` 拒编、三态数值分析、有理数重缩放夹具（为 v1 Cheddar 锁契约）、VM 所有权和 host-only Wheel 全部验证透；
- **M1（单卡 GPU 闭环）**：把 CUDA Dispatch ABI、精确 SM、对齐/别名/**`u32/u64` 格式错配**拒绝、64-bit 及**真实 `u32` 路线 B 双素数核**与 M0 逐素数 ID 对齐、`offline_rns` vs `coeff_gpu`（含路线 B 大权重回退）+ `online_gpu` `E_enc` 契约、延迟 D2H 不早读、小事件池 `A→B→C` 持旧 Fence 不死锁与超 256 次提交和注入故障无泄漏全部打穿；
- **M2（单机多卡异步闭环）**：在 **≥2 张真实 GPU** 上强制同一条密文走**非对角 EVK 项非零**的 Limb + Digit KeySwitch 跨卡归约（覆盖 64-bit 与 **`u32` 路线 B 双素数跨卡归属**、扩宽 `u64` 归约与 8-rank 溢出决策测试、非均匀 `Q_slice`、紧槽预算、同图混用 `offline_rns` 与 `coeff_gpu` 以及强制 `host-staged` 回退），逐系数对齐 M0 并实测报告冷启动、实际 H2D 字节、每卡峰值显存与稳态耗时。**CPU 回退成功绝不抵扣多卡验收，只有 M2 通过才算发布 Hefra v0。**

具体修改触点、TOML 配置与校验规则、API 签名与完整验收条目见 [05-compiler-system-spec.md](./05-compiler-system-spec.md)。
