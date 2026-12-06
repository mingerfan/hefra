# 02. ABI 设计思路（Why）

这份文档讲清楚三件事：
1. **为什么 Hefra v0 严格只定义两套 ABI——`Dispatch ABI` 和 `Host Function Call ABI`（其他一律不要）？**
2. **为什么 Dispatch ABI 要“分后端各自原生”，并专门堵死对齐、别名、`block_dim`、位宽格式和 CUBIN 兼容这几个真机大坑？**
3. **为什么 Host Function Call ABI 要统一 `@hal.*`、`@param.*` 和 `benchmarks/` 里的外部 C++ 函数，且用严格的 `gather/commit` 协议保住零泄漏？**

具体 C 结构体、函数签名、校验清单与注册宏定义，请看配套规格文档 [02-abi-spec.md](./02-abi-spec.md)。

---

## 一、先钉死边界：只要这两套 ABI，绝不造“第三套 ABI”

在大型编译器工程里，ABI 最容易失控膨胀——动不动就搞出一套动态张量描述符 ABI、一套跨语言对象反射 ABI、一套跨进程 RPC 协议、一套 HAL 插件 C 虚表 ABI……结果每加一个功能都要改五六个跨二进制边界，最后全团队都在写胶水。

Hefra v0 非常克制，**只在真正跨二进制执行边界的两道门上定义纯 C ABI**（小端 64 位平台、`extern "C"`、禁传 STL / C++ 虚表 / 异常，公开结构体自带 `abi_version` 与 `struct_size`）：

1. **Dispatch ABI（执行核调用约定）**：
   - **谁调谁**：HAL 驱动（CPU 线程池 / CUDA Driver） → 拉起设备计算核（包括 MLIR 生成的核和手写离线编好的 `.cubin`）。
   - **气质**：极高频（毫秒甚至微秒级发射）、零额外内存分配、必须贴合目标硬件最自然的传参习惯。
2. **Host Function Call ABI（宿主函数调用约定）**：
   - **谁调谁**：VM 字节码解释器 → 调用宿主侧 C++ 函数（内置 `@hal.*`、`@param.*`，以及工程师或 AI Agent 在 `extensions/`、`benchmarks/` 里写的自定义 C++ 函数 `@ext_*`、`@bench_*`）。
   - **气质**：控制面调用、必须极其好写、必须严格防寄存器踩踏和内存泄漏、必须兼容 `hefra` 的 `-fno-exceptions` 扩展构建规则。

**以下东西明确不属于第三套 ABI，绝不画蛇添足**：
- 离线 `.hefra` 文件的 64B Header/TOC 格式与 VM opcode 编码属于内部持久化格式（归 [04-runtime-spec.md](./04-runtime-spec.md) 管）；
- HAL 内部 C++ 驱动类、单进程多卡 NCCL `ChannelProvider` 都编译在同一份 Runtime 库内部，不需要强包成第三方动态插件 ABI；
- 扩展编译期生成的代码注册桥是构建系统内部胶水，直接沿用 `hefra` 已有模板。

---

## 二、Dispatch ABI：为什么“分后端各自原生”，且把 6 个真机硬坑先堵死？

### 1. 为什么不强行把 CPU 和 CUDA 揉成一个 C 结构体？
- **CPU 核**跑在宿主机线程池里，一次函数调用负责执行一个逻辑 workgroup（块）。把本次 Dispatch 共享的不变状态（指针数组、长度数组、常量数组、grid/block）和单个 workgroup 独享的坐标 + 线程局部 scratch 拆成**两个极简 C 结构体**传给 `extern "C"` 函数，既干净又安全。
- **CUDA 核**通过 `cuLaunchKernel` 拉起，GPU 线程自带硬件寄存器 `blockIdx / gridDim / blockDim`。如果强迫 CUDA 核也去解包嵌套的 C 结构体指针，不仅平白多一次设备端间接访存，还会让手写 `.cu` 优化核变得非常别扭。
  - 所以 CUDA 侧直接走**扁平参数表**：前面 B 个设备指针（已经加好 `subspan` 偏移），后面 C 个 `uint64_t` 标量常量，由驱动打包成宿主参数槽指针数组 `kernelParams[]` 直接喂给 `cuLaunchKernel`。
  - **最大收益**：编译器 MLIR→NVPTX 生成的核，和人在 `benchmarks/` 里手写的极致 CUDA NTT/KeySwitch 核，完全共用同一套零开销 ABI，零适配垫片！
- **所有 push constant 统一是 `uint64_t`（不用 IREE 的 `uint32_t`）**：FHE/RNS 里的素数（近 60 bit）、Barrett/Montgomery 预计算常数（64 bit）和超大密文/EVK 切片字节偏移（动辄 >4 GB）全都是 64 位，用 `uint64_t` 省掉一切高低 32 位拆拼脏活。

### 2. 两轮深审堵死的 6 个 Dispatch 真机硬坑
如果只写了上面那套美好设想就开工，真机联调一定会撞上这 6 堵墙：

1. **硬坑 1：`block_dim = 0` 不能既表示“实际值”又表示“待推断”！**
   - 早期草稿写了 `block_dim = 0` 代表由 dispatch 指定，结果 `HefraCommandBuffer::dispatch` 接口里根本没传 `block_dim` 和 `dynamic_shared_bytes`！
   - **定案**：`grid[3]`、`block[3]` 和 `dynamic_shared_bytes` 从 `flow.dispatch` 一路显式保留到 `stream`、`hal.command_buffer.dispatch` 和驱动 launch；固定值也同步写进导出元数据核对，`0` 绝不兼任待推断。
2. **硬坑 2：Arena 起点 256B 对齐 ≠ 切片后还对齐！**
   - 就算大 Arena 根指针满足 256 字节对齐，切一个 `subspan(offset = 8)` 出来，最终地址立刻不再是 256B 对齐，向量化加载直接触发对齐错误。
   - **定案**：所有 Binding 统一追踪 `(root_alloc_id, checked_abs_offset, length)`，嵌套 subspan 校验父边界并只累加一次绝对偏移，编译期和 launch 前共同核对最终地址对齐。
3. **硬坑 3：不敢乱加 `__restrict__` ≠ 允许任意读写重叠！**
   - 去掉 `__restrict__` 只是不向编译器做无别名承诺，绝不代表硬件可以安全跑任意部分重叠的读写——比如一个并行核从 `buf[i]` 读、往 `buf[i+1]` 写，哪怕两端都对齐且不越界，不同线程之间也会互相踩死！
   - **定案**：默认禁止任何 `RW` binding 与其他 binding 在底层 `(root_alloc_id, interval)` 上交叠；只放行“全 `RO` 重叠”和核元数据明确声明的“完全相同 span 的安全 `in_place_pairs`”；只有在编译器与 launch 校验器共同证明无交叠的变体上才标注 `noalias / __restrict__`。
4. **硬坑 4：CUDA CUBIN 绝不满足 `actual_sm >= target_sm`！**
   - 很多人误以为 `sm_89` 编的 CUBIN 能直接跑在 `sm_90` 上——这是错的，**只有虚拟 ISA 的 PTX 才向上兼容，实体机器码 CUBIN 必须精确匹配 SM 与特性后缀**（如 `sm_90a`）！
   - **定案**：严格离线 AOT 下只装最终 `.cubin` 并做**精确 SM 匹配**；PTX 仅作为编译机离线喂给锁定版 `ptxas` 的中间产物（若另设允许 Driver JIT 的开发 Plan，必须显式标为非严格 AOT，绝不静默兜底）；手写 `.cu` 必须离线编为 `.cubin` + 契约 sidecar，绝不把宿主机 `.o` 当 CUDA module 装入。
5. **硬坑 5：CPU 静态链接符号冲突与多线程错误收敛**
   - 固定导出符号 `hefra_cpu_executable_query_v1` 适合独立 `.so` 按 DSO 句柄 `dlsym` 查询；若多个可执行体静态链接，必须按 executable 摘要区分符号名。线程池里只要有任意一个 workgroup 返回非 0 错误码，通过原子 `first_error` 收敛并将整次 Dispatch 判失败，绝不发布半截结果。
6. **硬坑 6：GPU 引入 32-bit（`u32`）RNS 后，光靠“最小字节数”拦不住 `u64/u32` 混传！**
   - 好消息是：Dispatch ABI 的调用约定本身（原始字节指针、长度、`uint64_t` 标量常量槽和 Host Call ABI）**一行都不用改**，就能同时跑 64-bit 和 GPU 32-bit 路线 B 核；
   - 唯一的暗坑是：一块 `u64` 缓冲的字节长度正好是同尺寸 `u32` 缓冲的 2 倍，只查 `actual_len >= min_byte_length` 根本拦不住误传！所以导出元数据里显式加了 `binding_format`（标明 `canonical_u32_le / canonical_u64_le / i64 / f64`），加载与 launch 前一眼拦死。

---

## 三、Host Function Call ABI：怎么做到统一、安全、零泄漏、兼容 `-fno-exceptions`？

### 1. 为什么把 `@hal.*`、`@param.*` 和 `@bench_*` 统一成一套 2 槽 C ABI？
如果 VM 调内置 HAL 是一套机制，调 Benchmark 自定义 C++ 函数又是另一套机制，两套维护成本会立刻翻倍。把所有宿主调用统一收口到唯一的 `HefraHostFn` 签名（输入输出严格拆成 `i64_args / ref_args / i64_rets / ref_rets` 四段连续数组，与 VM 的 2 槽模型一一对应），带来三个直接好处：
- 纯 C ABI 零结构体对齐黑魔法，不依赖特定 C++ 编译器版本；
- 扩展函数拿到 `HefraHostCallContext` 就能通过回调安全操作原子引用计数和分配 `HostView`，无需链接整个 Runtime；
- 加载字节码时一次性链接并校验 `HefraHostFnSignature`，热路径零重复检查。

### 2. 为什么 v0 坚决禁用“异步用户外调”？
听起来“让用户 C++ 函数直接拿 `CUstream` 和 `Fence` 异步插手 GPU 调度”很酷，但仔细一盘全是暗雷：用户函数怎么借出并归还正确的 CUDA context/stream？怎么防止第三方库在后台线程读了一个已经释放的 `HostView`？异步报错了怎么安全通知全图 drain？

在 v0 里，用户要加速 GPU 重算子已经有了零开销的 **`flow.extern_kernel`（手写 CUBIN）**，根本不需要在宿主外调里冒险搞异步！所以 v0 定死：
- **用户外调一律纯同步**：输入只能是只读 `HefraHostBufferView`（明确带 `dtype / shape / byte_length`），输出只能是新分配的可写 `HefraHostBufferView`；
- **防早读 & 防早释**：编译器在 `flow.ext_call` 之前强制完成分片 gather 和 **D2H 拷贝并 `await` 完 D2H 完成点**（绝不只是等 GPU 计算核完！）；如果返回的新 `HostView` 后面要异步 H2D 传回 GPU，其底层存储必须挂载到该 H2D 的在途完成票据上**保活到 H2D 完成**，而不能宿主函数一返回就释放。

### 3. 为什么 `OP_CALL_IMPORT` 必须走 `gather → 清零临时 ret → 校验 → commit`？
看一个极容易写翻车的反例：Suppose 指令 `vm.call.import @foo(%r0, %r0) -> (%r0)`——同一个寄存器 `%r0` 既作为输入传了两次，又作为返回值写入目标槽！
- 如果直接把原帧寄存器地址交给 callee，或者 callee 写到一半报错返回，原帧里的旧对象要么被提前覆盖泄漏，要么被清理器重复 `release` 直接段错误！
- **标准解**：
  1. 先把非连续寄存器 **gather** 到局部 scratch 数组（原帧保持原样不动，输入 ref 均为借用，禁止 callee 释放）；
  2. 输出写入独立清零的临时数组 `tmp_ref_rets[]`（每个非空返回 ref 必须自带 `+1` 所有权）；
  3. 确认 `status == OK` 且全部返回值的非空性、类型、shape 合法后，再无失败地 **commit** 进原帧，并在移入新值**之后**释放被覆盖的旧槽引用；任何失败只清理 `tmp_ref_rets[]`，原帧分毫未伤！
- 同时，`HefraVmRef` 对扩展完全不透明，内部引用计数必须用**真正的原子操作**（`relaxed` retain、`acq_rel` release、严禁从 0 复活），不能写个普通 `int32_t` 加行注释假装线程安全。

### 4. 为什么要专门适配 `hefra` 的 `-fno-exceptions` 编译选项？
查阅 [extensions.cmake.j2](../../../python-core/templates/extensions.cmake.j2) 可知，`hefra` 编译所有 L1/L2 扩展 `.cpp` 时强制开启了 `-fno-exceptions`。因此 `HEFRA_REGISTER_EXT_FUNCS` 宏和扩展注册逻辑里**严禁使用 `throw`**：
- 扩展 `.cpp` 只把不可变签名和函数指针提交给进程唯一的 `HefraHostFnRegistry`（不借用 MLIR 的 Pass 注册表），遇到前缀违规或同名不同实现冲突时返回静态 C 错误文本；
- 等控制流回到支持异常的 nanobind 绑定层（`ExtensionBindings.cpp.j2`）再统一翻译成 Python `RuntimeError` 抛出。

---

## 四、小结

Hefra v0 的 ABI 哲学一句话说透：**只守两道真边界（Dispatch + Host Call），贴着硬件原生形态走，把对齐、别名、SM 精确匹配、寄存器原子所有权和 `-fno-exceptions` 全部白纸黑字钉死在规范里，零隐藏魔法。**

完整 C 头文件与逐项契约见 [02-abi-spec.md](./02-abi-spec.md)。
