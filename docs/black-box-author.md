# Hefra 黑盒作者契约：`SyncHostFunction`

给实现或评审黑盒的人和代码生成 Agent。**一次逻辑调用只进入一次宿主 C 函数**。它拿到所有 rank 的输入和输出，不是每张 GPU 各调用一次。宿主表示控制流所在的位置，不表示数据在主机。本文描述新实现；旧的 `HOST_VIEW` 二进制见[兼容说明](external-kernels.md#legacy-host-views)。

## 1. 先确定语义，再选择实现

- 自定义操作使用 `CustomContract` 和研究态 Route B 的 `fhe.custom_call`；已验证的内建算子也可直接选择实现（见[定型 FHE 的选择](external-kernels.md#planned-fhe-selection)）。Stage 1 不写入路径、设备、SM、传输策略。Stage 2 按 `(semantic_id, contract_sha256)` 逐站点选择。核对 **`call.params`、上下文、输入输出类型、域、scale、有序 basis、N、字宽和实际目标**。不支持就拒绝绑定，不更改逻辑契约来迎合代码。
- 新实现用 v3：各 1–256 个静态输入和输出。同一 Plan 的 N 和字宽相同，每个逻辑端口独立指定有序 basis、分量和精确 scale；均为 NTT 域的 canonical u32/u64。CT2/CT3 是密文，不能解密；PT 是已编码的单分量多项式，不是原始浮点张量。可重复读同一输入，**禁止原位**。即使图中不用某个结果，也有独立目的地，必须写完。未认证的数值结论是 `Unknown`。
- 若实现本身是单设备工作组或 CUDA kernel，用 [CpuKernel / CudaKernel](external-kernels.md)。`CudaKernel` 放置不满足必须报错。需要在一个控制流内处理现有的一个或多个分片时，明确选择 `SyncHostFunction`。不要写逐卡 selector 循环，不要请求隐式 gather、转换或 fallback。

```python
from hefra.stage2 import SyncHostFunction

def select(call, target):
    # author_supports 和 images 由作者提供。核对每个输入和输出，而非只看第一个。
    if not author_supports(call, target):
        raise ValueError('unsupported ciphertext or target')
    return SyncHostFunction.ports(
        symbol='bench_myop_transform', image=images[target.backend, target.width], entry='run')
```

`symbol` 是独立授权的 VM import 名，`entry` 是镜像内的入口名。端口由编译器从已验证的 SSA 派生，不手抄形状。站点参数默认为 `call.params`；可用 `ports(..., params={...})` **替换**为实现配置，如带版本的 profile 摘要。C 端的 `ctx->params` 是规范 JSON 对象（UTF-8、键排序、无空白、末尾附 NUL，`params_size` 不计 NUL，最多 65536 字节）。每个站点都必须检查配置；它不是私钥、指针或不受信任的动态加载路径。

## 2. C 入口与借用范围

以 [SDK `ExtFunc.h`](../include/hefra/ExtFunc.h) 或 [standalone `runtime.h`](../runtime/include/hefra_rt/runtime.h) 为准。使用 `HefraHostFn`，不依赖 C++ HAL 对象布局，不注册 Python 回调。可直接构建的 [butterfly 样例](../benchmarks/buffer_butterfly/README.md) 把逻辑契约、selector、C 镜像、Makefile 和独立部署对拍都放在一个 Benchmark 目录中。

1. 先把 `out_status` 设为非 OK。检查 `base->abi_version == HEFRA_BUFFER_CALL_ABI_VERSION_V3` 和 `base->struct_size == sizeof(HefraBufferCallContextV3)` 后再将 `base` 转为 `const HefraBufferCallContextV3 *ctx`。检查两份 ref 实参、零整数、零返回槽、输入输出个数、`ctx->inputs[p]` 和 `ctx->outputs[p]`、`ctx->dtype`。**`HEFRA_DTYPE_*` 不是 `HEFRA_FORMAT_*`。**
2. `args->ref_args[0]` 是只读源，`[1]` 是 Hefra 已分配的可写目的地。均为不可变的 `LIST<BUFFER>`，分别按 `[input][rank]` 和 `[output][rank]` 展平。调用 `ctx->get_shard(base, args->ref_args[direction], p, r, &s)`，`p` 是该方向的逻辑端口索引，`r` 是 Plan rank 顺序的**索引**；返回 0 表示查询失败。不得传其他列表、单个 Buffer 或复用旧调用的 context。
3. 每份描述符检查 `is_writable`、`device_kind`、`limb_count` 和映射。空 rank 仍有位置且查询成功，`buffer == data == NULL`、`limb_count == span_bytes == 0`；跳过它，不解引用。禁止写输入，禁止假设输出已清零。写满每个有效输出元素，值须在对应模数范围内。
4. `ref_type_of` 可用；分配 `HOST_VIEW`、retain 和 release 回调为空。所有 ref、描述符中的指针及设备上下文仅在本次调用内借用。禁止释放、缓存、跨调用持有或交给未在返回前结束的线程。即使地址相同，Arena 在返回后也可能立即改作他用。

### 按字节寻址

选取本方向的 `HefraBufferPort port`。令 `j = s.limb_indices[i]`，则局部 limb `i` 对应该端口的 `port.basis[j]` 和 `port.moduli[j]`。当前 native 目录以素数本身为 ID，两数组元素均为 **uint64_t**，不要截为 32 位。`s.data` **已经包含子区间偏移**。对 `c < ncomp`、`i < limb_count`、`k < ring_degree`：

```text
byte_offset = c * s.component_stride_bytes + i * s.limb_stride_bytes + k * word_bytes
byte_offset + word_bytes <= s.span_bytes
```

按输入、输出各自的 stride 计算，检查乘加不溢出。`span_bytes` 是从首地址到最后一个有效字节末尾的跨度，中间可能有洞，不能当作可整块读写的有效长度。**不读写 padding**。例如 `[q0,q1,q2]` 两卡按 `[0,2]`、`[1]` 分片：短 rank 的公开 I/O 分量步长为两行，内部紧凑分量步长可能只有一行。使用查询结果，不要在作者代码中重新推断布局。

## 3. 同步和错误责任

| Hefra 负责 | 作者负责 |
|---|---|
| 等待已排程的上传、计算、fill、通信及 Arena 复用依赖，绑定实际设备和受限子区间 | 黑盒内部的数据依赖、所有跨设备/主机传输、临时内存、私有 stream、第三方库和并发安全 |
| 成功返回后才放行后继，失败停止本次执行并收尾；管理公开 I/O | 成功或失败都必须在返回前结束所有访问借用内存的操作；清理私有资源、恢复调用线程的上下文，最后设置状态 |

- CPU：`data` 是主机地址，`context == NULL`、`device_ordinal == -1`。CUDA：`data` 是设备地址，不能由 CPU 解引用。`logical_rank` 不等于 `device_ordinal`；按实际 `CUcontext` 切换，常用 `cuCtxPushCurrent` / `cuCtxPopCurrent` 成对保护每个分支。不要销毁或重置借用的 context。
- 可直接在卡上计算、显式跨卡通信或自行经 CPU 中转。不能假定 peer access、默认流同步、异步复制已完成或 Hefra 将替你等待。只同步自己提交工作的必要事件/流；包括部分提交失败时已经启动的工作。不要依赖 Hefra 的私有 stream 或全局 drain。
- 仅在所有有效输出可读时设 `HEFRA_STATUS_OK`；失败填非 OK 和 NUL 结尾的 `message`。不要抛异常穿越 C ABI。失败时不会提交下游或交付模型输出，但不会回滚作者已做的外部副作用。原生代码受信任，检查不是沙箱。

## 4. 两种交付方式，使用同一作者签名

**优先将 DSO 嵌入模型。** 导出唯一宿主查询 `hefra_host_executable_query_v3`，不是 CPU dispatch 查询。示意（C11，`run` 已实现）：

```c
static const HefraRefTypeId refs[] = {HEFRA_REF_LIST, HEFRA_REF_LIST};
static const HefraHostExport entry = {
    "run", run, {0, 2, refs, 0, 0, NULL}, HEFRA_DTYPE_U64, 0};
static const HefraHostExportTable table = {
    HEFRA_BUFFER_CALL_ABI_VERSION_V3, sizeof(table), 1, 0, &entry};
__attribute__((visibility("default")))
const HefraHostExportTable *hefra_host_executable_query_v3(void) { return &table; }
```

表、字符串和签名数组存活至 `dlclose`；嵌入方式 `user_data == NULL`，不要用构造器做注册。Linux ELF64、PIC、目标架构基线，C++ 需 C linkage。依赖限[基础系统库](external-kernels.md#dispatch-contract-in-this-version)，CUDA 的新版镜像还可直接链接 Driver API `libcuda.so.1`。不能依赖私有 DSO、`libcudart`、RPATH/RUNPATH 或作者目录。编译机只静态审计 ELF 并固化字节，部署时 `session_open` 校验查询表。同一 DSO 不得导出多个 ABI 查询。

**由服务进程预注册**时，用 `SyncHostFunction.ports(symbol=...)`，在同一个 Runtime 开 Session 前调用 `hefra_register_buffer_fn_v3(symbol, run, dtype, user_data)`，成功返回 NULL。代码和 `user_data` 必须持续有效；私有 EVK、表、Engine 和 workspace 均由作者管理，不要把 `required_evks` 当成私有密钥传递通道。注册表是进程级，不同密钥域应隔离。编入 Python 包的 Runtime 只允许有宿主注册权限的已选扩展前缀，纯 Python 适配包不自动获得此权限。不能与嵌入方式争用同一个 symbol。

**兼容性**：旧 `SyncHostFunction(...)` 与 `SyncHostFunction.registered(...)` 的一入一出同类型限制不变，v2 仍使用 `hefra_host_executable_query_v2` / `hefra_register_buffer_fn` 和旧 `get_shard` 签名，见 [v2 示例](../tests/fixtures/sync_host_buffers.c)。不同 symbol 可在同一 Plan 使用 v2 和 v3。

两种方式都需要受信任的整包 SHA-256、研究授权和独立 import allowlist（含所用的 HAL/参数导入和作者 symbol）。不要从待执行包自行生成批准列表。不要在同一 Plan 混用旧宿主视图与新借用接口。公开模型 I/O 和顶层 f64 编排仍按原契约。多卡模型对外返回完整密文时，Hefra 按需在末尾归集有效行；这不意味着黑盒会收到已归集的数据。

## 5. 交付前的最小证据

- CPU 整数 oracle 逐余数对拍，覆盖非零 offset、连续调用、同一输入的多消费者、短 rank、空 rank、两种字宽和失败清理。记录每站点真实调用次数，不能以输出尺寸代替。
- 目标 GPU 数量真机运行，颠倒 UUID 映射、同一 Session 更换输入再跑。区分公开 I/O、Hefra 算子需要的 collective 与作者自己的传输。嵌入路径应在没有作者原文件的干净进程中工作。
- 参考[可导出验收套件](../tests/test_stage2_sync_host_buffers.py) 和[运行步骤](handoffs/stage2-sync-host-call.md)。没有实际硬件就明确标为未验收。
