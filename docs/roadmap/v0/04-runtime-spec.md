# 04. Runtime 详细规格（Spec）

本文档给出 Hefra v0（单机多卡完备版）Runtime 的离线 `.hefra` 落盘二进制格式、启动 4 步校验、HAL 6 对象内部接口、无回绕独占事件池 `HefraFence`、单进程多卡 NCCL 协议、外部参数仓及 2 槽 VM 执行规格。

> **架构边界说明**：以下 C++ 类与二进制格式属于 Runtime 内部模块设计，不是第三套跨语言插件 ABI；唯一对外稳定的两套 C ABI 见 [02-abi-spec.md](./02-abi-spec.md)。

---

## 一、离线 AOT `.hefra` Bundle 落盘格式与 4 步启动校验

### 1.1 纯小端 POD 落盘格式（零内存指针、全相对偏移）

```c
// 固定 64 字节文件头（little-endian）
typedef struct HefraBundleHeader {
  char     magic[4];         // "HFR0"
  uint16_t major_version;    // 1
  uint16_t minor_version;    // 0
  uint64_t file_bytes;       // 完整文件字节数（防截断）
  uint64_t toc_offset;
  uint32_t toc_count;
  uint32_t flags;
  uint8_t  toc_sha256[32];   // TOC 表整体 SHA-256
} HefraBundleHeader;         // static_assert(sizeof == 64)

// 固定 64 字节段目录项
typedef struct HefraTocEntry {
  uint32_t kind;             // PLAN_INDEX | PLAN_META | VM_CODE | IMPORTS |
                             // RODATA | EXEC_META | CPU_ELF | CUDA_CUBIN | PARAM_INDEX | HOST_ELF
  uint32_t id;               // 段唯一 ID（无重复）
  uint64_t offset;           // 相对文件头的字节偏移
  uint64_t length;           // 字节长度
  uint32_t alignment;        // 段对齐要求
  uint32_t flags;
  uint8_t  content_sha256[32];
} HefraTocEntry;             // static_assert(sizeof == 64)
```

- 所有段引用仅使用整数 `id / offset / length`，严禁写入 `void*`、`size_t` 或编译器相关 struct padding；
- `PLAN_META / EXEC_META / PARAM_INDEX` 采用版本化 UTF-8 canonical JSON（大整数用规范十进制字符串，正有限 `binary64` Scale 统一用 16 字符小写十六进制 `scale_bits` 字符串；二进制格式固定小端 `u64`），显式携带 `feature_bits`（遇未识别/未启用特性如 v1 有理数重缩放或未授权的研究态 `rns.opaque_call` 须 fail-closed 拒载）、Plan 最终数值结论（如受未经数值审批的路线 B 核影响则记录为 `Unknown`）与物理存储格式 `residue_format`（`canonical_u32_le / canonical_u64_le`）；`PARAM_INDEX` 显式区分 4 类参数 scope：`raw`（紧凑原始权重）、`coeff`（`i64[N]` 舍入整数系数）、`pt`（RNS/NTT 明文）与 `evk`（评估密钥），部署包仅交付所选 Plan 实际用到的内容（Fat Bundle 按内容 SHA-256 共享，不强制同时打包三份表示）；
- 研究态 Plan 可有 `host_imports`：`[{"entry":...,"image_id":...,"import":...}]` 将已授权的 HIM1 名字绑定到包内 `HOST_ELF` 的查询表入口，绝不复用 `EXEC_META`。空数组表示仅使用已注册的同步宿主实现；缺省保持原语义。两种模式都要求独立的整包摘要、研究授权和逐名 allowlist。只有宿主调用而无设备核时不发射 HDS1 或占位设备镜像。
- `host_buffer_sites` 存在时，`host_imports` 必须存在且全部为 v2；否则保持 v1 单设备行为。按执行顺序记录 `version=2, import, degree, ncomp, basis, src, dst, src_padded, dst_padded`（有序素数及字节偏移为十进制 u64 字符串）。rank 序号 r 拥有 `r::G` 的工作基，分别按公开 I/O 或紧凑 stride 绑定 arena 0 中的非别名 subspan。只在 Session 解析部署 UUID 后绑定地址与上下文，禁止序列化指针。等待相应 fence，成功同步返回才发布已完成信号；失败不提交后继，按原有规则 drain 并隔离该 Session。详见[作者契约](../../black-box-author.md)。
- S0 单设备 CPU Plan：`EXEC_META.image_id` 引用内嵌 `CPU_ELF`，`cpu_launch_id` 引用专属 `RODATA` 中的小端 `HCL1` 记录（逐字段编码见 `runtime/include/hefra_rt/bundle.h`）。其中的目标指纹、入口名、launch 几何、队列及绑定跨度与 ELF 导出表在打开时校验；无参数挂载时传 `deployments=NULL`。整包可信 SHA-256 与 import allowlist 始终由部署方提供，不从包内推导。
- S1 单设备 CPU Plan 可改用 `PLAN_META.dispatch_table_id` 引用专属 `RODATA` 中的小端 `HDS1`（不得混用 `HCL1`）：每个 `EXEC_META` 仅加载一次，每个调度点独立校验入口、绑定及长度规则；仍须整包可信 SHA-256，仅允许无部署或仅挂载参数。
- S2 单设备 CUDA Plan 使用 `HDS1` v2：每个 `EXEC_META.image_id` 指向 `CUDA_CUBIN`，`cuda_meta_id`（与 `cpu_launch_id` 互斥）指向独占的 `HCK1` RODATA。部署只绑定可信整包摘要、import allowlist、所选 Plan 的非零 CUDA UUID 和可选 mounts；`exec_count=0, executables=NULL`。逐个镜像加载一次，校验 ELF64、精确 SM/feature 和紧凑 8 字节参数槽，不走 PTX JIT。
  - `HCK1`（小端、无填充/尾随字节、≤16 MiB）：`<4sIIIII>` = `HCK1,1,0,target_sm,target_feature_flags,kernel_count`（1..16384）。按 ordinal 顺序，每核 `<8I>` = `binding_count,constant_count,fixed_block[3],max_dynamic_shared_bytes,in_place_pair_count,0`；随后依次为逐 binding 的 `u8 access`、`u8 format`、`u32 min_align` 数组、`<2H>` 的 `(RO,RW)` 原位对数组和 `u8` 长度前缀的 ASCII 名。binding/constant/pair 上限分别为 4096/64/4096。
  - `HDS1` v2 头 `<4sIIIQ>` = `HDS1,2,0,site_count,cpu_target_hash`（1..16384 点；CPU 为宿主基线，CUDA 为 0）。每点 `<14I>` = `exec_meta_id,kernel_ordinal,rank=0,queue,grid[3],block[3],shared_bytes,constant_count,binding_count,site_flags`，后接与 v1 相同的绑定和入口名。仅定义 `site_flags & 1` (`init_only`)，拒绝未知位；v1 仍仅支持 CPU 且该字段必须为零。
  - 多卡或多密文输出使用有序 `resources.output_spans`，包括无 HDS1 和设备镜像的纯宿主或纯通信 Plan。多卡最终输出按需通过 HCG1 `gather_limbs` 或连续 Transfer 归集，与回调内部的数据搬运无关。每项为 `{"byte_length":"384","offset":"64","rank":0}`，长度和偏移是十进制 u64 字符串，`rank` 为设备下标；单设备只能是 0。必须有 1..64 项，完整覆盖各自一个密文，正长度、整留数对齐、在本卡 Arena 内；同卡可完全重复，不得部分重叠。所有输出累计不超过 64 MiB，重复项也计费。Session 链接时按顺序检查 HIM1 的 HOST_VIEW 个数、类型、秩一形状和字节数。单设备单输出保留原下载 ABI，无需此字段。
  - `resources.persistent_bytes` 为可选十进制 u64 字符串，默认 `"0"`。正值预留独立清零的根，资源号 `HEFRA_RESOURCE_PERSISTENT=0xFFFFFFFF`。打开时按实际核契约拒绝非 `init_only` 点的 RW 绑定；运行时只允许在 `vm.initializer` 中提交 `init_only` 点。推理只能通过 RO 调度绑定读取常驻表；传输类 builtin 不可寻址该根。
  - `resources.slot_bytes` 可选（1..4096 个正 u64 十进制字符串）；声明时，`2+s` 是容量固定、可按子跨度定型的物理参数槽。受 allowlist 控制的 `param.load_slot(i64 ordinal,i64 slot_idx) -> ()` 检查挂载描述符、槽容量及目标跨度后按序装载。`param.load(i)` 等价于选槽 `i`；未声明数组时保留每个参数一个定型槽。
- S3a `HDS1` v3 沿用 v2 的头和站点布局，CPU 与精确 SM 的 CUDA 均可用。单设备 `rank=0`；显式域中 `rank` 是 `logical_ranks` 的**下标**（不是逻辑 ID 或 CUDA ordinal）。每表 1..262144 点、≤64 MiB（CPU v1 同此上限；v2 仍为 1..16384 点、≤16 MiB）。除 `INIT_ONLY` 外，仅允许位 `HEFRA_SITE_FLAG_STATIC_CONSTANTS = 1 << 1`；置位时，入口名之后紧跟 `constant_count` 个小端 `u64`，验证阶段即检查所有绑定的 `min_bytes + bytes_per_constant * c`。无尾随字节。每个镜像在各 rank 上分别链接；CPU ELF 只物化一次。
- `HDS1` v4 将**调度位置**与**启动描述**分开。小端头 `<4sIIIQII>` = `HDS1,4,0,N,cpu_target_hash,U,D`（32 字节），后接 D 字节的 U 条完整 v3 记录，再接 N 个小端 `u32` 描述 ID，无填充及尾随字节。`1 ≤ N ≤ 2097152`（含初始化），`1 ≤ U ≤ min(N,262144)`，`32+D+4N ≤ 64 MiB`。每个 ID 都小于 U，首用顺序必须完整覆盖 `0..U-1`。记录不可越过 D 的边界。沿用 v3 的 CPU/CUDA、显式域、标志、常量与绑定校验。
  - VM 中 `site_id` 和 `start,count` 一律索引 N 个**位置**，不是字典下标。Session 只链接、干跑 U 份描述并持有自己的索引。调用按位置逐次检查阶段和动态常量、记录和计数；槽内容变化不改变描述，也不能消除提交。v4 单批按每次引用的记录原始字节数累计，超过 64 MiB 或单批点数上限时整批拒绝，不能先提交前缀。
- 多卡 Plan 可通过 `PLAN_META.collective_table_id`（规范 JSON 中在 `dispatch_table_id` 之前）独占一个 `HCG1` RODATA；不可复用为 VM 常量或其他 launch 元数据。仅限有 `logical_ranks` 和 `transport` 的显式域。部署方提供 `(logical_rank, uuid)` 映射，`collective_count=0, collectives=NULL`；不允许覆盖内嵌组。`p2p` 不会静默回退为 `host_staged`，`nccl` 拒载。
  - `HCG1`（小端、无填充/尾随字节、≤16 MiB）：头 `<4sIII>` = `HCG1,version,0,record_count`（1..16384）。无新记录时仍发 v1。v2 可交错存放新旧记录，所有 VM 调用共用按提交顺序编号的表下标。v1/v2 的原集合操作均为 `<4IQ>` = `op,root,limbs,0,coeffs`；`op` 为广播(1)、全收集(2)、模加全归约(3)、单根循环行收集(4)，仅 (1)、(4) 可指定非零根下标。归约额外编码 `limbs` 个小端 `u64` 模数（奇数且大于 2，u32/u64 分别小于 2^32/2^60，在截断前校验）。随后按域顺序，每 rank 一条 `<IIQQ>` = `send_resource,recv_resource,send_offset,recv_offset`。单份载荷为 `limbs * coeffs` 个留数，全收集接收 `rank_count` 份；校验非零尺寸、乘积、元素对齐、资源容量与收发不重叠。广播非根的发送资源/偏移必须全零。可用 Arena、workspace、格式匹配的参数槽或可复用的 raw 槽，不可用常驻根。
  - v2 `TRANSFER` (5)，固定 48 B `<6I3Q>`：`5,src_rank,dst_rank,src_resource,dst_resource,0,src_offset,dst_offset,byte_length`。两个不同的域内下标，资源只可为 Arena (0) 或 workspace (1)，偏移及长度按留数宽度对齐，区间非空且不得越界。不能用 `hal.collective_async` 访问该记录，反向亦然。`inspect_bundle` 的 `collective_groups` 保留表记录总数，另列 `collective_version`、`transfer_count`、`reduce_scatter_count`。
  - v2 `REDUCE_SCATTER_MOD` (6)，仅用于 CUDA P2P。头 `<4IQQ>`：`6,Q,E,0,N,contributors`，`0<Q<E≤128`、`1≤N≤65536`、非零 u64 贡献者掩码不越域；随后 E 个已校验模数和每 rank 一个 `<IIQQ>`，仅限 Arena/workspace。置位者发送 `[2,E,N]`；有 `k=|range(rank,Q,G)|>0` 行的 rank 接收 `[2,k+E-Q,N]`（本地 Q 后接完整 P）。空端资源号和偏移均为 0。每个消费者在自己的通信流启动一个网格，仅读所需行，按模数逐项加；不以部分和不溢出为前提。`collective_p2p_bytes` 含拷贝字节与该核请求的远端操作数字节，不是硬件链路计数器。
  - `GATHER_LIMBS` (4) 每组处理一个密文分量。rank `r` 的连续本地行 `j` 对应全局行 `j*G+r < limbs`；不发送 padding。只有 root 接收一份 `[limbs,coeffs]`，按全局行序直接写入，root 也可以没有发送行。空发送和非根接收的资源号与偏移必须均为零。P2P 区分本地 D2D 和远端字节；`host_staged` 逐块中转而不在宿主拼接完整结果，含本地行的中转 D2H/H2D 都是执行成本。
- 同步 `hal.dispatch(site_id)`、`hal.dispatch_range(start,count)` 接受零常量或内嵌静态常量点；区间不得越过已验证站点表（同步单批 v1/v3 最多 262144 点，v2/v4 最多 16384 点），逐点提交并等待，遇错即停。`hal.dispatch_c1..c4(site_id,常量...)` 只用于动态常量。
- 外部 `@raw / @coeff / @pt / @evk` 只能引用受控 `ParamStore` 中的内容 ID 或受信 keyset manifest，**禁止在 Bundle 中嵌入任意宿主机绝对路径**；
- 安全信任提示：SHA-256 负责完整性校验；因离线包可含原生 CPU/CUDA 代码，生产部署应确保包来自可信构建链（按需配合部署 allowlist）。

### 1.2 4 步启动体检（任一步失败绝不发布可用 Session）

1. **控制面格式与字节码验证**：校验文件长度与 Header 全部结构字段、TOC 及小体积控制段（`PLAN_INDEX / PLAN_META / VM_CODE / IMPORTS / RODATA / EXEC_META / CPU_ELF / CUDA_CUBIN / PARAM_INDEX / HOST_ELF`）的 SHA-256、无溢出/无越界/无重叠、无重复 ID、必需 feature；静态验证 VM 字节码的指令边界、跳转目标、寄存器索引、先定义后使用、循环/资源上限，拒绝未知 opcode 或越权 import。
2. **真机探测与逻辑设备绑定**：枚举可见设备，建立逻辑设备 `@gpu0..@gpuN` 到物理 UUID/实例的 1:1 映射（不假定 ordinal 等于 rank）；核对 CPU ISA / CUDA **精确 SM 与 feature suffix**、驱动版本、队列数、domain 成员、NCCL 能力；对要求 P2P 的链路实测 `cudaDeviceCanAccessPeer` 并实际执行 `cudaDeviceEnablePeerAccess`（声称 NVLink 却无法验证则直接跳过该 Plan）。
3. **I/O、导入函数与参数仓元数据校验（不对 GB 级 payload 重算 SHA-256）**：按 `PARAM_INDEX` 声明的表示类型（`raw / coeff / pt / evk`）逐项校验描述符、`context_id`、`keyset_id`、`encoder_convention`、`basis_at_level` / 有序素数 ID、**物理存储格式 `residue_format`（与全部 Kernel 的 `binding_format` 严格一致，严禁 `u64/u32` 混载）**、level、**比特级精确 `scale_bits`（Runtime 绝不做模糊 Scale 匹配）**、slot 顺序、digit/gadget、EVK 方向、文件存在性、总字节长度及每条 Span 越界——**校验阶段读取大参数 payload 为 0 字节**，不设启动期全盘哈希模式；链接全部 `vm.import` 符号并核对 `HefraHostFnSignature`（缺失外部函数直接链接失败）。
4. **真机资源预留与初始化表派生**：按候选 Plan 顺序试建 `HefraChannel`、加载 `HefraExecutable`、校验函数属性，**真实分配并预留**每卡 Arena（含在线编码 workspace 与 PT 输出缓冲）、预取槽、库 workspace 和主机 pinned staging 池（不靠 `totalGlobalMem` 估猜）；随后运行 `vm.initializer` 由固定种子/原根派生并校验 FFT/NTT/BaseConv 常驻表。若任一步失败，完整释放该候选 Plan 已占资源，再试下一个离线 Plan（强制指定 `--plan` 时不回退）。

### 1.3 Session 调用并发、输出所有权与正常关闭生命周期

**CUDA Graph（实验性）**：每次调用采样 `HEFRA_CUDA_GRAPH`，未设置、`off` 或 `0` 时关闭；显式 `auto`、`on` 或 `1` 才尝试捕获，`HEFRA_TRACE_GPU=1` 优先禁用。仍要求单 rank、参数常驻、已完成预热，且至少两个静态可捕获站点位于同一队列。A800 / V100 上曾在预热后的捕获中由 `cuStreamGetCtx` 报 `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED (900)`，可能导致调用失败；`auto` 不保证出错后回退。此处只变更默认策略，未修复捕获兼容性。

**S3a 显式依赖**：以下 builtin 均须按名授权。每个 Session 的所有 rank 和队列共享 `State::fences[512]`（`HEFRA_SESSION_FENCE_SLOTS`），以 i64 下标寻址。0 始终为空（写 0 即丢弃信号），1..511 可复用，`wait_f == sig_f` 时先读取旧值。等待或信号下标越界时在提交前拒绝。槽数独立于 HAL 事件池容量和 VM 寄存器数；使用 64..511 号槽的包需部署支持相应下标的 Runtime。`hal.fence_join(dst_f,a_f,b_f)` 合并向量时钟，`hal.fence_await(f)` 只等该槽。与旧 builtin 的隐式 `last` 链相互独立；编译器必须显式表达跨队列数据依赖。初始化与每次调用结束均 drain 全部队列后清空两套状态。

| builtin（`r` 为 rank 下标；`w/s` 为等待/信号槽） | 队列与完成语义 |
|---|---|
| `hal.dispatch_async(site,w,s)` / `hal.dispatch_async_c1..c4(site,常量...,w,s)` | 按站点队列提交；前者使用内嵌常量或无常量，后者不得覆盖内嵌值。 |
| `hal.dispatch_range_async(start,count,w,s)` | 先检查整个区间（1..262144 个点，阶段正确，无需动态常量），按 `(rank,queue)` 各录制一个命令缓冲区，组内保留站点顺序。各组仅依赖 `w`，中途不 await，合并各组完成信号到 `s`。需要跨组顺序时必须拆分区间。 |
| `param.load_slot_async(r,ordinal,slot,w,s)` / `hal.copy_rank(r,src,src_off,dst,dst_off,bytes,w,s)` | 在 Queue 1 预取/复制（仅有一条队列时用 0），可与 Queue 0 计算重叠。`hal.fill_rank(r,res,off,bytes,pattern,w,s)` 在 Queue 0。 |
| `param.load_slot_async_on(r,ordinal,slot,queue,w,s)` | 单次装载使用指定逻辑队列；`queue` 必须在该 Plan 的 `queue_count` 内，否则拒绝，不回退到 Queue 0/1。与五参版本是不同的授权名；HIM1 签名增加，不改变 HVM1 的 `CALL_IMPORT` 或 C host-call ABI。 |
| `hal.upload_rank(r,res,off,w,s; host_view)` / `hal.download_like_rank(r,res,off,w; template_view) -> host_view` | CUDA 走 copy 队列，上传保活输入直到 DMA 完成；下载仅等指定依赖与本次 D2H，返回同形同类型的新视图。CPU 在指定依赖完成后 memcpy。 |
| `hal.download_results(w) -> host_view...` | 一个 i64 入参，无模板或其他引用输入，按 `output_spans` 返回多个独立 HOST_VIEW。`w=0` 用同步隐式链，异步取最终 Fence 槽；等待计算与归集完成后才开始最终下载。 |
| `hal.transfer_async(id,w,s)` | 独立授权的 HCG1 v2 跨卡拷贝。仅目标设备的私有通信流提交，`s` 同时保护源和目的；不读取、更新域 tail 或递增集合序号。CPU 模拟、显式 `host_staged` 同步等 `w`，完成后发布空信号。 |
| `hal.collective_async(group,w,s)` | Session P2P 把 `w` 与域上一组完成点合并，交给独立通信线程在各卡私有通信流成组提交；返回时 `s` 覆盖所有 rank 的逻辑完成点，不表示已入流或 GPU 已完成。CPU 和 `host_staged` 仍等 `w`，同步完成后发布空信号。均不 drain 无关预取。旧 sidecar 的 `hal.collective.<i>` 仍是全局屏障。 |

**同步交付与计时**：`hefra_session_invoke` 在所有下载完成、输出引用与声明顺序一致、最终 drain 成功后一次性交付。每项是独立宿主缓冲，重复密文也各持一份引用；可选宿主扩展结果在最后。任一项失败都不发布部分结果。`hefra_session_inspect_timing(session, &execution_ns, &end_to_end_ns)` 返回累计纳秒，关闭后仍可查。`end_to_end_ns` 等于原 `invocation_wall_ns`，含 VM、输入上传、计算、归集和最终下载，不含 Session 创建、加解密或 Python 转换；`execution_ns` 仅扣除计算就绪后的终端下载阶段。稳态用预热后相邻快照的差，不能把整条 D2H 链路（包括中转和等生产者）从执行时间扣除。

1. **单 Session 严格单在途调用（Single In-Flight Invocation）**：
   - 每个 `Session` 独占一套可写根 Arena、预取槽、库 workspace 与 pinned staging 池；v0 规定同 `Session` 同一时刻**只允许 1 个在途调用**（由内部互斥门闩强制串行化，不采用“仅串接 `end_fence` 允许宿主提前提交下次调用”的松弛做法，防止提前覆写 staging）；
   - 前一次调用覆盖**全部设备、全部队列**的 `end_fence` 硬件成功后，才放行下一次调用；若前次调用失败，直接转入 drain/quarantine，绝不复用该次状态；
   - 需要多路并发请求时，请合并进 **Batch** 或创建**多个独立 `Session`**（各自预留独立 Arena 与预取槽）。
2. **外部输出缓冲跨调用/跨关闭保活**：
   - 返回给调用方的输出缓冲为独立分配（绝不别名根 Arena 或预取槽），VM 退栈前向调用方移交 1 份强引用；调用方可随时提前 `release`，读取须先等对应 Fence 成功；仅当调用方与全部在途 `EventRecord::retained` 均释放后才物理 deallocate；若输出生命周期跨过 `Session::close`，该缓冲同时保活其所属 allocator / `HefraDevice`。
3. **正常关闭 `Session::close / destroy` 顺序（等硬件工作，不等调用方归还逻辑 Fence）**：
   1. 原子拒绝新调用，等待已获准的提交线程退出；
   2. 对本 Session 关联的全部在途提交执行 `drain`（涵盖已将 Fence 返回给调用方的工作），且**必须等待锁外 `retained` 与上游 `hw_waiter_pins` 回收彻底完成**（不能只看 pending map 为空！）；
   3. 按序释放 `vm.global.ref` 持有的根 Arena、预取槽、常驻 FFT/NTT/BaseConv 表、启动预留的**库 workspace**、主机 pinned staging 池、`HefraExecutable` 与 `ParamStore` 只读挂载句柄；
   4. 对共享的 `HefraChannel` / CUDA context 只释放本 Session 的引用：仅在所有相关 rank 在途工作结束且最后一个所有者退出后，先销毁 NCCL communicator，最后再释放其依赖的 CUDA context。

---

## 二、HAL 6 对象与无回绕独占事件池 `HefraFence`

### 2.1 `HefraBuffer`（带根分配身份与绝对偏移）

```cpp
enum HefraBufferUsage : uint32_t {
  HEFRA_BUFFER_USAGE_TRANSFER    = 1u << 0,
  HEFRA_BUFFER_USAGE_DISPATCH_RO = 1u << 1,
  HEFRA_BUFFER_USAGE_DISPATCH_RW = 1u << 2,
  HEFRA_BUFFER_USAGE_HOST_MAP    = 1u << 3,
  HEFRA_BUFFER_USAGE_COLLECTIVE  = 1u << 4, // 预留 NCCL / RDMA 内存注册
};

struct HefraBuffer {
  HefraVmRefBase ref_hdr;       // 真正的 std::atomic<int32_t> 引用计数头
  uint64_t root_alloc_id;       // 底层真实分配唯一 ID（用于别名与重叠检查）
  uint64_t checked_abs_offset;  // 相对根分配的唯一累加偏移（防嵌套 subspan 越界）
  uint64_t byte_length;
  uint32_t usage_flags;
  HefraDevice* owner_device;
  void* device_ptr;             // 已加 checked_abs_offset
  HefraBuffer* root_owner;      // subspan 保活根对象，析构时 release
};
```

### 2.2 独占事件池与解耦后的本地向量时钟 `HefraFence`（防回绕、防 ABBA、防池满空转死锁）

**核心解耦原则**：彻底拆开 **“调用方持有的逻辑 `HefraFence`”** 与 **“硬件在途 `HefraEventRecord` / `retained` 资源”** 两条生命周期——调用方长期握着一个已完成任务的 `Fence`，**绝不允许钉住硬件事件池或阻塞释放上游资源**！

1. **不可变稀疏向量时钟 `HefraFence`（纯值对象，不持事件指针）**：
   - 结构：`(runtime_instance_id, small_vector<(queue_id, epoch)>)`（按 `queue_id` 严格升序；禁止跨不同 Runtime 实例合并；**绝不持有 `HefraEventRecord*` 强租约**）；
   - **`fence_join(A, B)`**：同一 `queue_id` 取 `max(epoch)`，不同 `queue_id` 各自保留。
2. **动态队列编号与 `HefraEventRecord`**：
   - 每个物理队列从本机 Runtime 动态队列表分配唯一 `queue_id`（不硬编码 `device * 4`，不设 32 项截断），并拥有唯一一把队列提交锁与单调 64 位 `epoch`（溢出前停收并 drain，永不回绕）；
   ```cpp
   enum class EventState : uint8_t { Pending, Completed, Failed };

   struct HefraEventRecord {
     uint32_t queue_id;
     uint64_t epoch;
     uint64_t generation;                // 调试断言用，不能替代 hw_waiter_pins
     CUevent  cuda_event;                // CPU 队列则对应完成条件变量/future
     std::atomic<EventState> state;
     std::atomic<uint32_t> hw_waiter_pins; // 仅计在途下游硬件等待者（不含逻辑 Fence！）
     CompletionRetainList retained;      // 挂接 CommandBuffer/Buffer/Exe/Source 及上游 hw_waiter_pins
   };
   ```
3. **4 步防死锁提交与两步回收协议**：以下针对物理入流。§2.4 的多线程路径在这四步之前已分配逻辑 Fence，且仅当全部依赖已发布时才进入 Step 1。
   - **Step 1（先预留本次 signal 事件，再 pin 上游）**：先从事件池为本次提交预留 signal `EventRecord`（`collective_group` 一次性预留全组所需事件，池容量根本不足直接拒绝该 Plan，绝不拿半组等半组）；若池满，在**不持任何队列锁且不持任何上游临时 pin** 的状态下主动推进回收或等待回收者（确保有人做 `cuEventQuery`）。
   - **Step 2（源锁内原子决定，随后立刻解源锁）**：遍历 `wait_fence` 中的每条已发布依赖 `(src_q, epoch)`：
     1. 若 `src_q == dst_q` 且该 `epoch` 已发布提交：走同流 FIFO 快路跳过；
     2. 短暂获取 `src_q` 队列元数据锁：若队列已 `Failed` 立即向上传播失败；若 `epoch <= completed_epoch[src_q]`（落入连续成功前缀）直接跳过；否则在 pending map 中查到对应记录并**在同一把源锁内递增 `hw_waiter_pins`**（未知或未发布 epoch 视为错误，绝不当作已完成），然后**立刻释放源锁**！
   - **Step 3（仅持目标提交锁入流与发布）**：此时所有源锁均已释放（彻底消除跨队列 ABBA 互锁），且上游记录已由 `hw_waiter_pins > 0` 保护绝不会被重录。单独持有 `dst_q` 提交锁：依次 `cuStreamWaitEvent` → 排入命令 → `cuEventRecord(signal)` → 登记到 `dst_q` pending map 并推进 `published`（直接提交路径此时才返回 Fence）；若已有命令可能入流而后续步骤失败，ticket 转入 drain/quarantine，不走普通回滚。
   - **Step 4（硬件确认完成时的两步回收）**：对每队列 FIFO 队头执行 `cuEventQuery` 成功后：
     1. **锁内**：单调推进 `completed_epoch[q]`、从 pending map 摘除该项、**立即把 `retained` 移出**（**即使本事件此刻仍有 `hw_waiter_pins > 0`，也立刻继续推进后续已完成队头！**）；失败记录不推进成功前缀；
     2. **锁外**：释放移出的 `retained`（释放 `CommandBuffer / Buffer / Exe / ParamStore` 句柄，并递减所有上游 `EventRecord` 的 `hw_waiter_pins`）。
     - `HefraEventRecord` 本体（及其 `CUevent`）只要满足 **`state == Completed && hw_waiter_pins == 0`**，由最后一个归还者唯一归还事件池——即便调用方永远握着旧逻辑 `HefraFence`，GPU 空闲后池中所有事件仍会 100% 立刻回收！

### 2.3 One-shot `HefraCommandBuffer` 与 `HefraDevice`

```cpp
struct HefraBindingSpan {
  HefraBuffer* buffer;
  uint64_t offset;       // 相对 buffer 的子偏移（累加并校验不越界）
  uint64_t length;
};

class HefraCommandBuffer {
public:
  // v0 明确为 one-shot 状态机：Init -> Recording -> Finalized -> Submitted(已移交 ticket)
  HefraStatus begin();
  HefraStatus dispatch(HefraExecutable* exe, uint32_t entry_ordinal,
                       const uint32_t grid[3], const uint32_t block[3],
                       uint32_t dynamic_shared_bytes,
                       const HefraBindingSpan* bindings, uint32_t num_bindings,
                       const uint64_t* constants, uint32_t num_constants);
  HefraStatus copy_buffer(HefraBuffer* src, uint64_t src_off,
                          HefraBuffer* dst, uint64_t dst_off, uint64_t length);
  HefraStatus fill_buffer(HefraBuffer* dst, uint64_t dst_off,
                          uint64_t length, uint64_t pattern);
  HefraStatus finalize();
  // 录制时深拷贝 constants 与 binding 列表并 retain 全部 buffer/exe；重复 submit 直接报错
};
```
- `HefraDevice::queue_execute(queue_idx, wait_fence, cb, out_signal_fence)` 消耗一次性 `cb`，其命令及引用由待提交任务保活，物理提交时移交给 `HefraEventRecord::retained`，并在出错时停止新提交、转入受控 drain/quarantine（硬件未确认停止前绝不复用显存或 unpin 主机内存）。

### 2.4 CUDA 多线程提交与独立通信线程

**启用范围**：多卡 CUDA Session（有 HDS 调度或异步 P2P）在初始化 drain 之后启动常驻线程。VM 仍按编译期静态顺序录制和分发，Runtime 不重建 DAG 或维护通用 Ready Queue。单卡、初始化和未启用 Worker 的 HAL 仍直接提交；CPU 线程池不变。`host_staged` 仍在 VM 同步执行通信，只有异步 P2P 创建独立通信线程。

```text
每个 Session：VM（控制流、Fence 槽、任务分发）
  ├─ 每个本地 GPU 一个 Submit Worker → 本卡各公开队列的 FIFO → 对应 CUDA 流
  └─ 一个独立 Comm Worker（P2P）   → 整组通信 FIFO         → 各卡私有通信流
共享 Progress 线程：查询所有流的队头事件，推进完成进度并回收资源
```

- **队列归属**：Submit Worker 公平轮询本卡各 FIFO 的队首，不越过同队列前项；某个队首缺依赖时仍可推进其他队列。FIFO 数按 Plan 的 `queue_count` 创建，不固定为三个。典型配置为每卡计算、复制两个公开 FIFO，另有一条由 Comm Worker 独占提交的私有通信流，**不是**每卡再排一份通信任务。CPU 仍使用自身的队列和计算线程池。
- **通信顺序**：启用异步 P2P 时，每个 Session 只设一个 Comm Worker，不由 VM 兼任，也不为每个 rank 启线程。VM 按域内计划顺序把整组描述符、输入依赖和上一组逻辑尾点的快照放入该域 FIFO，同时保留本组逻辑尾点（即使 `s=0`）。Comm Worker 只取域队首，沿用 §三的 `queue_execute_group`：所有本地目标流都等全域生产者及上组读者，整组预留、入流，**全部** Event Record 成功后才统一发布各卡信号。不等 GPU 完成再发下一组；独立计算也不必等通信发布。未来 NCCL 的一次 `GroupStart/End` 必须在该线程内配对，不能跨线程拆组。

**逻辑依赖与硬件进度**：`!stream.timepoint → !hal.fence → HVM1 Fence 槽` 仍只表达完成条件。VM 分发时按值复制依赖，不让 Worker 回读可复用的槽。每条提交队列维护三个单调、无回绕的连续前缀 `completed ≤ published ≤ issued`，不是三个 IR 值，也不是通信 `seq_id`。

| 进度 | 唯一推进者 | 推进条件 |
|---|---|---|
| `issued` | VM | 任务成功入 FIFO，分配逻辑 `(queue_id, epoch)`；不提前占用 Event。 |
| `published` | 该流的 Submit Worker 或 Comm Worker | 命令及对应 Event 已成功入流，物理 Fence 可供下游安全获取。 |
| `completed` | Progress 线程 | 确认该队列的连续前缀已执行成功；资源回收仍遵守 §2.2 的 pin 规则。 |

- 逻辑票据按队列批次分配，不能直接用指令序号：跨卡 `dispatch_range_async` 合并各批票据，`fence_join` 不分配新票据。参数装载每个分块各分配一个点，返回最后一个分块的 Fence。每条队列严格 FIFO，因此物理提交可按 `published + 1` 兑现同一编号。只接受本 Runtime 已分发的前驱；数据边、队列边及通信域顺序均遵循分发顺序，不能构造等待未来 VM 指令的环。
- 每个依赖点只需 O(1) 比较进度；这不包括查找和 pin 具体事件。已完成可跳过；已发布的 GPU 依赖按 §2.2 建立流等待；已分发但未发布则暂缓该队首，不把未来票据传给现有 `pin()`。宿主读取、覆写 staging 和显式 `await` 必须等完成。依赖不足或池满时不持有半组资源、上游 pin 或提交锁等待。

**唤醒、背压与关闭**：

1. 每个 Worker 有独立条件变量。某 FIFO 从空变为非空时通知所有者；队首尚缺依赖时，向第一条未发布的源队列登记本地 Worker。每条源队列用去重列表，按本地线程数（含 Comm Worker）预留空间，不用固定宽度位图。检查、登记、条件等待和发布在同一元数据锁下协调，发布后只唤醒登记者；醒来重检。该机制与 Session 的 512 个 Fence 槽、HVM1 每类 64 个寄存器及 Plan 的 rank 限制无关。未来多机 SPMD 的跨进程同步仍走 Channel。
2. 每条 FIFO 最多缓存 `event_capacity` 个未取出的任务。已具备提交条件的通信组等待共享池时，暂停向普通提交分配空闲事件，直到整组可一次取得。只从空闲槽中优先选择同设备 Event。Progress 没有进展但仍有在途 GPU 工作时，多线程路径最多等待 50 µs 再轮询，直接路径仍为 1 ms。
3. 单 Session 单在途。drain 覆盖 FIFO、已取出未发布、已入流及锁外回收。提交失败唤醒所有 Worker、丢弃未提交命令并排空或隔离已入流工作，不把失败点视作成功。关闭先停收、drain 并 join 线程，再释放通道与设备资源。

**检查与统计**：`dispatch_submissions` 按 HAL 接受的批次累计其中的站点数，后续批次失败不抹去已接受的前缀。宿主 I/O 只统计已成功交给 CUDA 的拷贝，不计尚在 FIFO 中被取消的请求。异步 P2P 仅在全组事件都记录成功后累计字节；这些计数不是设备完成证明。Session 门锁与 drain 保证读取时提交线程不再写入。

`test_fence_pool` 用模拟设备覆盖 63/64/65 个本地提交线程、延迟发布、跨队列推进、整组入流或记录失败、小事件池和关闭。`test_session_multi_gpu` 用真卡反向门闩检查远端读者与整组完成；更多数据见 [CUDA 复测](../../handoffs/cuda-async-scheduling.md)。

---

### 2.5 可选 Runtime Profiler（实验）

`HEFRA_ENABLE_PROFILER` 与 `HEFRA_ENABLE_CUPTI` 默认均关闭。开启采集不改变部署 ABI、Bundle、Fence 语义或提交顺序约束，不为计时额外插入设备同步。默认每个进程只选一次已准入的调用。显式 `HEFRA_TRACE_SERIES=1` 允许串行驱动逐次提供新的输出路径；只在设置路径时采集，每次独立分配、关联并导出。拒绝同时采集和复用路径，不承诺并发 Session 的 CUPTI 隔离。记录 VM import、任务、物理票据、等待和传输，通过已有 drain 确认记录者退出，再关联并导出 Perfetto。硬件活动只在显式请求时通过 CUPTI 获取。记录丢失和导出失败属于诊断错误，不作为计算失败或成功的证据。当前原型同步导出，导出在 `invocation_wall_ns` 计时之外、C API 返回之前。字段、限制和复现命令见 [Runtime Profiler](../../runtime-profiler.md)。

---

## 三、单进程多卡 `HefraChannel` 与成组提交协议

**当前实现：Session P2P**。P2P Plan 只要链接了 `hal.collective_async` 或 `hal.transfer_async`，即使没有 HDS1，也在每个 rank 的公开 `queue_count` 之后增加一条 HAL 内部队列，不能通过 HDS 或 `param.load_slot_async_on` 选择。打开时按最大成组提交宽度检查事件池：完整组为域大小，纯 Transfer 为 1。Session 按内嵌表非空收发范围并集探测并租用 `dst → src` peer 权限；旧 sidecar 及公开通道仍使用全连接契约。公开 C API `hefra_channel_collective` 仍是同步接口。

1. **先等生产者，再发整组**：`queue_execute_group` 在每条目标流插入全域依赖。远端读取由目标卡发起，不能只等本卡生产者。广播、拼接与精确模加复用已有 P2P 拷贝和模加核；归约的暂存分块与后继模加在同一目标流内 FIFO。
2. **完成点覆盖远端读者**：VM 可先持有所有 rank 的逻辑完成点的 join；所有操作入流且各卡事件都 record 后，才能在同一临界区把这些点全部标为 `published`。即使 `s=0`，域也保存该 join 供下组使用。提交不要求等待 GPU 完成，但事件池背压、宿主中转和调用末尾 drain 仍可能阻塞。
3. **保活及故障**：在途组共同持有域、通道、描述符和收发缓冲。部分提交失败不发布完成点；通道标记失败，HAL 排空或隔离未确认停止的工作，不复用可能仍被 DMA 读取的存储。调用结束 drain 后重置 Fence 槽和域尾，序号仍按通道递增。

4. **点对点例外**：Transfer 复用同一个通信 Worker，但 `queue_execute_group` 只有一个目标，`cudaMemcpyPeerAsync` 在该流上执行，成功记录事件后才计字节；上面整组 tail 和序号规则不适用于它。目标流的事件覆盖源远端读取，故不能以源设备本地计算完成为由提前覆写。`host_staged` 以最多 256 KiB 的 pinned 块同步中转，失败时也先排空或隔离。

下面的 NCCL / SPMD 接口是规划，不是当前可选 transport。

### 3.1 内部通道接口（同时适配单进程多卡与未来多机 SPMD）

```cpp
struct HefraDomainMapping {
  uint32_t global_rank_count;
  std::vector<int32_t> local_ranks;            // 本进程负责的全部有序 rank（单机多卡即 [0..G-1]）
  std::vector<HefraDevice*> rank_to_device;    // 每个 local_rank 对应的逻辑 GPU
};

class HefraChannelProvider {
public:
  virtual ~HefraChannelProvider() = default;
  virtual HefraStatus query_domain_mapping(const char* domain_name,
                                           HefraDomainMapping* out_map) = 0;
  // 按 (domain_name, generation) 交换 bootstrap ID；v0 遇到远端 rank 直接返回 UNSUPPORTED
  virtual HefraStatus exchange_bootstrap_id(const char* domain_name,
                                            uint64_t generation,
                                            uint8_t out_id[128], uint32_t* out_size) = 0;
};
```

### 3.2 单进程多卡成组提交硬顺序（杜绝死锁与早发 Fence！）

对于 `hal.channel.collective_group`（集中调度器持有该域全部本地 rank）：
1. **统一前置等待**：按一致 Plan `seq_id` 顺序，在每个本地 rank 的 comm stream 上先对其输入 `wait_fence[r]` 插好跨流/跨卡依赖（禁止在同一线程内先阻塞等 rank 1 完成再提交 rank 1！）；
2. **成组发射**：调用 `ncclGroupStart()` → 遍历每个本地 rank 切换对应 CUDA 上下文并按严格对齐的逻辑坐标提交对应 NCCL 调用（按 Plan 校验位宽走 `ncclAllReduce(ncclUint32/ncclUint64, ncclSum)` / `ncclAllGather` / `ncclBroadcast` / `ncclSend+Recv`）→ 调用 `ncclGroupEnd()`；
3. **先确认入流、再 Record、最后发 Fence**：
   - 仅当 `ncclGroupEnd()` 返回成功、确认所有 rank 的操作均已入流后，才依次在每个 rank 的 comm stream 上 `cuEventRecord`；
   - 全部 record 完成后，最后统一发布各 rank 的 `out_signal_fences[r]` 并挂载在途保活（包含 `channel` 与全部 `send/recv` buffer）；
4. **故障隔离**：任一 rank 入流失败或异步超时，立即对受影响 communicator 调用 `ncclCommAbort`，将全部成员 rank 标记失败并唤醒所有等待者，绝不在半套 collective 上重试。
5. **无 NCCL / 禁 Peer 场景**：由离线编译生成的显式 `host_staged` Plan 执行（`src ready → D2H → pinned_chunk ready → H2D → dst ready`，chunk 必须等最后一条 H2D 完成后才允许覆写）。

---

## 四、外部参数仓 `HefraParamStore`（多 Scope + 多 Span + 单一所有权预取）

**CUDA 参数常驻。** 专用槽与普通槽使用相同的挂载和分配 ABI。编译器把常驻参数的加载写入 `vm.initializer`，异步模式复用初始化私有 Fence 1 串接加载并在返回前等待。Session 在初始化后 drain、重置 Fence，推理只读这些槽，不引用初始化 Fence。每次新开 Session 都会重新加载；挂载、加载、初次调用和重复调用须分开计量。`file_bytes_read`、`parameter_loads`、`h2d_bytes` 是累计值，计算每次推理的流量须取相邻快照之差，参数常驻不消除输入密文上传或通信。

**可选锁页参数挂载（ABI v1 扩展）。** 默认 `hefra_session_open` 仍只接受文件。部署端也可以调用 `hefra_session_open_with_pinned(bytes, size, options, pinned, count, out)`，附加 `HefraPinnedMount[]`（见 `runtime/include/hefra_rt/runtime.h`），同一 Bundle、同一调度可同时使用文件和锁页源。未改变 `HefraSessionMount`、`HefraSessionOptions` 等旧结构的长度、对齐或版本；使用新入口前须部署提供该符号的 Runtime。

- `(plan_id, mount_index)` 唯一标识计划内 `PARAM_INDEX` 条目，**不是**可信 `manifest_entry`、物理槽或 rank。保留原 `mount_count`、`manifest_entry`、`binding_format` 和可信目录；仅将对应的 `immutable_path` 置空。重复、缺失、冲突或描述符不匹配的挂载均拒绝。路径和指针均由受信部署端提供，不能来自 Bundle。
- `data` 和 `byte_length` 必须覆盖原始不可变内容的完整字节范围，包括未传输的 EVK 部分。CUDA 部署端用 `cuMemHostAlloc(..., CU_MEMHOSTALLOC_PORTABLE)` 提前置备，可用同一大块内存的多个子区间；Runtime 在目标上下文检查起始地址的 portable 标记，完整范围、内容和分配上下文的存活由调用方保证。CPU 模拟直接复制宿主字节，不要求 CUDA。启动校验不遍历或重哈希 payload。
- 调用方在整个 open 期间保留独立引用。每个被采用的逻辑条目执行一次 `retain(owner)`，对应一次 `release(owner)`；候选失败也释放已取得的租约。最后一次使用包括在途 DMA；硬件状态不确定时租约可能无限期隔离，不能按函数返回推断可释放。两个回调都必须线程安全、非阻塞、不抛异常、不能重入 Hefra；建议回调仅更新引用计数，由拥有者在安全时机回收锁页分配。
- 锁页源按 `spans` / `rank_spans` 从源地址直接异步上传，不经过 staging。仅当仍有文件源时才需要参数 staging 环；全部使用锁页源时 `staging_bytes=0`，调用方持有的锁页内存不计入该字段。`file_bytes_read` 只计 Runtime 的实际 `pread`，**不等于**参数 H2D；直传仍计入 `h2d_bytes` 和 `parameter_loads`。部署端的分配、填充、释放时间与 Session 初始化、首次和稳态推理分别计量。常驻模式稳态不再加载参数，锁页直传主要影响其初始化。

例如，只将第 `i` 项改为锁页源（`mounts` 是 `deployment.mounts` 所指的可写部署记录数组，`lease` 由部署端持有）：

```cpp
mounts[i].immutable_path = nullptr;  // 其他字段及其他挂载保持不变
HefraPinnedMount pin{deployment.plan_id, i, data, full_bytes, lease, retain, release};
HefraSession *session = nullptr;
HefraStatus status = hefra_session_open_with_pinned(bundle, size, &options, &pin, 1, &session);
// 打开成功后仍使用原有 invoke / close / destroy。不要在 release 回调中直接执行 CUDA 清理。
```

可运行示例见 `runtime/tests/test_session_cuda.cpp`，包括从同一锁页分配挂载两个区间、混合挂载与流量核对。

### 参数文件的自适应 staging

`hefra_session_open`、`hefra_session_open_with_pinned` 和 `hefra_session_open_with_staging(..., staging=nullptr, ...)` 均在打开每个候选 Plan 时自动选择**主机**参数池。无需重新编译，也不更改参数投影、设备槽、队列、通信或编译期的 `parameter_residency`。这不是运行期缓存或淘汰策略；选定的布局在推理期间不变。

- 只对有 CUDA 多卡提交 Worker 的候选尝试并行读取。CPU、单卡、仅初始化加载、流量太小或估算不可靠时沿用原 Plan 的共享环，VM 同步填充。全锁页时不分配环、不建读取线程；混合挂载仅统计仍从文件加载的部分。
- 只分析已验证、已链接的唯一推理导出，不执行 VM、不读参数内容。按每次实际 `param.load*` 的 rank、参数序号及 `spans` / `rank_spans` 累加单次推理文件字节数，重复加载重复计，不含 `vm.initializer`。多导出、分支、循环、内部函数调用、无法确定的内建调用整数操作数或计数溢出均放弃估算。该分析不替代调用时的校验。
- 当前启发式按下表从大到小尝试。两档均要求文件读量至少为候选池总量的 4 倍，且候选池不小于原共享环、每 Session 不超过 512 MiB。池总量按全部 rank 计算，即使某些 rank 不读文件。各 Session 独立分配，**不是**进程级资源上限；并发部署应合计锁页和线程开销。

| 单次推理文件读量（所有 rank 合计） | 每 rank 环 | 每 Session 共享读取线程 |
|---|---|---|
| ≥ 2 GiB | 2 MiB × 32 块 | 4 |
| ≥ 128 MiB | 2 MiB × 4 块 | 4 |

自动模式下，分配候选池遇到内存不足时尝试符合条件的更小池，最后退回原 Plan；原 Plan 也无法分配则该候选失败。其他设备错误直接传播。初始化仍使用原共享分块，借用同一块锁页内存的前缀；初始化 drain 后先启动必需的提交 Worker，再启动读取线程并切换环布局。读取线程资源不足时收回已启动的读取线程，继续用共享前缀，不重跑初始化，也不释放已预留的整块内存。推理期间的 I/O 或 DMA 错误不触发回退。

**显式覆盖与查询。** `HefraStagingOptions{}`（全零、传非空指针）强制原 Plan 的共享环。非零配置严格执行，下例为每个 rank 预留 64 MiB，整个 Session 共享 4 个读取线程：

```cpp
HefraStagingOptions staging{2ull << 20, 32, 4};  // 块字节数、每卡块数、读取线程总数
HefraSession *session = nullptr;
HefraStatus status = hefra_session_open_with_staging(
    bundle, size, &options, nullptr, 0, &staging, &session);
if (!status.code) {
    HefraStagingOptions effective{};
    status = hefra_session_inspect_staging(session, &effective);
    // 使用完 Session 后仍按原约定 close / destroy。
}
```

- 任一入口打开后，`hefra_session_inspect_staging` 返回实际推理配置（关闭后、销毁前仍可查）。全零表示共享环或无环；用 `hefra_session_inspect` 的 `staging_bytes` 区分。该字段保留实际预留的主机参数池总量，不是每卡显存、累计传输量或通信中转池。按 rank 分环时总量是 `rank_count × chunks_per_rank × chunk_bytes`。
- 显式配置也支持用 `pinned, count` 替换 `nullptr, 0`。有文件 staging 时，非零配置从初始化起便按 domain ordinal 将一块 portable 锁页内存分成互不借用的环。`chunk_bytes > 0`、每卡块数 1–65536，总长度不能超过 `PTRDIFF_MAX`。`read_threads` 为 0–64 且不超过总块数；0 仅改变分块与环布局，不是强制原共享环。非零线程数要求多卡 CUDA 提交 Worker；CPU 不支持分环覆盖。未满足条件或资源不足时拒绝该候选，不静默降级。
- 初始化仍由 VM 填充。初始化 drain 后启动读取线程；推理时 VM 等待**本块**上一笔 DMA 的完成点，再把该块交给后台线程用 `pread` 填充。提交 Worker 在发出对应 H2D 前检查读取结果，读取线程从不等待 HAL。数据可乱序读完，但实际 DMA 沿用原 queue/Fence 顺序与每次加载的最终完成点。不沿 VM 控制流猜测未来读取，也不缓存已用参数。
- 任务和 DMA 各自保活源与锁页分配；短读等错误经 HAL 传播，失败的调用不交付结果。取消提交不等于读取已结束：失败 drain 后在关闭 Profiler 采集前收回读取线程。见 `runtime/tests/test_session_multi_gpu.cpp` 和 `runtime/tests/test_runtime_cpu.cpp`。

### 参数投影与身份

**CUDA EVK 投影。** `PARAM_INDEX` 的 `byte_length`、摘要和有序坐标始终描述完整挂载文件。单卡使用 `spans`；多卡按需以 `rank_spans` 替代它，按 domain 序号（非设备 UUID 或物理编号）给出每卡的 span 数组。二者互斥，均不参与逻辑身份。`rank_spans` 仅适用于带物理槽的多卡 CUDA EVK；每卡目标必须从 0 连续写入，空数组禁止该卡加载，`slot_bytes` 等于最大目标前缀。旧 `spans` 包仍按原规则加载，新字段需要支持它的 Runtime；不认识该字段的旧 Runtime 拒载。

**内容与参数身份分离。** `content_id = SHA256(payload)` 只寻址物理内容，仍按 `<scope>/<content_id>.bin` 发布。逻辑身份是完整 `HefraParamDescriptor`（含 scope、content_id、字节长度和该表示的全部类型字段），不含 `slot_bytes`、`spans`、路径或槽号。相同文件可供多个精确 `scale_bits` 不同的参数使用；重复的完整逻辑身份拒绝。计划与受信挂载目录按完整描述符匹配，不要求顺序相同。Stream、HAL 和 VM 引用所选表的序号，不从内容摘要反查唯一参数。CUDA 打包仅在物理布局一致时复用只读切片。无需第二个持久化摘要；旧包兼容，新包若有同内容多描述符，旧 Runtime 会拒绝。

支持 `scope ∈ {"raw", "coeff", "pt", "evk"}`，**严格只负责异步搬运字节，绝不在 `ParamStore` 内部调用编码器**（所有 `coeff_gpu` / `online_gpu` 编码均作为常规 `HefraExecutable` Dispatch 经现有 `CommandBuffer` 与 `Fence` 执行，零新增 HAL 对象或 VM opcode）：

```cpp
struct HefraParamSpan {
  uint64_t src_byte_offset;
  uint64_t dst_byte_offset; // 写入目标显存槽的偏移（按活动坐标合并后的 EVK 多 Span，或单个 raw/coeff/pt 块）
  uint64_t byte_length;
};

class HefraParamStore {
public:
  HefraStatus mount_file(const char* scope, const char* file_path);
  // 挂载租户内存时必须同时提供析构保活回调（或在 session drain 前不可释放）
  HefraStatus mount_memory_entry(const char* scope, const char* key,
                                 const void* host_ptr, uint64_t bytes,
                                 bool is_pinned, void (*release_cb)(void*), void* owner);

  // 向编译器显式分配的 dst_slot 异步搬运多个 Span（无 Runtime 动态 LRU 驱逐！）
  HefraStatus async_load_spans(HefraDevice* device, uint8_t copy_queue_idx,
                               const char* scope, const char* key,
                               const HefraParamSpan* spans, uint32_t num_spans,
                               const HefraFence* wait_fence,
                               HefraBuffer* dst_slot,
                               HefraFence* out_signal_fence);
};
```
- **不可变挂载与只读期限**：`@raw / @coeff / @pt / @evk` 文件以不可变版本方式挂载，Session 及在途 DMA 保活同一只读 `fd`（轮换密钥时发布新版本而非原地覆写旧文件）；`mount_memory_entry` 除保活回调外，要求调用方保证至硬件 drain 结束前内存字节不被改写（无法保证只读时须由调用方或加载入口做快照）。
- **Pinned Staging Ring Buffer**：文件源通过 `pread`、普通内存源通过 `memcpy` 填充固定容量的 pinned staging，分块流水线搬运；**每块 staging chunk 绑定其读取者 H2D 的 `HefraEventRecord`**，仅在该事件完成后才允许写入下一块文件数据；
- **源句柄保活**：每次 `async_load_spans` 自动 retain `ParamStore` 源句柄至 `out_signal_fence` 完成，杜绝 DMA 进行中被上层卸载。

---

## 五、极简 2 槽 VM 解释器

- **帧结构**：定长 `int64_t i64_regs[N_i64]` + `HefraVmRef* ref_regs[N_ref]`；
- **HVM1 资源上限**：每个模块至多 262144 条静态指令（合计所有函数，含初始化器及释放指令），每次调用共享 2097152 条动态指令预算，`VM_CODE`、`IMPORTS` 和 VM 自用 `RODATA` 各 ≤64 MiB。专属调度表不计入 VM 自用 `RODATA`。每类寄存器 64 个、64 个 import、32 个函数、单循环至多 1024 次和调用累计 64 MiB 的 list/view 载荷预算不变。前端 FHE 操作数与 HDS1 站点数均不是 HVM1 指令数。
- **加载期安全**：加载 `VM_CODE` 时一次性验证所有跳转目标、寄存器索引边界、def-before-use、以及 `IMPORTS` 表与 `HefraHostFnRegistry` 签名严格匹配；
- **所有权与退栈**：
  - 赋值/覆盖目标 ref 槽前先 retain 新值（或 move 接管）再 release 旧值；分支块参数采用并行赋值语义；
  - `OP_CALL_IMPORT` 严格按 [02-abi-spec.md](./02-abi-spec.md) §2.3 执行 `gather → 独立清零 ret 槽 → 校验 → commit`；
  - 正常返回或错误退栈时释放帧内剩余非空 `ref_regs`，同时**不代替**已提交 GPU 任务的硬件 drain（在途显存仍由 `EventRecord::retained` 保活至硬件停止）。
