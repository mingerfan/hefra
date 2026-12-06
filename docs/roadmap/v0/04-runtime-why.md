# 04. Runtime 设计思路（Why）

这份文档讲清楚：**在离线 AOT + 单机多卡的前提下，Hefra v0 的 Runtime 为什么设计成一个极薄的执行壳，HAL 为什么刚好是 6 个对象，数据为什么必须三分天下，以及我们在两轮深审里亲手拆掉了哪 4 颗最隐蔽的并发与多卡暗雷？**

具体 C++ 接口、64B 落盘二进制格式、独占事件池状态机、单进程多卡 NCCL 时序和 2 槽 VM 细节，请看配套规格文档 [04-runtime-spec.md](./04-runtime-spec.md)。

---

## 一、核心定位：Runtime 不做“聪明事”，只做“稳、准、狠的事”

因为我们已经定了走**离线 AOT**，所有烧脑的全局优化（素数链、算子融合、多卡切分、静态 N 槽排程、Arena 显存打包）都在编译机上算完了。部署机器上**绝不运行 MLIR、LLVM、`ptxas` 或动态图放置器**。

所以 Runtime 绝不能膨胀成一个臃肿的动态调度框架，它的职责极其纯粹，就四件事：
1. **进门真机体检**：校验 `.hefra` 离线包完整性与字节码安全、实测本机多卡与 P2P 连通、**真刀真枪预留出显存**，选中首个达标的离线 Plan；
2. **极简 2 槽 VM 听话跑脚本**：只维护 `i64` 和真正原子引用计数的 `HefraVmRef` 两类槽位，按字节码顺序发命令、调同步宿主函数；
3. **单机多卡并发与集合通信**：用无回绕独占事件池实现单机本地向量时钟 `Fence`，用集中式成组提交管好单进程多卡 NCCL；
4. **大参数安全异步搬运**：按编译器算好的多 Span 切片，把只读模型参数（`@raw` / `@coeff` / `@pt`，由各 Plan 决定交付哪种表示）和租户专属的 `@evk` 经 Copy 队列异步倒腾进指定显存槽。**参数仓本身只搬字节、绝不在 Runtime 里偷偷跑编码器。**

---

## 二、为什么 HAL 刚好是 6 个对象，且 v0 的 `CommandBuffer` 老实做 one-shot？

IREE 的 HAL 非常全面但接口很重。Hefra v0 只保留 FHE 真正绕不开的 **6 个对象**：
1. **`Device`**：逻辑设备（一个 GPU 或 CPU 线程池），自带独立逻辑队列（`0=compute`、`1=copy`、`2=comm`）；
2. **`Buffer`**：显存/主机内存对象，追踪 `(root_alloc_id, checked_abs_offset, byte_length)`，并预留 `COLLECTIVE` 用途位供 NCCL/RDMA 注册；
3. **`Executable`**：装载离线编好的原生 Kernel（CPU `.so` 或 CUDA 精确 SM 的 `.cubin`）；
4. **`CommandBuffer`**：命令录制载体。**v0 刻意老实做成 one-shot（一次性录制、提交时整体 move 给在途票据、重复提交报错）**——我们不再在 v0 画大饼承诺“间接绑定表重绑 + CUDA Graph 复用”（把那些清晰留给 v1），先确保录制态、提交态和在途对象保活 100% 不出错！
5. **`Fence`**：单机多队列异步因果同步栅栏；
6. **`Channel`**：多卡/多机集合通信通道（配 `HefraChannelProvider` 内部接口）。

只要把这 6 个对象封在 Runtime 内部，上层 VM 和编译器完全不碰 CUDA/ROCm/NCCL 私有细节。

---

## 三、为什么数据必须“三分天下”：`vm.rodata` / 模型明文参数（`@raw/@coeff/@pt`）/ `@evk`？

FHE 的运行时数据和传统 AI 推理完全不是一回事，把所有静态数据混在一起会立刻踩爆显存和部署安全：

| 数据类别 | 典型体量 | 归属与生命周期 | Hefra 的处理方式 |
| :--- | :--- | :--- | :--- |
| **RNS 素数种子 & FFT/NTT 旋转因子表** | 种子仅几 KB；展开表几 MB~几十 MB | 跟随 `CryptoContext`，全会话只读常驻 | 只把几 KB 素数与原根规范放进 `vm.rodata`；启动时由 `vm.initializer` 按版本化确定性算法**现场派生并校验**常驻显存表，既让离线包极小，又避免运行时每次重算 |
| **模型明文权重（`@raw` / `@coeff` / `@pt`）** | 原始 `@raw` 为 $4N$；`@coeff` 为 $8N$；全量 `@pt` 为 $8NL$（`u32` 为 $4NL$） | 属于模型/程序，多用户共享 | 由 Stage 2 的 `stream` 编码规划按明文决定离线交付哪种表示（部署只打包该 Plan 实际需要的那一份，绝不冗余带三份！），统一以内容寻址只读文件挂载（支持 mmap + 固定容量 **Pinned Staging Ring Buffer** 异步分块搬运进显存槽）；在线编码核作为普通 `Executable` Dispatch 跑在计算队列上，**`ParamStore` 永远只管搬字节，不调编码器** |
| **用户评估密钥 `@evk`**（Relin / Rot / Conj） | **数 GB ~ 数十 GB**（远超单卡显存！） | **属于具体加密用户/租户**，绝不能打进通用模型包！ | 独立挂载为 `@evk` 参数仓（换用户请求只换挂载的 keyset 句柄，不重加载模型），由 Copy 队列按活动坐标合并出的**多 Span** 异步搬入编译器指定的预取槽（传统前缀基即 Q 前缀 + P 尾部） |

---

## 四、单机调度 vs 多机 SPMD：对 IREE Vector Clock Frontiers 的精准取舍

前面调研 IREE 2026 年的实验性 `Vector Clock Frontiers` 时，我们对照自身执行模型（**单机内精细调度 + 多机间规整 SPMD**）做了非常克制的取舍：
- **多机间不引入跨机 `FrontierTracker` 和 `io_uring proactor`**：未来多机走 SPMD，每台机器跑同一份离线产物，跨机交互全走 `HefraChannel`（NCCL/UCX/MPI），跨机因果序由通信库和本地流顺序兜底，没必要手写上万行跨机异步网络因果引擎。
- **单机内轻量借鉴“本地向量时钟”思想**：在一台机器内部，一个 `HefraFence` 就是一组按 `queue_id` 排序的稀疏表 `[(queue_id, epoch), ...]`——同一条队列 join 取 `max(epoch)`、不同队列各自保留，天然消除重复等待，且同一条 CUDA stream 对自己已发布的历史 epoch 免插 `cuStreamWaitEvent`。
- **多机 `ChannelProvider` 的一个关键纠偏**：单机内一个进程要同时管理多张 GPU（不像每卡一进程那样一个进程只有一个 `default_rank`），所以 `HefraChannelProvider` 必须按通信域返回 **`(global_rank_count, local_ranks[], rank_to_device[])`**！这样单进程多卡和未来多机多进程 SPMD 用同一套抽象零缝对接。

---

## 五、两轮深审里亲手拆掉的 4 颗致命 Runtime 并发暗雷

### 暗雷 1：为什么既要废除“256 槽 `CUevent` 固定环”，又要彻底拆开 `Fence` 与 `CUevent` 的生命周期？
这里藏着两代连续的经典 GPU 并发大坑：
- **第一代坑（固定环回绕）**：如果写 `ring[epoch % 256]`，只要单条队列提交超过 256 次，epoch 257 就会原地覆写 epoch 1 的 `CUevent`！迟到的消费者拿旧 Fence 来等 epoch 1，轻则多等 256 个任务，重则竞态漏等直接读脏显存。
- **第二代坑（小事件池空转死锁）**：即便换成独占事件池，如果偷懒让调用方手里的 `Fence` 直接钉住 `EventRecord`，再让 `EventRecord` 必须等 `lease_count == 0` 才释放 `retained`（里面挂着上游事件的租约），那只需要 `A（计算队列）→ B（拷贝队列等 A）→ C（计算队列等 B）` 三步就能锁死整个小池子——就算 A 和 B 在 GPU 上**早就全部算完、整张卡 100% 空闲**，只要调用方手里还握着 B 的 Fence 准备提交 C，B 不能回收 → B 持有的 A 也不能回收 → C 永远拿不到新事件，当场死锁！

**彻底根治方案（4 步清晰加锁协议，不做无锁黑魔法）**：
1. **逻辑 `Fence` 只存纯值，永不钉死事件池**：`HefraFence` 是不可变稀疏值表 `(runtime_instance_id, [(queue_id, epoch), ...])`，完全不持 `CUevent` 指针或租约；
2. **先预留本次 signal 事件，再 pin 上游**：collective 一次性预留全组事件；池满时在**不持任何队列锁和上游 pin** 的状态下推进回收，绝不拿半组等半组；
3. **源锁内原子取 pin → 立刻解源锁 → 再单持目标锁排 CUDA**：消费端先短暂进源队列锁（已落入 `completed_epoch` 就直接跳过，否则给 pending 记录加 `hw_waiter_pins` 后立刻放锁），再单独持目标队列锁执行 `cuStreamWaitEvent` + 入流 + `cuEventRecord`，既防跨队列 ABBA 互锁，又保住被等 `CUevent` 绝不被提前重录；
4. **硬件完成即刻两步回收**：FIFO 队头经 `cuEventQuery` 确认硬件完成后，立刻推进 `completed_epoch`、摘掉 pending、**马上移出并在锁外释放 `retained`（释放 Buffer、CommandBuffer 以及上游的 `hw_waiter_pins`）**，即使本事件仍有下游 pin 也继续推进后续队头！`CUevent` 本体在生产者完成且最后一个 `hw_waiter_pins` 归还时立刻回池。调用方把旧 `Fence` 拿在手里十年，也不会卡住池里任何一个硬件事件！

### 暗雷 2：为什么取消 Runtime 动态 EVK LRU 缓存，改由编译器单一所有权管静态 N 槽？
如果编译器一边给 offloaded 参数插 `dealloc`，Runtime 一边又想做动态 LRU 驱逐缓存，会立刻踩出两类地狱 Bug：
1. **未提交录制期驱逐竞态**：EVK 槽刚被录进 CommandBuffer（还没 `queue_execute`，所以 `last_use_fence` 还没更新），Copy 线程看一眼旧 Fence 觉得没人用，立刻把槽覆写成另一把旋转密钥，Compute 跑起来读的就是错密钥！
2. **多槽预留死锁**：如果一个算子同时要占多个槽，并发任务互持一半互等直接死锁。

因为 v0 是离线 AOT 静态图，直接把所有权收归**编译器单一管理**（显式静态 N 槽 Ring + 编译期提交图 15 行判环），Runtime 的 `HefraParamStore::async_load_spans` 只需老老实实往编译器指定的 `dst_slot` 异步搬运多个 Span！彻底省掉几千行高危动态状态机，零未提交驱逐竞态。
- 同理，mmap 经过 **Pinned Staging Ring Buffer** 搬运时，每一块 staging chunk 明确绑定其读取者 H2D 的 `HefraEventRecord`，必须等 H2D 完成才能覆写；`mount_memory_entry` 挂载的用户内存也必须带保活回调，在 DMA 完成前绝不释放。

### 暗雷 3：单进程多卡 NCCL 的“单线程自锁”与“早发 Fence”陷阱
单进程控制多张 GPU 跑 NCCL 时，最容易写出两类翻车代码：
1. 同一线程先在 rank 0 提交并等 rank 0 完、再去提交 rank 1 → rank 0 永远等不到 rank 1，当场死锁；
2. 还没确认 `ncclGroupEnd()` 把全部 rank 成功压进流，就先发布了某张卡的完成 Fence → 下游计算核提前开跑读到半截通信数据！

**v0 硬规矩**：集中调度器先给全部本地 rank 插好各自前置等待，再按全局一致 `seq_id` 用 `ncclGroupStart() ... ncclGroupEnd()` 成组发射；**先确认 `ncclGroupEnd()` 成功入流 → 再依次在各 rank 通信流 `cuEventRecord` → 最后统一发布各 rank 的 `HefraFence`**！一旦任一 rank 出错或超时，立刻 `ncclCommAbort` 隔离整个受影响 communicator、唤醒所有等待者，且在硬件确认停止前绝不复用 Arena 或 unpin 主机内存。

### 暗雷 4：离线 AOT 启动体检绝不能“纸上谈兵”——但也不能傻扫几十 GB 的 SHA-256！
- 离线包落盘必须用纯小端定长 64B Header + 64B TOC（全相对 `offset/length`，canonical JSON META，零 C 指针）；
- 启动时不靠 `totalGlobalMem` 估猜，也不靠 `actual_sm >= min_sm` 蒙混过关——必须按可见 GPU 做 UUID 一对一绑定、精确匹配 SM、实测 `cudaDeviceEnablePeerAccess` 真正打开、核验 `feature_bits`（遇未支持特性如 v1 有理数重缩放立刻 fail-closed 拒载）、核验 `@raw/@coeff/@pt/@evk` 的描述符、`context_id/keyset_id/residue_format/binding_format/方向/每个 Span 边界`（严防 `u64/u32` 混载）、并**真机实际分配预留出每卡 Arena（含在线编码 workspace）、预取槽、library workspace 和 pinned 池**！任何一项不达标就完整回滚该候选 Plan，切到包里下一个合法 Plan（或清晰报错，绝不单卡静默降级破坏多卡通信域）。
- **为什么尽量不对几十 GB 大参数做启动全量 SHA-256？**
  - FHE 大模型里，原始权重 2~5 GB、派生明文 5~50 GB、租户 `@evk` 更是动辄 20~80 GB。按 2 GB/s 有效读盘算，每次冷启动重扫 40 GB 就要白烧 **20 秒**，直接毁掉冷启动延迟并与真正加载抢 I/O；
  - 更现实的是，**启动时扫完 80 GB 也挡不住下一秒被外部进程原地覆写**！
  - 因此 v0 **不设笨重的全盘严格重算模式**：启动时只对**小体积控制面与代码段**（Header 结构、TOC、JSON META、`VM_CODE`、`CPU_ELF / CUDA_CUBIN`，总共几 KB~几 MB，耗时几毫秒）做完整校验；对已入库的 GB 级大参数只验清单内容 ID、文件存在性、字节长度和 Span 边界（**校验阶段读 payload 为 0 字节**），靠**不可变版本化挂载 + Session 保活同一只读 `fd`** 守住一致性。

---

## 六、小结

Hefra v0 Runtime 的精髓就一句话：**把编译期能算清的事（显式 N 槽、提交图无环、多卡通信序）全交回编译期，把运行时绕不开的事（独占事件池、在途对象保活、NCCL 成组提交与故障隔离、真机体检预留）写得铁板一块。**

具体二进制格式、C++ 类定义与协议细则见 [04-runtime-spec.md](./04-runtime-spec.md)。
