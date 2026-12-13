# Stage 2 同步宿主调用：实现与验收

作者先看[黑盒作者契约](../black-box-author.md)和[绑定示例](../external-kernels.md#explicit-synchronous-host-implementation)。本页供修改编译器或 Runtime 时定位依赖和复现实验。实现基线为 `02ca4c4`，借用 ABI、Session、物理调度、Stage 2 和验收套件分别见 `5d1c43e`、`1b1c54d`、`172b2c5`、`ba155ff`、`1e39146`。

## 代码路径

1. `python-core/stage2/_native_external.py` 按 `.s1` 原有 `(semantic_id, contract_sha256)` 调 selector，分别处理 `CpuKernel`、`CudaKernel` 和 `SyncHostFunction`。不因设备放置失败改选宿主。`_native_cpu_image.py` 只检查动态符号和 ELF 依赖，不 `dlopen`。v1 继续传递完整宿主视图，v2 使用借用 Buffer。预注册 v2 用 `SyncHostFunction.registered`，无需加载作者代码才能决定编译路径。
2. 逻辑 `stream.sync_host_call` / `hal.sync_host_call` 保留非原位读写和闭区间生命周期。`_native_vm.py` 在 CPU 上沿用隐式队列链。CUDA 走 `_native_multigpu.py` 和 `_native_async_{schedule,stream,hal}.py`：按 reaching definition 区分带步长的边界分片和紧凑中间结果；每站点一个 `stream.sync_buffer_call` → `hal.sync_buffer_call`，不是 HDS dispatch 或 HCG collective。
3. 等待前沿覆盖所有 rank 的上传、计算、fill、前次调用和在途 collective 的发送与接收，包括 Arena 复用的远端读。该边界保守地汇合计算与通信，不对无关的参数预取做全局 drain。`native.py::_link_async_schedule` 复核各 rank 的物理区间。`_native_emit.py` 将实现绑定与逐站点布局分别写入 `host_imports` 和 `host_buffer_sites`。纯宿主计划无需 HDS 或占位镜像。
4. `runtime/src/bundle.cpp` 校验元数据；`c_api.cpp` 按实际部署 UUID 和预留根资源创建 HAL subspan。Session 导入 `(site, wait, signal)` 只负责授权范围内的绑定和执行；CPU 用 `(site, 0, 0)`。`vm.cpp::invoke_buffer_fn` 在依赖完成后创建两份真正的 VM `List<Buffer>`，只借给本次 `HefraHostFn`，不允许任意 VM 字节码传入、替换或保存列表。作者返回成功才发布完成信号。引用计数保证分配存活，防止覆盖依赖的是排程而非引用计数。
5. 保留独立摘要、研究授权、逐名 allowlist 和 `Unknown`。`inspect_bundle` 在 `plans[id].buffer_calls` 列出调用序列，`metadata.host_buffer_sites` 提供详细布局；镜像按字节去重，不按 symbol 合并调用点。顶层 f64 宿主编排不变。与 `71d55ef` 合并后，多卡或多密文返回统一走 `output_spans` 和 `hal.download_results`。末尾 `gather_limbs` 只收集有效行，不读 padding；它为公开返回服务，不是调用前的隐式归集。即使纯宿主计划无 HDS，也可有结果 HCG。

## 复现

```bash
cmake -S runtime -B build/rt -DCMAKE_BUILD_TYPE=Release
cmake --build build/rt -j4
ctest --test-dir build/rt --output-on-failure
HEFRA_TEST_NATIVE=1 python -m pytest -q tests/test_stage2*.py tests/test_abi_layout.py tests/test_packaging.py
python scripts/build_wheel.py --verify
```

离线导出需要支持目标 SM 的 `nvcc` 和 Driver API 的头文件及链接 stub。必要时指定 `HEFRA_NVCC`、`HEFRA_PTXAS`、`CUDA_HOME`。不要让编译机的新版工具链生成部署驱动不能加载的镜像。下例输出目录必须为空：

```bash
HEFRA_TEST_NATIVE=1 python tests/test_stage2_sync_host_buffers.py --export pack --sm 70 --ranks 2 --preregister --p2p
# 8 卡改为 --sm 80 --ranks 8；无全互联 peer access 时去掉 --p2p，不冒充已验收。
# 将可信的 pack 和 standalone runtime 源码分别送到目标机，在分配的 GPU 内：
cmake -S runtime -B build -DHEFRA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure
python3 -IS pack/_sync_host_buffers_runner.py --verify pack --runtime-lib build/libhefra_runtime.so --repeat 5
```

`--preregister` 额外生成一个 `registered.so`，只用于预注册用例。嵌入用例不使用该文件，默认导出也不包含任何独立作者镜像。独立 runner 使用标准库并复用 `test_m2_multigpu_golden.py` 的 ctypes 声明，不导入 Hefra 编译器、pytest 或 oracle 包。

## 真机记录

| 环境 | 验收内容 | 结果 |
|---|---|---|
| `188Server`，V100 SM70 | 以完整 UUID 限定物理卡 1、2，单卡另用物理卡 2，未使用物理卡 0 | CUDA CTest 11/11；单卡 5 例，双卡 6 例及反向 UUID 全通过 |
| `A800_XN`，A800 SM80 | Slurm `dzagexclu12`，`--gres=gpu:8`，`gpu9`，作业 `6902216` | `COMPLETED`，CUDA CTest 11/11；8 卡 6 例及反向 UUID 全通过 |

每种绑定在同一 Session 用变化的输入执行 6 次。双卡 u64 为 3 个 limb，八卡 u64/u32 分别为 9/10 个 limb；另有单 limb 空 rank。逐字比较回调实际输入、跨 limb 整数 oracle、所有完整的公开输出，并验证返回中没有 padding。连续两站点共观察 12 次调用，单站点 6 次，与卡数无关。`rescale-p2p` 验证两个真实广播、有非零 P2P 字节、回调输入正确且后续加法正确。额外一次故障注入只进入第一站点，后继 dispatch 与下载均未发生，Session 被隔离，关闭后无存活分配。

测试作者自行通过 CUDA Driver API 中转有效行；这不是零拷贝性能测试。逐项核对框架的分片上传、完整结果下载、集合通信中转及 P2P 字节数。例如双卡 u64 三 limb 的 `chain`：输入 512 字节、输出 384 字节，`host_staged` 结果归集另计每向 384 字节；两次回调之间没有额外传输。另用同一 `.s1` 在 V100 对比设备→设备、旧视图→旧视图、设备→旧视图、设备→借用、借用→设备，实际宿主调用数分别为 0/2/1/1/1。该例公开 I/O 每向 384 字节；旧视图混合路径为 768 字节，借用混合路径仍为 384 字节。还用构建的 wheel 和独立 CUDA Runtime 复测了双卡公开 Python runner 自动识别环度数。

验收用的静态 CUDA 核采用 CUDA 12.2 编译 PTX，12.9 `ptxas` 离线汇编；本机 CUDA 13.5 的 SM80 镜像曾在该 A800 驱动上报 `CUDA_ERROR_INVALID_IMAGE`，不是加载失败后自动降级。测试不覆盖跨进程、异构放置、异步作者返回或非 CUDA 硬件。
