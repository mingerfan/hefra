# 设计交接：为 FHE 黑盒显式选择同步宿主实现

单设备实现与可用接口见 [external-kernels.md](../external-kernels.md#explicit-synchronous-host-implementation)。回归入口：`HEFRA_TEST_NATIVE=1 python -m pytest -q tests/test_stage2_sync_host.py`；另在可见 V100/A800、具备对应 SM 离线工具链时，设 `HEFRA_TEST_CUDA_STAGE2=1` 和 `HEFRA_RUNTIME_LIB` 指向启用 CUDA 的 standalone runtime 以运行真机用例。C++ 运行时的 `test_session_host` 单独检查授权在加载 DSO 之前完成。当前不实现分片宿主 ABI。

以下为原始设计约束。

起点：从包含提交 `27ab653` 的 `main` 创建新分支和独立工作区。保持 Stage 1 的 `fhe.custom_call → rns.opaque_call` 与硬件无关；不要修改 `main`。第 1 步的设备路径已实现：多卡 Plan 逐调用点核验端口放置，设备核仅在指定卡执行一次。**放置失败必须原样报错，不能转为 host call**。现有导入 ABI 是一入一出同类型密文，并非任意 `rns.poly` 接口。

建议从最窄的闭环做起：

1. 在 `python-core/stage2/_native_external.py` 的 selector 返回值中增加独立的同步宿主实现类型（例如 `SyncHostFunction`，名字未定）。它与 `CpuKernel`、`CudaKernel` 并列，不根据 `.so` 后缀或设备布局猜 ABI。先定义一入一出 RNS 端口需要的 dtype、形状、有序 basis、component/分片顺序和输出布局。主机拿到的是 canonical u32/u64 余数，不是解密后的明文。
2. 阅读 `python-core/stage2/{_native_host,_native_vm,_native_stream}.py` 与 `docs/roadmap/v0/{02-abi-spec,03-lowering-spec}.md`。现有 `host.ext_call` 属于顶层宿主编排，native 接口只接一维 f64；不要直接掏空它的类型检查。为函数体内的显式宿主调用切分设备命令序列：所需 D2H 完成并 await → 带契约的同步 host import → 验证返回视图 → 下游若需要则 H2D，保活到传输完成。宿主函数不能获取 Hefra 的 stream、device pointer 或 fence。若声明接收分片，按声明分别传视图，不擅自拼接。
3. 先用已注册的测试宿主函数验证编排，再明确部署方案。**预注册回调不等于完成作者二进制的独立部署**。正式支持作者构建的 `.so` 时，要设计包内宿主镜像与导出绑定，和 CPU Dispatch ABI 区分；检查 `runtime/include/hefra_rt/{runtime,vm}.h` 的函数签名及导入授权。不得重新依赖作者 Python、原始 `.so` 路径、sidecar 或扫描目录。保持 bundle 哈希固定、独立 allowlist、研究授权和 Unknown 状态。
4. 验收：同一 `.s1` 显式选设备或宿主，产物调用路径可区分；错误的设备绑定不进入宿主函数；覆盖错误的宿主签名/分片/返回类型、授权拒绝，以及删除作者文件后的全新进程。用数值对拍、实际调用次数及跨调用依赖一起验证，避免只测输出形状。

这项设计改变现行「Route B 只能走 Dispatch」规格，实施时同步更新规格与回归；不要顺带开启任意异步宿主外调或隐式解密。
