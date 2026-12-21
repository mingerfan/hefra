# 编译加速与逐字节复核｜Q43 D3 与完整 ResNet-20 D3

`main@790ab25` · 188Server · N=65,536 · canonical_u32_le · 串行独立进程

**主测和 GPU 已完成。** 整网 J=8 / 16 合计 **418.675 / 374.543 s**，相对 P0 **3.278× / 3.665×**。两个线程档位的 SM80 bundle 均与 P0 逐字节全等。Q43 J=1/8 确定性与真卡逐字比对通过。

**未通过：两个 `.s1` 根均不等于历史归档。未收尾：** 远端输出 `COMPLETE` 后，SSH 在附加逐文件比较时中断。未确认清理 `188Server:/tmp/hefra-compile-bench-y1Wi` 或清理后的缓存复检。下列主测来自已取回的原始 JSON，不是估算。

## 整网三代对照

| 版本 | Stage 1 s | 额外重载 s | SM80 发布 s | 两段合计 s | 对 Phase 2 | 对 P0 | Stage 1 / SM80 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase 2 · 6g | 1,550.299 | 14.056 | 655.617 | **2,205.916** | 1.000× | — | 未归档 |
| Track S3 · P0 `c7c2c0b` | 732.260 | 13.475 | 640.328 | **1,372.588** | 1.607× | 1.000× | 5,518.0 / 4,328.9 |
| `790ab25` J=8 | 292.259 | 6.559 | 126.415 | **418.675** | 5.269× | 3.278× | 6,052.9 / 1,374.8 |
| `790ab25` J=16 | 270.546 | 6.498 | 103.997 | **374.543** | 5.890× | 3.665× | 6,993.1 / 1,543.5 |

主口径是 `full.compile_graph` 返回的 `compile_s` + SM80 含内部重开、冷 nvcc/ptxas、真实 PT 发布与写包。额外重载和 SM70 plan-only 不计入合计。Phase 2 为 seed 17，Stage 2 曾并发；P0 串行含剖析开销，本轮 B 主测无内部探针。记录之比不等于完全控制变量收益。J=16 比 J=8 节省 44.131 秒（10.5%），Stage 1 峰值增加 940.3 MiB。

## 各入口墙钟与主进程峰值

| 负载 | Stage 1 s / MiB | 夹具重载 s | 新进程重载 s / MiB | SM80 s / MiB | SM70 s / MiB | Stage 1 + SM80 s |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 298.042 / 398.6 | 0.382 | 0.390 / 90.2 | 58.196 / 151.0 | 58.383 / 150.9 | 356.238 |
| A8 | 120.905 / 1,191.1 | 0.458 | 0.385 / 90.4 | 32.007 / 530.0 | 32.745 / 530.0 | 152.912 |
| B8 | 292.259 / 6,052.9 | 6.559 | 6.768 / 484.2 | 126.415 / 1374.8 | 124.166 / 1379.5 | 418.675 |
| B16 | 270.546 / 6,993.1 | 6.498 | 6.744 / 483.7 | 103.997 / 1543.5 | 103.048 / 1541.6 | 374.543 |

A 为 Q43 单刷新，两个 SM 都发布；B 为全量 20 层，SM70 plan-only。A J=1 → 8 合计 2.330×。P0 A 为 268.474 + 117.628 s（占位 ID），J=8 对其 2.525×。VmHWM 取外部约 50 ms 采样及返回值最大值，不加子进程或页缓存。

## 产物、GPU 和历史根

- A：跨线程新根 `6d8ceb6f8c8b606630287cd257376aaa08aa4a4adb2c4e8468237d8db369ca6e`，**不等于**归档 `7096dc368defc3994b38cf0fd71b461602d2357e154d32e1892ef01b6aa7c427`。
  - SM80 `d23ff6b82e042d58eeac4992b35743257c34deace1422c2c0c2d072e9f55e6b5`；HDS1 v4 1,406 + 3,374 = 4,780，3,746 描述符，49 slab + 42 EVK，CUBIN 87/87。
  - SM70 `889a3e03206275ca1ee73d86fbffbc71b1ea5259188f891555c37b94bd997684`；HDS1 v4 1,406 + 3,374 = 4,780，3,746 描述符，49 slab + 42 EVK，CUBIN 87/87。
- B：跨线程新根 `6e39595057c3d5842ce847e4bd8519246cd596ab641165db460513b53a4b294c`，**不等于**归档 `37dd63a9c67d6ea235c84561df2fbed5a367c9c52074a97060f5d4417cbc84ca`。
  - SM80 `ee38f59490977fb6ae5cddc99e20a0def15b30ceccc129dd3edd776e0b59339b`；HDS1 v4 1,695 + 109,425 = 111,120，23,310 描述符，108 slab + 225 EVK，CUBIN 87/87。
  - SM70 `ceca88a3104743064dba94dbb193203f22d47bbd9b3bc578e15cc11b2163ddfe`；HDS1 v4 1,695 + 109,425 = 111,120，23,310 描述符，108 slab + 225 EVK，CUBIN 87/87。
- A J=1/8 两架构均用真实 D3/graph.json 的 ID。`.s1` 360/360 文件 `cmp` 相同，两架构 bundle、每架构 49/49 slab 的 SHA-256 和 `cmp` 相同。B J=8/16 的 `.s1` 根、两种 SM 的整包和参数索引以及 108/108 slab 的 SHA-256 相同；附加整目录 `cmp` 结果未取回。SM70 核对 SM80 已发布的实际文件，不重复发布。
- B 的 `SHA256(UTF8("hefra:P0:placeholder:17:" + key_name))` 共 225 项，与 P0 ID 清单摘要一致。SM80 8,256,321 B，与 P0 整包、各节、参数 manifest、slab 集合摘要全等。无真实供钥，不是整网 GPU 验收。
- Stage 1 归因：`python-core/stage1/native.py::_native_identity` 包含注册模块、CAPI 与扩展二进制指纹，重建后改变了 bootstrap 与 keyswitch 的实现身份及其派生字段。A 的 214,869 字节程序有 175 字节不同，全在 bootstrap、handoff、keyswitch 三个摘要字段；展开摘要相同。A/B 用历史 DSO 身份做只读前向摘要核算，均可解释 P0 程序和根摘要差异（`postflight.log`）。没有改写工件或把诊断值当作实际根。
- V100 物理 1，`GPU-REDACTED-1`，唯一可见，运行前空闲，前后未纠正 ECC volatile/aggregate 都为 0/0。`$REMOTE_HOME/hefra-rt-16881f4/build/libhefra_runtime.so`，加载 J=8 SM70 与 42 EVK、49 slab。一次推理 **3,145,728/3,145,728 u32** 与缓存 CPU Golden 相同，输出 `f7152e7bfe600ed0d103ad45d157a4438d5cce20fc60ab6d706d00076c719901`，关闭后存活分配、当前显存、隔离和验证读取均为 0。没有使用 GPU 0。

## 独立轻量复跑（秒，含嵌套，不可相加）

两档复跑均打印 `COMPLETE` 前的成功记录，产物摘要与主测相同。以下为断线前远端终端读取值，不用复跑替代主测。

| Stage 1 | J=8 | J=16 |
|---|---:|---:|
| compile_s | 287.789 | 272.499 |
| trace | 14.197 | 14.404 |
| _select_plan | 52.875 | 52.469 |
| trial_gate_1a | 28.008 | 27.531 |
| final_gate_1a | 28.204 | 28.138 |
| convert_fhe_to_rns | 172.998 | 158.052 |
| serialize_stage1_artifact | 18.714 | 18.620 |

| Stage 2 SM80，J=8 | 秒 |
|---|---:|
| compile_s | 125.8440 |
| verify_stage1_artifact | 6.7278 |
| stage_qp_plaintexts | 13.4482 |
| simplify_rns | 64.3910 |
| preencode_coeffs | 61.5586 |
| cancel_ntt | 0.1313 |
| madd | 0.1439 |
| outline_ntt_crt | 0.2004 |
| outline_mac_trees | 0.2591 |
| to_stream | 9.8092 |
| to_hal | 2.3361 |
| _cuda_bundle | 24.2772 |
| _resolve | 0.9119 |
| finalize_cuda | 8.0229 |
| plan_rank_sites | 1.9962 |
| scheduled_stream | 4.0331 |
| lower_schedule | 1.0650 |
| _static_cuda | 6.7548 |
| emit_cuda_bundle | 0.6569 |
| publish | 1.4104 |

J=16 SM80 复跑 101.861 s，SM70 J=8/16 复跑 125.040/105.972 s；这些复跑的阶段明细尚未取回。主要热点为 Stage 1 `convert_fhe_to_rns`（包含模板和明文处理）及 SM80 `simplify_rns` 内 `preencode_coeffs`（61.559/64.391 s）。

## 来源与收尾状态

- 远端 `~/hefra-remote-compiler` 源码在编译前、结束时逐项 SHA-256 603/603 一致，清单 `f53a8726cd7fdefda87ee58cf524ae7fb8177594cbc77f63fcc121f95765abb3`。增量构建两套 profile，LLVM/MLIR Ninja 日志不变。双路 E5-2650 v4，Python 3.12.13，nvcc 12.2.140，ptxas 12.9.86。期间本地 main 外部推进至 `49a2846`，未同步该提交、回退分支、修改跟踪文件或在本地执行大环。
- 缓存预检 2,422/2,422，`COMPLETE` 前路径、大小、mtime 清单一致。SSH 在附加比较阶段断开，**未确认远端删除或清理后 2,422 项复检**。恢复后从本地仓库根目录调用本目录 `bash finish_recovery.sh`，仅取证、清理和更新报告，不重编。
- 参考 `benchmarks/resnet20_native/b466-6g-c2s-results.json` 和 `../p0_profile/p0_profile_report.{md,json}`。已回收的原始主测、逐项摘要及 GPU 记录包含在本报告 JSON。
