# P0 编译剖析｜Q43 D3 单刷新与完整 ResNet-20 D3

`main@c7c2c0b` · `188Server` · N=65,536 · SM80 · 静态 CUDA 默认融合 · 单次实测，四个独立进程串行

**优先处理两处：trace 的小文件同步和离线编码。** 整网 `FheFunction.trace` 中 7,471 次 `fsync` 就花了 **269.42 s**，占 Stage 1 编译的 36.8%。Stage 2 的 `_CoeffEncoder.__call__` 花了 **331.95 s**，发生在 `simplify_rns → _fold_zeros`，不是 `finalize_cuda`。两者都不会因把 MLIR 遍历改写成 C++ 自动消失。

| 入口 | 编译 s | 另一次显式重载 s | 入口总墙钟 s | 进程 CPU s | VmHWM MiB |
|---|---:|---:|---:|---:|---:|
| A1 单刷新 Stage 1 | 268.474 | 0.780 | 269.291 | 226.377 | 420.7 |
| A2 单刷新 Stage 2 | 117.628 | — | 117.629 | 77.189 | 246.2 |
| B1 整网 Stage 1 | 732.260 | 13.475 | 745.801 | 436.339 | 5,518.0 |
| B2 整网 Stage 2 | 640.328 | — | 640.328 | 581.956 | 4,328.9 |

A1 的编译列为 `compile_stage1`，B1 为夹具原始 `compile_s`（`full.graph()` 至编译返回）；入口总墙钟还含显式重载和少量夹具开销。Stage 2 编译列是 `compile_stage2_cuda`，含独立重载、真实 PT 写盘、冷 nvcc/ptxas 与 bundle 写入。整网两段编译本次合计 **1372.59 s**，不把额外重载算两次。

归档的 723.540 s 对应 B1 编译（本次 +8.72 s）；685.453 s 对应 seed 17 / SM80 发布（本次 -45.13 s）。**580.600 s 是 SM70 plan-only**，不是本次目标。旧 Stage 2 四进程有重叠，本次串行；未把旧秒数按新比例摊派，也不能用差值声称优化或回退。

**整网两段合并看，离线编码 515.97 s、`os.fsync` 370.90 s、已计时的大块 SHA-256 200.20 s。** 三者按不重叠的 self 归属共 1,087.07 s，占编译本体 **79.20%**。这些工作包含必须保留的验证和持久化，不能把 79.20% 当作可消除的比例。

## 1. 给改写团队的顺序与回收量

按本轮独占时间池，指定五条线排序为 **S2.1** → **C1** → **C2** → **C3** → **S1**。**S2.1 后端应和 Stage 2 coeff 接入一起排期**：两段编码合计 515.97 s，若这些工作实际达到 2× / 4×，回收 258.0–387.0 s；表中 S2.2 是接入增量，不能再与合计相加。

| 范围 | Stage 1 池 s | Stage 2 池 s | 可替代基数 s | 2× 回收 s | 4× 回收 s |
|---|---:|---:|---:|---:|---:|
| S2.2（S2.1 接入 coeff） | 0.00 | 331.95 | 331.95 | 165.97 | 248.96 |
| S2.1 | 184.02 | 0.00 | 184.02 | 92.01 | 138.01 |
| C1 | 82.49 | 10.14 | 92.64 | 46.32 | 69.48 |
| C2 | 0.00 | 71.19 | 71.19 | 35.60 | 53.39 |
| C3 | 0.00 | 11.21 | 11.21 | 5.61 | 8.41 |
| S1（只算重复 clone） | 0.00 | 0.71 | 0.68 | 0.34 | 0.51 |

表中每一秒只归一个范围。**实测是耗时池，不是回收承诺**：若该池有效加速为 r，则回收 `T × (1 − 1/r)`；2× 和 4× 是敏感性情景，不是置信区间。没有实现前无法从一次基线推出真实加速比。未把存量原生 Pass、工具链、哈希、持久化或所有释放时间强行分给改写。

- **另开持久化任务，比机械搬运 Python 更重要。** `python-core/dsl/native.py::_Fhe.const_raw → cache.ContentStore.put → os.fsync` 平均每个新 raw 36.06 ms；仅这段同步若减少一半就是 134.71 s。先设计私有暂存、受控并发与最终发布的耐久性边界；不能简单删除 fsync、哈希校验或授权检查。B2 的 QP 暂存和 slab 收尾也有 58.93 s 同步、84.82 s 大块 SHA-256，归到 S2.3 的单独评估，不属于 `publish()` 自身。
- **S2.1 / S2.2**：已有串行原生 CPU 编码；优先按唯一输入做有界批处理和独立 worker，保留 QP 逐行重放。普通模板 `3,582` 次查表仅 `199` 次生成，不能再乘 18。Stage 2 在 zero-fold 首次使用时就要返回准确判零结果。
- **C1**：分析/数值 30.01 s，模板、规划和转换编排 38.78 s，跨两个编译入口的 Python `_scan`/重放 23.85 s。另有 `_constants` 的 33.83 s 大块哈希，不算作普通 Python 循环收益。先区分可共享的不可变模板与必须逐站重验的来源。
- **C2**：逻辑 Stream/HAL/解析 34.20 s，rank 与绑定 23.68 s，异步 DAG 2.21 s，物理 Stream/HAL/链接 10.15 s，VM/HDS 0.95 s。建议先做逻辑 Stream/HAL，再做 rank 展开，最后评估去掉第二套物理 IR；不要用 111,120 个站点估算 VM 指令数。
- **C3**：四项 Python 取消、收缩和 outline 合计 11.21 s，不含已原生的 pointwise 或编码。**S1**：54 次 `_clone` 复制 24,462 个 op；仅按 3 个私有体各留一次，重复 clone 的直接上限 0.675 s。下游若能复用物理计划可再省，但必须先证明等价；未将任何 C2/C3 秒数重复计入 S1。

## 2. Stage 1：图构造、Gate 与 PT

### B1 不重叠的入口分段

| 直接阶段（按执行先后） | 墙钟 s | 占入口 | RSS 进 → 出 MiB | 内部采样峰值 MiB |
|---|---:|---:|---:|---:|
| `full.graph` | 0.016 | 0.00% | 53 → 56 | — |
| `dsl.native.FheFunction.trace` | 316.470 | 42.43% | 56 → 2,055 | 2,056 |
| `plan.fhe_expand_and_inline` | 0.538 | 0.07% | 2,055 → 2,058 | 2,058 |
| `_select_plan` | 72.100 | 9.67% | 2,059 → 5,090 | 5,094 |
| `analysis.verify_fhe_crypto_contract (final)` | 36.359 | 4.88% | 5,090 → 5,092 | 5,092 |
| `convert_fhe_to_rns` | 270.246 | 36.24% | 5,092 → 5,094 | 5,256 |
| `artifact.serialize_stage1_artifact` | 36.009 | 4.83% | 5,094 → 5,206 | 5,499 |
| `artifact.verify_rns_artifact (explicit reload)` | 13.475 | 1.81% | 4,943 → 4,943 | 4,945 |
| 余项（含入口编排、未单列的调用及释放） | 0.589 | 0.08% | — | — |

当前版本没有 `full.build`；`full.graph` 只建 DSL 函数，真正的 `forward` 在 `FheFunction.trace` 内执行。trace 共 316.470 s，除同步外，`Map.apply` 的 self 是 24.118 s（包含未单独包装的 DSL 和 mask 操作），流式 SHA-256 是 13.000 s。`7,890` 个 raw 引用里有 `7,471` 次新建入库，另 `419` 次为既有文件校验。

- `_select_plan` 已含 trial Gate 1A。trial / 最终验证为 35.912 / 36.359 s；两次直接 `_hard_gate` 为 14.935 / 15.553 s，`_walk` 为 18.777 / 18.606 s，另各有约 2.18 s 的 KS 规划重放。所有上下文中原生 `hefra-verify-fhe-crypto-contract` **0.814 s / 938 次**。`_walk` 下大块 inline 数据复核哈希 12.812 s。
- `convert_fhe_to_rns` 的 270.246 s 中，主图 `annotate` 0.097 s，所有原生 `hefra-convert-fhe-to-rns` 共 1.033 s；`finish_templates` 267.200 s。普通 `bind_constants` 36.993 s，私有 `Region.persist → bind_qp` 215.418 s。后两段是兄弟路径。
- 序列化中 `_scan` 推导 5.125 s、**最终程序** bytecode 写入 0.174 s、`_collect` 0.820 s、写后重开 13.010 s（其中 `_scan` 11.008 s）、`verify_qp_store` 13.037 s。夹具再重开 13.475 s（`_scan` 11.596 s）；B2 另在新进程重开 14.166 s。下表的 `write_bytecode` **全程**还含模板快照。

| CPU 编码分路 | 普通 ONLINE s | QP ONLINE s | QP COEFF_TO_NTT s | 普通 scalar s | 普通 / QP fsync s |
|---|---:|---:|---:|---:|---:|
| A1 | 12.524 | 89.538 | 78.615 | 0.931 | 13.820 / 30.046 |
| B1 | 12.554 | 89.738 | 78.513 | 0.952 | 13.091 / 29.380 |

A/B 都是 158 个普通向量、41 个普通标量、158 个 QP；`_constant` 全程计数还包括验证，不等于新生成数。B 的 `BootstrapPlan.freeze` 18 次、`materialize` 54 次，`_constants` 共 72 次；三份私有定义只执行三次 `bind_qp`。A 的 QP 绑定单独就占整个 A1 入口 80.2%，不能用单刷新乘 18 预测整网。

### Stage 1 self 排名（编译本体，剔除夹具另一次重载）

**B1 · 整网 Top 18**

| # | 函数 | self s | 占比 | inclusive s | 调用 | HWM MiB |
|--:|---|---:|---:|---:|---:|---:|
| 1 | `os.fsync` | 311.893 | 42.59% | 311.893 | 7,828 | 5,254.9 |
| 2 | `Runtime.ONLINE_ENCODE` | 102.292 | 13.97% | 102.292 | 316 | 5,254.9 |
| 3 | `Runtime.COEFF_TO_NTT` | 78.513 | 10.72% | 78.513 | 158 | 5,254.9 |
| 4 | `SHA256.update` | 63.232 | 8.64% | 63.232 | 35,625 | 5,254.9 |
| 5 | `SHA256.init_data` | 30.371 | 4.15% | 30.371 | 20,200 | 5,518.0 |
| 6 | `packing.Map.apply` | 24.118 | 3.29% | 312.840 | 27 | 2,055.2 |
| 7 | `artifact._scan` | 9.208 | 1.26% | 16.133 | 2 | 5,518.0 |
| 8 | `analysis._vec_mul_outward` | 8.158 | 1.11% | 8.158 | 64,176 | 5,093.4 |
| 9 | `analysis._hard_gate` | 7.867 | 1.07% | 40.264 | 938 | 5,149.5 |
| 10 | `analysis._walk` | 7.500 | 1.02% | 37.383 | 2 | 5,093.4 |
| 11 | `cache._stream_digest` | 7.384 | 1.01% | 36.786 | 7,828 | 5,254.9 |
| 12 | `cache.canonical_json` | 6.625 | 0.90% | 6.625 | 215,065 | 5,518.0 |
| 13 | `s2c_first._diagonals` | 5.682 | 0.78% | 5.682 | 108 | 5,072.1 |
| 14 | `analysis._vec_add_outward` | 5.436 | 0.74% | 5.436 | 31,240 | 5,093.4 |
| 15 | `bootstrap_plan._inspect` | 5.230 | 0.71% | 6.556 | 90 | 5,149.5 |
| 16 | `cache.ContentStore.put` | 4.506 | 0.62% | 353.184 | 7,828 | 5,254.9 |
| 17 | `bootstrap_plan.input_origins` | 4.470 | 0.61% | 5.764 | 3 | 5,093.4 |
| 18 | `s2c_first.S2CFirst.build` | 3.688 | 0.50% | 11.188 | 18 | 5,094.3 |

**A1 · 单刷新 Top 10**

| # | 函数 | self s | 占比 | inclusive s | 调用 | HWM MiB |
|--:|---|---:|---:|---:|---:|---:|
| 1 | `Runtime.ONLINE_ENCODE` | 102.062 | 38.02% | 102.062 | 316 | 420.4 |
| 2 | `Runtime.COEFF_TO_NTT` | 78.615 | 29.28% | 78.615 | 158 | 420.4 |
| 3 | `os.fsync` | 43.866 | 16.34% | 43.866 | 357 | 420.4 |
| 4 | `SHA256.update` | 18.200 | 6.78% | 18.200 | 6,666 | 420.4 |
| 5 | `SHA256.init_data` | 12.603 | 4.69% | 12.603 | 579 | 420.4 |
| 6 | `cache._stream_digest` | 4.315 | 1.61% | 20.666 | 357 | 420.4 |
| 7 | `wide_encoding.WideEncoder._encode` | 1.626 | 0.61% | 182.915 | 316 | 420.4 |
| 8 | `pathlib.Path.read_bytes` | 1.235 | 0.46% | 1.235 | 186 | 420.4 |
| 9 | `s2c_first._constant` | 0.944 | 0.35% | 0.944 | 42 | 420.4 |
| 10 | `wide_encoding.WideEncoder._plan` | 0.480 | 0.18% | 0.480 | 474 | 420.4 |

### Stage 1 指定探针全景（整个夹具，含显式重载）

| 函数（含嵌套，不可跨行相加） | A 调用 | A inc / self s | B 调用 | B inc / self s |
|---|---:|---:|---:|---:|
| `dsl.native.FheFunction.trace` | 1 | 0.020 / 0.020 | 1 | 316.470 / 0.015 |
| `plan.fhe_expand_and_inline` | 1 | 0.001 / 0.001 | 1 | 0.538 / 0.241 |
| `_select_plan` | 1 | 2.495 / 0.002 | 1 | 72.100 / 0.017 |
| `plan.fhe_level_and_scale_plan` | 1 | 1.264 / 0.004 | 1 | 26.209 / 0.041 |
| `bootstrap_plan.BootstrapPlan.freeze` | 1 | 1.256 / 0.004 | 18 | 22.068 / 0.068 |
| `s2c_first.S2CFirst.build` | 1 | 0.664 / 0.214 | 18 | 11.188 / 3.688 |
| `bootstrap_plan.BootstrapPlan.materialize` | 3 | 2.005 / 0.004 | 54 | 37.066 / 0.046 |
| `bootstrap_plan._constants` | 4 | 1.858 / 0.009 | 72 | 34.003 / 0.173 |
| `c2s_plan.propose` | 1 | 0.148 / 0.013 | 1 | 5.351 / 0.282 |
| `c2s_plan.implement` | 1 | 0.139 / 0.018 | 1 | 0.280 / 0.024 |
| `analysis.verify_fhe_crypto_contract` | 2 | 1.598 / 0.001 | 2 | 72.272 / 0.048 |
| `PM:hefra-verify-fhe-crypto-contract` | 54 | 0.034 / 0.034 | 938 | 0.814 / 0.814 |
| `analysis._hard_gate †` | 54 | 1.923 / 0.394 | 938 | 40.264 / 7.867 |
| `analysis._walk` | 2 | 0.001 / 0.001 | 2 | 37.383 / 7.500 |
| `keyswitch_plan.plan_keyswitches` | 4 | 0.440 / 0.024 | 4 | 8.765 / 1.165 |
| `convert_fhe_to_rns` | 1 | 250.704 / 0.001 | 1 | 270.246 / 0.048 |
| `keyswitch_plan.KeySwitchBindings.annotate` | 2 | 0.004 / 0.004 | 19 | 0.172 / 0.172 |
| `PM:hefra-convert-fhe-to-rns` | 4 | 0.022 / 0.022 | 55 | 1.033 / 1.033 |
| `templates.finish_templates` | 1 | 250.590 / 0.009 | 1 | 267.200 / 0.258 |
| `bootstrap.BootstrapSite.inline` | 1 | 34.420 / 0.013 | 18 | 50.608 / 0.195 |
| `s2c_first.bind_constants` | 1 | 33.655 / 0.050 | 18 | 36.993 / 0.208 |
| `s2c_first._stage_constant` | 199 | 33.343 / 0.098 | 199 | 32.566 / 0.071 |
| `c2s.bind_qp` | 3 | 215.945 / 0.134 | 3 | 215.418 / 0.140 |
| `wide_encoding.WideEncoder.encode` | 158 | 12.713 / 0.014 | 158 | 12.737 / 0.014 |
| `wide_encoding.WideEncoder._encode_qp` | 158 | 170.256 / 0.039 | 158 | 170.385 / 0.041 |
| `wide_encoding.WideEncoder._encode` | 316 | 182.915 / 1.626 | 316 | 183.068 / 1.705 |
| `s2c_first._constant` | 43 | 0.954 / 0.954 | 77 | 1.040 / 1.040 |
| `artifact.serialize_stage1_artifact` | 1 | 14.407 / 0.104 | 1 | 36.009 / 2.468 |
| `artifact._scan` | 3 | 1.446 / 0.467 | 3 | 27.729 / 13.888 |
| `PM:hefra-verify-rns-artifact` | 4 | 0.106 / 0.106 | 4 | 1.657 / 1.657 |
| `artifact.verify_rns_artifact` | 2 | 1.458 / 0.020 | 2 | 26.485 / 0.139 |
| `keyswitch_verify.verify_keyswitches` | 2 | 0.059 / 0.034 | 2 | 1.560 / 1.035 |
| `c2s.verify_qp_store` | 1 | 13.297 / 0.015 | 1 | 13.037 / 0.014 |
| `MLIR.Operation.write_bytecode` | 53 | 0.048 / 0.048 | 750 | 2.239 / 2.239 |
| `MLIR.Module.parse` | 42 | 0.100 / 0.100 | 603 | 3.254 / 3.254 |

† `_hard_gate` 会在模板重放里再次进入。表中 inclusive 为各次调用之和，B1 同名最外层的去嵌套并集为 37.240 s；`self` 不双算。原生 Pass 行来自 `PassManager.run`，不把解析管线算进执行。

## 3. Stage 2：化简时编码，绑定时打包，最后才发布

### B2 不重叠的入口分段

| 直接阶段（按执行先后） | 墙钟 s | 占入口 | RSS 进 → 出 MiB | 内部采样峰值 MiB |
|---|---:|---:|---:|---:|
| `planned.verify_stage1_artifact` | 14.166 | 2.21% | 54 → 224 | 565 |
| `c2s.expand_c2s` | 1.081 | 0.17% | 221 → 221 | 221 |
| `fhe.lower_planned` | 0.000 | 0.00% | 221 → 221 | — |
| `_plaintext_count` | 0.327 | 0.05% | 221 → 221 | 221 |
| `params.ParamPlanner.__init__` | 0.005 | 0.00% | 221 → 221 | — |
| `params.ParamPlanner.stage_qp_plaintexts` | 47.667 | 7.44% | 221 → 213 | 294 |
| `c2s.cse_boundary.enter` | 0.142 | 0.02% | 213 → 218 | 217 |
| `simplify.simplify_rns` | 352.630 | 55.07% | 218 → 3,971 | 3,971 |
| `c2s.cse_boundary.exit` | 0.755 | 0.12% | 3,971 → 3,971 | 3,971 |
| `simplify.cancel_inverse_pairs` | 0.590 | 0.09% | 3,971 → 3,971 | 3,971 |
| `simplify.materialize_passthrough` | 0.003 | 0.00% | 3,971 → 3,971 | — |
| `simplify.contract_multiply_add_rns` | 2.948 | 0.46% | 3,971 → 3,971 | 3,971 |
| `ntt_crt.outline_ntt_crt` | 3.462 | 0.54% | 3,971 → 3,977 | 3,977 |
| `mac.outline_mac_trees` | 4.805 | 0.75% | 3,977 → 3,977 | 3,977 |
| `PM:hefra-flow-fuse-pointwise` | 0.238 | 0.04% | 3,977 → 3,977 | 3,977 |
| `stream.to_stream` | 25.590 | 4.00% | 3,977 → 4,111 | 4,117 |
| `hal.to_hal` | 9.757 | 1.52% | 4,111 → 4,163 | 4,163 |
| `_cuda_bundle` | 175.212 | 27.36% | 4,163 → 4,282 | 4,329 |
| `params.ParamPlanner.publish` | 0.402 | 0.06% | 4,282 → 4,282 | 4,282 |
| 余项（含入口编排、未单列的调用及释放） | 0.548 | 0.09% | — | — |

**系数编码。** `simplify_rns` 的 352.630 s 中，`_fold_zeros` 350.959 s，实际 `7,474` 次 `_CoeffEncoder.__call__` 共 331.949 s（含内部原生 CPU 调用）；两遍原生 canonicalize/cse 合计 1.533 s。`_constant` 全程访问 14,948 次，不能当成同样多次编码。`_encodes` 在参数使用分析完成时有 7,474 条。A2 没有应用层 `encode_ckks`，系数调用为零。当前 Stage 2 没有独立的 `ParamPlanner._encode`，备用 `encode_constant` 也未执行。

**QP、slab 与落盘。** 表中 SHA 与 fsync 是所在行的子集，`put` 包含自身的哈希和同步；按 `inc s` 比较阶段，不能横向相加。

| 参数阶段 | inc s | self s | 大块 SHA s | fsync 次 / s | `ContentStore.put` inc s |
|---|---:|---:|---:|---:|---:|
| A2 `stage_qp_plaintexts` | 46.669 | 1.326 | 24.162 | 158 / 16.969 | 26.311 |
| A2 `finalize_cuda` | 53.904 | 6.311 | 26.287 | 49 / 17.956 | 27.639 |
| A2 `publish` | 0.483 | 0.441 | 0.000 | 1 / 0.035 | 0.000 |
| B2 `stage_qp_plaintexts` | 47.667 | 1.321 | 24.881 | 158 / 17.237 | 26.771 |
| B2 `finalize_cuda` | 123.242 | 15.322 | 59.936 | 108 / 41.696 | 65.080 |
| B2 `publish` | 0.402 | 0.350 | 0.000 | 1 / 0.031 | 0.000 |

- `stage_qp_plaintexts` 真实消费 158 份经验证的 QP 数据，B2 的 `consume_qp_plaintexts` 活动时间为 19.575 s。这里不是仅查目录。
- B2 `finalize_cuda` 内系数编码 **0 次**；`_verified_bytes` 24.355 s，直接 slab SHA 18.455 s，临时 `put` 65.080 s。剩余 self 15.322 s 含切片、分组、`bytearray → bytes`、表更新和释放，并非纯 memcpy。全路径哈希还包括逐项复核及 spool 流式再哈希。
- `params.publish()` 在同一文件系统上实际调用 `os.link` 108 次，另同步 manifest。大头已在先前的 `stage_qp_plaintexts` 和 `finalize_cuda` 发生，不能把“发布与 plan-only 的历史差值”全部归给它。

**逻辑 vs 物理。** `to_stream` 下直接 `pack` 0.4498 s；`_Planner.flow` 另有 0.0087 s 局部 pack。表中 `_native_schedule.pack` 列所有上下文。`MLIR.SymbolTable.construct` 仅计逻辑 Stream/HAL 两模块的原生构造，未计 `__getitem__`。`_sites` 和 `_resident_pt_views` 只计生成器实际运行的 `next()` 区间，不含 yield 后调用方工作。

| 入口 | to_stream 遍历 / 槽与 pack / 发射验证 s | schedule 建 DAG / 排序与边 / 合批 s | 写完 bundle 至返回 s |
|---|---:|---:|---:|
| A2 | 6.025 / 0.008 / 0.252 | 0.031 / 0.003 / 0.007 | 0.014 |
| B2 | 18.798 / 0.490 / 6.302 | 1.118 / 0.295 / 0.794 | 0.340 |

- 切点为 `slot_schedule` 入口、逻辑 `pack` 返回；调度切点为 `_order` 入口、`_prefetch` 返回。批处理窗口含计数、编号与函数尾。`_minimal_waits` **两例均为 0 次**：单卡无传输切点，`_transfer_edges` 提前返回；不是漏测。B2 为 109,425 个 DAG task、1 个 dispatch batch，峰值 1 个活跃物理 fence；`bind / consume / signal` 共 0.069 ms。
- 物理 Stream/HAL 和链接扣除嵌套的调度后为 **10.977 s**，即 `scheduled_stream − schedule + lower_schedule + _link_async_schedule`；这里包含 verifier，与 §1 排除原生校验后的 C2 池口径不同。`_execute` 6.242 s，`_command_buffer` 3.469 s。`_hds.encode_static` 会拉取惰性的记录编码器，inclusive 已含记录生成。

| 入口 | 逻辑 dispatch | rank 展开后、PT view 前 | HDS 初始化 + 推理 | v4 字典记录 | HDS 字节 | slab + EVK |
|---|---:|---:|---:|---:|---:|---:|
| A2 | 1,926 | 3,731 | 1,406 + 3,374 | 3,746 | 1,062,236 | 49 + 42 |
| B2 | 50,389 | 112,468 | 1,695 + 109,425 | 23,310 | 7,425,791 | 108 + 225 |

B2 共 **111,120** 个物理站点，初始化不属于推理。写入 PT `6,712,197,120` B，EVK 仅声明 `7,143,948,288` B。默认 7 项策略均实测解析为 `auto`。A/B 各自冷编译静态 CUBIN，nvcc、ptxas 各一次；没有 NVPTX pointwise 后端，原生 `hefra-flow-fuse-pointwise` 变换仍实际运行。

### Stage 2 self 排名

**B2 · 整网 Top 20**

| # | 函数 | self s | 占比 | inclusive s | 调用 | HWM MiB |
|--:|---|---:|---:|---:|---:|---:|
| 1 | `params._CoeffEncoder.__call__` | 331.949 | 51.84% | 331.949 | 7,474 | 3,963.2 |
| 2 | `SHA256.init_data` | 74.104 | 11.57% | 74.104 | 23,287 | 4,325.9 |
| 3 | `os.fsync` | 59.005 | 9.21% | 59.005 | 268 | 4,325.9 |
| 4 | `SHA256.update` | 32.495 | 5.07% | 32.495 | 13,192 | 4,325.9 |
| 5 | `params.ParamPlanner.finalize_cuda` | 15.322 | 2.39% | 123.242 | 1 | 4,325.9 |
| 6 | `stream.to_stream` | 10.530 | 1.64% | 25.590 | 1 | 4,113.9 |
| 7 | `cuda_kernels._Planner.logical_ports` | 7.490 | 1.17% | 7.490 | 50,389 | 4,325.9 |
| 8 | `mlir._op` | 7.171 | 1.12% | 7.171 | 631,796 | 4,325.9 |
| 9 | `hal.to_hal` | 6.823 | 1.07% | 9.757 | 1 | 4,162.7 |
| 10 | `cache._stream_digest` | 6.744 | 1.05% | 32.655 | 267 | 4,325.9 |
| 11 | `artifact._scan` | 5.195 | 0.81% | 12.189 | 1 | 573.9 |
| 12 | `vm._resolve` | 4.727 | 0.74% | 7.335 | 1 | 4,163.1 |
| 13 | `tool.nvcc.compile` | 4.648 | 0.73% | 4.648 | 1 | 4,325.9 |
| 14 | `async_hal._command_buffer` | 3.469 | 0.54% | 3.469 | 1 | 4,325.9 |
| 15 | `artifact._verify_bootstrap` | 3.454 | 0.54% | 5.533 | 1 | 573.9 |
| 16 | `async_stream._execute` | 3.191 | 0.50% | 6.242 | 1 | 4,325.9 |
| 17 | `pathlib.Path.read_bytes` | 2.809 | 0.44% | 2.809 | 7,652 | 4,325.9 |
| 18 | `cuda_kernels._Planner.primitive` | 2.804 | 0.44% | 6.051 | 38,483 | 4,325.9 |
| 19 | `MLIR.Operation.verify` | 2.689 | 0.42% | 2.689 | 15 | 4,325.9 |
| 20 | `geometry.read_launch_geometry` | 2.516 | 0.39% | 2.516 | 59,555 | 4,160.1 |

**A2 · 单刷新 Top 10**

| # | 函数 | self s | 占比 | inclusive s | 调用 | HWM MiB |
|--:|---|---:|---:|---:|---:|---:|
| 1 | `os.fsync` | 34.998 | 29.75% | 34.998 | 209 | 243.6 |
| 2 | `SHA256.init_data` | 33.884 | 28.81% | 33.884 | 786 | 243.6 |
| 3 | `SHA256.update` | 21.533 | 18.31% | 21.533 | 9,447 | 243.6 |
| 4 | `params.ParamPlanner.finalize_cuda` | 6.311 | 5.37% | 53.904 | 1 | 243.6 |
| 5 | `tool.nvcc.compile` | 4.654 | 3.96% | 4.654 | 1 | 243.6 |
| 6 | `cache._stream_digest` | 3.881 | 3.30% | 18.787 | 208 | 243.6 |
| 7 | `pathlib.Path.read_bytes` | 2.102 | 1.79% | 2.102 | 176 | 243.6 |
| 8 | `tool.ptxas.compile` | 1.992 | 1.69% | 1.992 | 1 | 243.6 |
| 9 | `params.ParamPlanner.stage_qp_plaintexts` | 1.326 | 1.13% | 46.669 | 1 | 143.8 |
| 10 | `params._NarrowPT.read` | 1.160 | 0.99% | 7.786 | 398 | 243.6 |

### Stage 2 指定探针全景

| 函数（含嵌套，不可跨行相加） | A 调用 | A inc / self s | B 调用 | B inc / self s |
|---|---:|---:|---:|---:|
| `planned.verify_stage1_artifact` | 1 | 0.708 / 0.000 | 1 | 14.166 / 0.000 |
| `artifact._scan` | 1 | 0.598 / 0.161 | 1 | 12.189 / 5.195 |
| `keyswitch_verify.verify_keyswitches` | 1 | 0.028 / 0.017 | 1 | 0.828 / 0.524 |
| `c2s.expand_c2s` | 1 | 0.043 / 0.007 | 1 | 1.081 / 0.205 |
| `c2s._clone` | 3 | 0.032 / 0.023 | 54 | 0.715 / 0.502 |
| `c2s.cse_boundary.enter` | 1 | 0.008 / 0.008 | 1 | 0.142 / 0.142 |
| `c2s.cse_boundary.exit` | 1 | 0.038 / 0.038 | 1 | 0.755 / 0.755 |
| `params.ParamPlanner.__init__` | 1 | 0.000 / 0.000 | 1 | 0.005 / 0.005 |
| `params.ParamPlanner.stage_qp_plaintexts` | 1 | 46.669 / 1.326 | 1 | 47.667 / 1.321 |
| `simplify.simplify_rns` | 1 | 0.093 / 0.001 | 1 | 352.630 / 0.002 |
| `simplify._fold_zeros` | 1 | 0.023 / 0.023 | 1 | 350.959 / 0.951 |
| `params.ParamPlanner.encodes_zero` | 0 | 0.000 / 0.000 | 7,474 | 350.008 / 0.087 |
| `params.ParamPlanner._constant` | 0 | 0.000 / 0.000 | 14,948 | 350.828 / 1.072 |
| `params._CoeffEncoder.__call__` | 0 | 0.000 / 0.000 | 7,474 | 331.949 / 331.949 |
| `encode_constant` | 0 | 0.000 / 0.000 | 0 | 0.000 / 0.000 |
| `simplify.cancel_inverse_pairs` | 1 | 0.031 / 0.019 | 1 | 0.590 / 0.356 |
| `simplify.materialize_passthrough` | 1 | 0.000 / 0.000 | 1 | 0.003 / 0.003 |
| `simplify.contract_multiply_add_rns` | 1 | 0.086 / 0.039 | 1 | 2.948 / 1.284 |
| `ntt_crt.outline_ntt_crt` | 1 | 0.142 / 0.014 | 1 | 3.462 / 0.372 |
| `mac.outline_mac_trees` | 1 | 0.160 / 0.019 | 1 | 4.805 / 0.641 |
| `PM:hefra-flow-fuse-pointwise` | 1 | 0.009 / 0.009 | 1 | 0.238 / 0.238 |
| `stream.to_stream` | 1 | 6.284 / 0.394 | 1 | 25.590 / 10.530 |
| `stream._sites` | 1 | 0.011 / 0.011 | 1 | 0.387 / 0.387 |
| `schedule.pack` | 37 | 0.006 / 0.006 | 986 | 0.459 / 0.459 |
| `MLIR.SymbolTable.construct` | 1,033 | 0.018 / 0.018 | 12,162 | 0.795 / 0.795 |
| `params.ParamPlanner.external` | 415 | 5.574 / 0.065 | 4,001 | 6.336 / 0.634 |
| `hal.to_hal` | 1 | 0.407 / 0.280 | 1 | 9.757 / 6.823 |
| `_cuda_bundle` | 1 | 62.417 / 0.016 | 1 | 175.212 / 0.226 |
| `vm._resolve` | 1 | 0.313 / 0.189 | 1 | 7.335 / 4.727 |
| `multigpu.parameter_uses` | 1 | 0.016 / 0.008 | 1 | 0.227 / 0.206 |
| `multigpu.bind_parameters` | 1 | 53.911 / 0.007 | 1 | 123.325 / 0.083 |
| `params.ParamPlanner.finalize_cuda` | 1 | 53.904 / 6.311 | 1 | 123.242 / 15.322 |
| `params._verified_bytes` | 357 | 12.298 / 0.658 | 7,831 | 24.355 / 0.759 |
| `params._NarrowPT.read` | 398 | 7.786 / 1.160 | 398 | 7.650 / 1.068 |
| `multigpu.plan_rank_sites` | 1 | 0.909 / 0.010 | 1 | 23.097 / 0.682 |
| `cuda_kernels.plan_cuda_sites` | 1 | 0.898 / 0.032 | 1 | 22.415 / 0.802 |
| `cuda_kernels._Planner.site` | 1,926 | 0.863 / 0.045 | 50,389 | 21.534 / 1.116 |
| `cuda_kernels._Planner.flow` | 272 | 0.209 / 0.052 | 9,166 | 6.623 / 1.808 |
| `cuda_kernels._Planner.primitive` | 1,552 | 0.291 / 0.126 | 38,483 | 6.051 / 2.804 |
| `cuda_kernels._Planner._append_launch` | 5,137 | 0.090 / 0.090 | 114,163 | 1.687 / 1.687 |
| `async_schedule.schedule` | 1 | 0.042 / 0.034 | 1 | 2.207 / 1.716 |
| `async_schedule._order` | 1 | 0.000 / 0.000 | 1 | 0.016 / 0.016 |
| `_minimal_waits` | 0 | 0.000 / 0.000 | 0 | 0.000 / 0.000 |
| `async_schedule._prefetch` | 1 | 0.003 / 0.003 | 1 | 0.279 / 0.279 |
| `async_stream.scheduled_stream` | 1 | 0.275 / 0.003 | 1 | 8.883 / 0.013 |
| `async_stream._execute` | 1 | 0.213 / 0.096 | 1 | 6.242 / 3.191 |
| `async_hal.lower_schedule` | 1 | 0.164 / 0.000 | 1 | 4.124 / 0.000 |
| `async_hal._command_buffer` | 1 | 0.118 / 0.118 | 1 | 3.469 / 3.469 |
| `async_hal._Fences.signal` | 1 | 0.000 / 0.000 | 1 | 0.000 / 0.000 |
| `_link_async_schedule` | 1 | 0.006 / 0.006 | 1 | 0.177 / 0.177 |
| `vm.build_vm` | 1 | 0.011 / 0.008 | 1 | 0.033 / 0.022 |
| `emit.emit_cuda_bundle` | 1 | 0.090 / 0.002 | 1 | 1.008 / 0.003 |
| `emit._cuda_tables` | 1 | 0.052 / 0.003 | 1 | 0.887 / 0.067 |
| `stage2._hds.encode_static` | 1 | 0.049 / 0.049 | 1 | 0.821 / 0.821 |
| `_native.ffi.serialize_sections` | 1 | 0.021 / 0.021 | 1 | 0.080 / 0.080 |
| `_static_cuda` | 1 | 6.707 / 0.005 | 1 | 6.730 / 0.006 |
| `tool.nvcc.compile` | 1 | 4.654 / 4.654 | 1 | 4.648 / 4.648 |
| `tool.ptxas.compile` | 1 | 1.992 / 1.992 | 1 | 2.014 / 2.014 |
| `params.ParamPlanner.publish` | 1 | 0.483 / 0.441 | 1 | 0.402 / 0.350 |

`_native_async_schedule.schedule` 是本版的异步调度器。`0 / 0` 且调用数为 0 表示注册但未执行；有调用且显示 0.000 只表示短于展示精度。原始数据见 JSON。

## 4. 内存火焰与复核方法

| 进程 | 最大观测 / 入口结束 VmHWM MiB | 采样 RSS 最大值及位置 | 结束 RSS MiB | 最大样本所在调用栈（末三层） |
|---|---:|---:|---:|---|
| A1 | 420.7 / 420.4 | 420.7 @ 43.75s | 197.9 | `c2s.bind_qp` → `cache.ContentStore.put` → `cache._stream_digest` |
| A2 | 246.2 / 243.6 | 246.2 @ 102.20s | 124.4 | `multigpu.bind_parameters` → `params.ParamPlanner.finalize_cuda` → `SHA256.init_data` |
| B1 | 5,518.0 / 5,518.0 | 5,499.4 @ 715.01s | 4,942.5 | `artifact._scan` → `artifact._verify_bootstrap` → `cache.canonical_json` |
| B2 | 4,328.9 / 4,325.9 | 4,328.9 @ 520.85s | 4,194.8 | `multigpu.bind_parameters` → `params.ParamPlanner.finalize_cuda` → `SHA256.init_data` |

B1 的主要阶跃在 trace（约 56 → 2,055 MiB）和 `_select_plan`（约 2,059 → 5,090 MiB）；最高采样点已到序列化后重开，而不是离线编码。B2 的 `simplify_rns` 从约 218 MiB 增至 3,971 MiB，采样峰值出现在 `finalize_cuda` 内的哈希调用；`7,474 × 65,536 × 8` 是按条目推算的 i64 系数逻辑大小（3,737.0 MiB），不是断言这些引用都独占物理内存。

`VmHWM` 是主编译进程自启动以来的高水位，不是函数私有分配量，也不能相加。独立采样进程每约 50 ms 读 `/proc/<pid>/status`，用共享节点号关联调用栈；原生调用阻塞 Python 时仍采样。短函数可能没有样本。Linux RSS 计数有小幅波动，因此同时保留测量中最高读数、入口返回读数与 GNU time 的独立记录。没有将 nvcc/ptxas 子进程峰值或页缓存加进编译器 RSS。采样峰值的函数只能说明当时正在做什么，不证明内存归它所有。

### 如何读 `p0_profile_report.json`

- `workloads.{A,B}.{stage1,stage2}.functions` 按 self 排名，含 `inclusive_s / self_s / calls / vmhwm_mib / inclusive_pct / self_pct`；百分比分母为该入口总墙钟。Stage 1 另给 `compile_only_functions` 和 `explicit_reload_functions`，各自按本段归一。`registered_not_called` 单独保留零调用。
- `call_tree` 的 `id → parent` 复原每条调用路径；0 是入口之外的少量驱动开销。每个节点的 self 是本身减直接已计时子调用，包含未包装代码、等待、对象析构和部分探针开销。四个入口均核验 `Σ self + 入口余量 = 入口墙钟`（ns 整数闭合），**不是所有 C++ 内部函数都被展开**。
- `rss_timeline` 每行 `[相对 ms, node_id, RSS KiB, HWM KiB, RssAnon KiB, RssFile KiB]`；按节点聚合或沿父链还原内存火焰。`major_intervals`、`phase_windows`、`hot_contexts` 给出调用边界、分窗和热点的上下文归属；`scope_self_s` 不重叠，`priority_model` 记录估算口径。具体源码定位见 `function_sources`。
- `perf_counter_ns()` 单调墙钟，独立 driver 在导入后包装函数及已绑定别名；单独计原生 Pass、bytecode、工具、`os.fsync` 和模块局部 SHA-256 大块输入（≥2,048 B）。其他哈希别名、小输入、finalize 与内部原生哈希留在父 self。每个目标只跑一遍，未扣插桩。测后空调用包装相对直接调用的中位增量为 4.19 μs，按计时间隔数线性折算量级：A1 35,724 / 0.15 s；B1 955,125 / 4.00 s；A2 94,344 / 0.40 s；B2 2,191,663 / 9.18 s。这不是误差上限，不能据此修正绝对秒数。

### 实验边界

本轮固定使用任务指定的 `c7c2c0b`。测量期间本地 `main` 另行前进到 `7581801`（F0/F2）；未将它同步到远端或混入本次结果。结束后复核远端 539 项及 `python-core/` 清单均未变，本地相对当时 HEAD 无跟踪文件改动。已删除并确认 `188Server:/tmp/hefra-p0-profile-5etO` 不存在，未访问 `~/hefra-eval-cache/q43_block_v1/`。

- `188Server:~/hefra-remote-compiler/` 无 Git 元数据。按本地 Git 对象核验远端 `e8bf194` 全部 539 个跟踪文件；`c7c2c0b` 仅变动四个文档/归档文件。远端 `python-core/` 与 `c7c2c0b` 的 107 项清单和内容完全相同，清单 SHA-256 `4fb1d9f5990e1ac3448264dc7a2be4470af7e5a1cd143f9b096f7161c5efe25b`。既有 `default` 原生 profile，A 选 ckks_bootstrap，B 选 resnet20_native；`.venv/bin/python` 3.12.13、NVCC 12.2.140、ptxas 12.9.86、ext4。脚本、构建 DSO、目标与工具摘要在 JSON。
- 顺序 A1 → B1 → A2 → B2，分进程，无编译窗口重叠。A 用 `q43_6f2._stage1(root,'D3')`，Stage 2 静态策略、8 GiB、auto；B 用 `full.compile_graph(root,d3=True)`，`encode_route='coeff'`、16 GiB。均为 `targets/1x_a800_pcie.toml`、u32、async、slab、resident、`stage2_fusions=None`、真实参数发布。不含导入、供钥、报告解析、GPU 或 CPU Golden。
- 源码 `python-core/stage2/native.py::compile_stage2` 和 `_native_params.py::ParamPlanner.external/finalize_cuda` 仅要求按名提供 64 个小写十六进制字符（256 bit）的 ID，尺寸由验证过的 compact 布局推导，不打开 EVK 文件。两例使用 `SHA256(UTF8("hefra:P0:placeholder:17:" + key_name))`；17 仅为占位目录的种子标签，编译 API 没有 seed 参数。未生成 EVK 或样本，**不是可部署的真实 seed-17 密钥包**，不可把 bundle SHA 当作真实供钥产物的 SHA。
- B1 `.s1` 根 `37dd63a9c67d6ea235c84561df2fbed5a367c9c52074a97060f5d4417cbc84ca` 与 Phase 3 归档 `benchmarks/resnet20_native/b467-phase3-results.md` 相同，A/B 在 Stage 2 均重开并核对本次根。A 推理 3,374 站，B 的 HDS 数量、字典规模、表长和挂载数量与归档相符。`numerical_status=Unknown` 未改变，以上是编译路径复核，不是数值验收。

计时结束后另用只读 `inspect_bundle` 复核两个 HFR0 的目录和各节 SHA-256、SM80 与 HDS 规模；逐个回读并核对 A 的 49 个和 B 的 108 个非 EVK slab 的长度与 SHA-256。见 JSON `stage2.postflight_integrity`。这部分耗时不计入编译。
