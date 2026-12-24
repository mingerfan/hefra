# P2A：`hefra` 多密文直出、HVM1 扩容与常驻会话单卡 A800 实测规格

- **日期**：2026-12-13
- **所在仓库与分支**：`/Users/lhohy/Projects/hefra` · `dsl`（已合入 `origin/main` `11d6647`，基线提交 `561ee35`）
- **前置基线**：`P1B`（单卡 A800 `128-bit-ternary` 16/16 通过，但受旧 HVM1 限制被迫 6 路拆片，`Linear768` 合计 `1,356.84 ms`、`Res+LN2` 合计 `736.17 ms`）
- **核心目标**：基于 `hefra` `11d6647` 新落地的多密文返回（G2）、262,144 指令 HVM1 扩容（G7）与物理/逻辑参数解耦（G8），升级 `frontends/arranger/hefra_arranger_bridge`，消除 6 路拆片重复计算，实测全尺寸 BERT-base `Linear768`、`Res+LN2`（含 `gap=128` 6 输出与 `gap=256` 3 输出）与超过旧 8,192 上限的完整 `FFN1024`（`12,670` 源算子）在单卡 A800 上的正式 `128-bit-ternary` 吞吐与精度，并对比 `single`（u64）与 `dual`（u32）双目录及常驻会话稳态耗时。

---

## 1. 范围与白名单

### 1.1 允许修改或新增的文件（仅限 `/Users/lhohy/Projects/hefra/frontends/arranger/`）

| 类别 | 路径（相对 `/Users/lhohy/Projects/hefra`） | 用途 |
| --- | --- | --- |
| 桥接导出器 | `frontends/arranger/hefra_arranger_bridge/exporter.py` | 放行多输出与 `>8,192` 算子导出，保留旧 `hvm1_checks` 兼容并新增 `hvm1_limits` |
| 桥接执行器 | `frontends/arranger/hefra_arranger_bridge/runner.py` | CPU/CUDA 原生多输出支持、`execution_ns`/`end_to_end_ns` 双口径、`persistent` 常驻会话稳态计时 |
| 新增导出脚本 | `frontends/arranger/scripts/export_p2a_multi_output_bert_l0.py` | 生成并校验 P2A 五组全尺寸多输出 BERT-base L0 夹具 |
| 新增定向测试 | `frontends/arranger/tests/test_p2a_multi_output_and_hvm1.py` | Mac Tier 0 定向测试 T1–T5 |
| 结果与说明 | `frontends/arranger/results/p2a_a800/*.json`、`frontends/arranger/README.md` | A800 实测 JSON 证据与进度记录（不含大体积 `.hefra` / `.f64` / `params`） |

### 1.2 严格禁止项

- 零改动上游 `hefra` 编译器、运行时与测试源码（`src/`、`runtime/`、`python-core/`、`include/`、`benchmarks/`、`tests/`）；Linux 站点兼容头（如 `glibc217_compat.h`、`EM_CUDA=190`、`SHF_COMPRESSED=0x800`）仅通过仓库外 CMake 构建参数传入。
- 零改动 `/Users/lhohy/Projects/Poseidon` 仓库任何文件；零改动既有 `tests/test_p1_*.py` 与 `tests/test_p1b_cuda_driver_and_exports.py`。
- 严禁放宽原逐槽 CKKS 容差（`1e-5 + 1e-4 * |ref|`）或数学容差（`1e-12 + 1e-12 * |ref|`）；严禁关闭 `128-bit-ternary` 安全配置，严禁使用 `test-only-ternary` 替代正式验收。
- 严禁执行 `git commit`、`git push` 或创建 PR；严禁在日志或文件中打印 SSH 私钥或 `.env`。

---

## 2. 技术实现规格

### 2.1 `exporter.py`：兼容多输出与扩容 HVM1

1. 保持既有 `hvm1_checks` 三键（`single_output`、`args_within_64`、`ops_within_8192`）完全不变以兼容 P1/P1B 既有单测，仅作信息记录，绝不因 `single_output=False` 或 `ops_within_8192=False` 抛错。
2. 在每个 `fn_records` 条目新增 `"hvm1_limits"` 字典：
   ```python
   "hvm1_limits": {
       "multi_output": len(fn.output_indices) > 1,
       "args_within_64": len(fn.input_indices) <= 64,
       "outputs_within_64": len(fn.output_indices) <= 64,
       "source_ops": len(fn.ops),
       "legacy_ops_within_8192": len(fn.ops) <= 8192,
   }
   ```
3. 校验多输出导出生成的 `.py` 模块语法与 `hefra/docs/handoffs/arranger-compat.md` 契约一致：`return (v_a, v_b, ...)`（`len > 1`）或 `return v_a`（`len == 1`）。

### 2.2 `runner.py`：原生多输出、双计时口径与常驻会话

1. **多输出支持（`run_exported_stage2_cpu` 与 `run_exported_stage2_cuda`）**：
   - 移除 `len(fn_rec["output_indices"]) != 1` 拦截。
   - 按 `out_ports = artifact.manifest["interface"]["outputs"]` 顺序计算 `out_words_list = [N * p["ncomp"] * len(p["basis"]) for p in out_ports]`。单输出传整数（保持旧单测兼容），多输出传 `tuple(out_words_list)`。
   - `run_cpu_bundle` 与 `run_cuda_bundle` 均使用官方内置 `CPU_BUILTINS` / `CUDA_ASYNC_BUILTINS`（均已内置 `hal.download_results`）。
   - 解析返回值：当 `len(out_ports) == 1` 时包装为 `(words,)`，当 `len(out_ports) > 1` 时直接使用返回的 `tuple[list[int], ...]`；按 `zip(fn_rec["output_indices"], out_ports, result_vectors, strict=True)` 逐端口独立解密、核对原逐槽 CKKS 容差（`1e-5 + 1e-4 * |ref|`），汇总每个函数的 `max_abs_err`、`max_imag`、`rel_l2_err`、`original_ckks_tol_pass`（全部输出端口均通过才为 `True`）及逐输出明细 `per_output`。
2. **双计时口径与常驻会话（`session_mode`）**：
   - `run_exported_stage2_cuda` 新增可选参数 `session_mode: str = "reopen"`（支持 `"reopen"` 与 `"persistent"`；无效值抛 `ValueError`）。
   - 为保持 `test_p1b_cuda_driver_and_exports.py::test_t2_cuda_platform_guard_and_cli` 签名完全兼容，`runner.main()` 新增可选参数 `--session-mode`（默认 `None`），仅当显式传入 `--session-mode` 时才向 `run_exported_stage2_cuda` 传入 `session_mode=...`。
   - **`"reopen"` 模式**（每次迭代调用 `run_cuda_bundle`，与 P1B 同口径）：记录每轮 `exec_ms = info.execution_ns / 1e6` 与 `end_to_end_ms = info.end_to_end_ns / 1e6`（`exec_ms_runs` / `exec_ms_median` 保留 `end_to_end_ms` 口径以与 P1B 兼容，同时单列 `steady_exec_ms_runs` / `steady_exec_ms_median` 与 `steady_end_to_end_ms_runs` / `steady_end_to_end_ms_median`）。
   - **`"persistent"` 模式**（单次打开 CUDA Session 连续执行 `warmup + runs` 次，测量稳态无重建开销）：
     - 复用 `hefra.stage2._native_runtime` 的 `_options`、`_library`、`_attach_mounts`、`_session`、`_inspect`、`_check_reservations`、`hefra_vm_alloc_host_view`、`hefra_session_invoke`、`_read_result`、`hefra_vm_ref_release`、`hefra_session_close`；
     - 打开 Session 后校验预约显存（`_check_reservations`），循环 `warmup + runs` 次：每次调用前读取 `before = _inspect(lib, session)`，执行 `hefra_session_invoke` 并回收所有输入/输出 `HOST_VIEW` 引用，调用后读取 `after = _inspect(lib, session)`；
     - 丢弃前 `warmup` 次预热，对后 `runs` 次记录增量 `delta_exec_ms = (after.execution_ns - before.execution_ns) / 1e6`、`delta_e2e_ms = (after.end_to_end_ns - before.end_to_end_ns) / 1e6` 与 `delta_h2d_bytes = after.h2d_bytes - before.h2d_bytes`、`delta_d2h_bytes = after.d2h_bytes - before.d2h_bytes`；
     - 最后调用 `hefra_session_close` 并强制校验 `live_allocations == 0`、`current_vram_bytes == 0`、`validation_bytes_read == 0`。

### 2.3 五组 P2A 确定性导出夹具（`export_p2a_multi_output_bert_l0.py`）

全部夹具使用 `SLOTS = 32768`（`N = 65536`）、`single_output_split=False`（单函数原生多输出）、固定随机种子确定性生成，并在 Mac Tier 0 上经 `MockBackend`、`sim_hefra` 与独立 NumPy 参考逐槽及解包整张量验证（误差 `<= 1e-12`）：

| 臂编号 | 导出目录名 | 布局与维度 | 输入 / 输出密文 | 源算子数 | 常量数 | 旋转键 | 乘法深度 | 预期核心价值 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Arm 1** | `bert_base_l0_linear768_multiout` | `multi_feature(gap=128)`，复用 P1B Arm 3 同种子 `2701` 权重与输入 | 6 / 6 | **9,348**（`>8,192`） | 4,614 | 22 | 1 | 与 P1B 6 路拆片（`1,356.84 ms`）同权重直比 |
| **Arm 2** | `bert_base_l0_res_ln2_multiout` | `multi_feature(gap=128)`，复用 P1B Arm 4 同种子 `2702` 权重与输入 | 12 / 6 | **122**（较 P1B 降 **5.02×**） | 22 | 7 | 8 | 消除 6× 重复均值/方差/Remez-15，直比 P1B（`736.17 ms`）与 R27a（`253.62 ms`） |
| **Arm 3A** | `bert_base_l0_linear768_dense3` | `multi_feature(gap=256)`，复用同种子 `2701` 权重与输入 | 3 / 3 | **4,698** | 2,307 | 30 | 1 | 对齐 Poseidon R27a/R29b 3 密文紧凑打包，算子与常量减半 |
| **Arm 3B** | `bert_base_l0_res_ln2_dense3` | `multi_feature(gap=256)`，复用同种子 `2702` 权重与输入 | 6 / 3 | **102** | 21 | 8 | 8 | 对齐 Poseidon R27a/R29b 3 密文紧凑打包 |
| **Arm 4** | `bert_base_l0_ffn1024_deg15_dense3` | `multi_feature(gap=256)`，`768->1024->768`，`Chebyshev GELU deg=15, domain=(-12, 12)`，种子 `2703`（输入均匀 `[-0.8, 0.8]`，`w1/w2` 标准差 `0.02`，保证激活严格落入 `[-12, 12]`） | 3 / 3 | **12,670**（`>8,192`） | 6,163 | 30 | 8 | 首次在 `hefra` 单 `.hefra` 包中编译执行全宽 `FFN1024`（`128-bit-ternary`、0-Boot） |

---

## 3. 四级 GPU 调度策略与远端执行步骤

### 3.1 四级 GPU 队列选择规则（按序检查，命中即上）

执行前通过 `scontrol show node` 实查各节点 `CfgTRES` 与 `AllocTRES` 中 `gres/gpu` 差值（切勿仅看 `MIXED` 状态，须确认空闲 GPU `>= 1`）：

1. **优先级 1**：西南一区独占队列 `dzeshell` · `dzagexclu12`（`gpu9`）有空闲卡 → 立即申请 `-p dzagexclu12 --gres=gpu:1 -c 8`；
2. **优先级 2**：西南一区共享队列 `dzeshell` · `dzagnormal` 有空闲卡 → 立即申请 `-p dzagnormal --gres=gpu:1 -c 8`；
3. **优先级 3**：华东四区共享队列 `qdeshell` · `qdagnormal` 有空闲卡（注：若 `qdeshell` 尚未构建 `hefra` LLVM/MLIR 工具链，则先确认西南一区是否需重编；仅当目标节点已有或可快速构建独立 Runtime 时使用，禁止把大体积构建挤爆 25G `/work` 配额）；
4. **优先级 4**：三者均无空闲卡 → 排 **西南一区独占队列 `dzeshell` · `dzagexclu12`**（`--time=01:30:00`，作业自动退出，结束后核查 `squeue` 为空）。

### 3.2 西南一区 `hefra` 增量更新与独立 CUDA Runtime 构建

`dzeshell` 的 `$HOME/hefra-tier1/hefra` 已预装 LLVM/MLIR 23.1.6 与依赖缓存：
1. 将本地 `hefra` `dsl` 分支最新代码（含 `11d6647` 与 P2A `frontends/arranger/`）同步到西南一区独立目录（或就地增量更新 `$HOME/hefra-tier1/hefra` 至 `11d6647` + 同步 `frontends/arranger/`），**不重编 LLVM/MLIR**，仅增量编译 `hefra` Python CAPI / MLIR 目标与独立 Release CUDA Runtime `libhefra_runtime.so`（继续沿用仓库外兼容参数 `glibc217_compat.h`、`EM_CUDA=190`、`SHF_COMPRESSED=0x800` 与 `nvcc-gcc12`，零改动上游源码）。
2. 在单卡 A800 作业内运行 `ctest` 或最小 CUDA 冒烟，确认新版独立 Runtime ABI v1 与 `hal.download_results` / `hefra_session_inspect_timing` 就绪。

### 3.3 实测矩阵（全部锁定 `128-bit-ternary`）

1. **G8 CPU `auto` 路线回归验证（1 例，登录节点或计算节点 CPU）**：
   - 对既有 `resnet_stage1_128bit_demo` 运行 `runner.py --mode cpu --catalog single --security-profile 128-bit-ternary --encode-route auto`（此前 P1 因 G8 冲突被迫切 `raw`），验证 `auto` 直接通过且满足原逐槽 CKKS 容差。
2. **A800 单卡多输出实测矩阵（全部 `security_profile="128-bit-ternary"`、`encode_route="auto"`、`extra_depth=1`）**：
   - **Arm 1（`linear768_multiout`, 6 输出）**：`single`（`reopen` 1+3 次与 `persistent` 1+5 次）+ `dual`（`persistent` 1+5 次）；
   - **Arm 2（`res_ln2_multiout`, 6 输出）**：`single`（`reopen` 1+3 次与 `persistent` 1+5 次）+ `dual`（`persistent` 1+5 次）；
   - **Arm 3A（`linear768_dense3`, 3 输出）**：`single`（`persistent` 1+5 次）+ `dual`（`persistent` 1+5 次）；
   - **Arm 3B（`res_ln2_dense3`, 3 输出）**：`single`（`persistent` 1+5 次）+ `dual`（`persistent` 1+5 次）；
   - **Arm 4（`ffn1024_deg15_dense3`, 3 输出, `12,670` 算子）**：`single`（`persistent` 1+5 次）+ `dual`（`persistent` 1+5 次）。
   - 注：每例均记录 `stage1_s`、`stage2_s`、`steady_exec_ms_median`、`steady_end_to_end_ms_median`、`reserved_vram_bytes`、`h2d_bytes`、`d2h_bytes`、`evk_count`、`max_abs_err`、`max_imag`、`rel_l2_err`、`original_ckks_tol_pass`、`tensor_check`、`live_allocations == 0`、`validation_bytes_read == 0`。

---

## 4. 测试与验收标准

### 4.1 Mac Tier 0 单元测试（`test_p2a_multi_output_and_hvm1.py`，T1–T5）

- **T1（导出器多输出与扩容契约）**：校验 `single_output_split=False` 导出多输出函数（含 `ops > 8192` 的合成图）不报错，正确生成 `return (v_a, v_b, ...)`，同时保留 `hvm1_checks` 与新增 `hvm1_limits` 字段。
- **T2（`runner.py` 多输出与 `persistent` CLI/契约测试）**：模拟 `run_cuda_bundle` 返回多输出 `tuple` 与双计时字段，验证逐端口解密、原逐槽容差聚合与整张量校验；验证 `--session-mode` 缺省时不破坏 P1B CLI 参数，显式传入 `--session-mode persistent` 正确路由。
- **T3（Arm 1 & Arm 2 与 P1B 权重/参考逐位等价）**：验证 `linear768_multiout`（9,348 op）与 `res_ln2_multiout`（122 op）与 P1B 同种子权重/输入一致，且 `sim_hefra` 与 `MockBackend` / NumPy 参考误差 `<= 1e-12`。
- **T4（Arm 3A & Arm 3B `gap=256` 3 密文导出与精度）**：验证 `linear768_dense3`（4,698 op）与 `res_ln2_dense3`（102 op）输入/输出为 3 密文，解包整张量误差 `<= 1e-12`。
- **T5（Arm 4 `FFN1024` `12,670` 算子导出与 GELU 范围校验）**：验证 `ffn1024_deg15_dense3` 算子数 `== 12,670`（`> 8,192`）、深度 `== 8`、所有激活严格落在 `[-12, 12]`、与 `MockBackend` 误差 `<= 1e-12`。

既有 P1/P1B 全部测试（`tests/test_p1_*.py`、`tests/test_p1b_cuda_driver_and_exports.py`）须 **10/10** 原样通过，零修改。

### 4.2 A800 验收标准与状态判定

- **`P2A_MAC_BLOCKED`**：Mac T1–T5 或既有 P1/P1B 测试任一失败（禁止启动 A800）。
- **`P2A_A800_COMPLETE`**：
  1. G8 CPU `resnet_stage1_128bit_demo` 在 `encode_route="auto"` 下通过原逐槽 CKKS 容差；
  2. A800 五组多输出臂共 **12 组配置**（全部 `128-bit-ternary`）全部编译执行成功，全部输出密文与整张量重构 **100% 通过原逐槽 CKKS 容差（`1e-5 + 1e-4 * |ref|`）**，且 `live_allocations == 0`、`validation_bytes_read == 0`；
  3. **多输出收益验证**：Arm 2（`res_ln2_multiout`, `single`, `persistent`）稳态执行耗时较 P1B 6 路拆片（`736.17 ms`）加速 `>= 3.0×`；Arm 1（`linear768_multiout`, `single`, `persistent`）较 P1B 6 路拆片（`1,356.84 ms`）显著降低；
  4. **HVM1 扩容验证**：Arm 1（`9,348` op）与 Arm 4（`FFN1024`, `12,670` op）均在单 `.hefra` 包内完成真密文执行与精度验收；
  5. 回传全部 JSON 证据至 `frontends/arranger/results/p2a_a800/`，`git -C /Users/lhohy/Projects/hefra diff --check` 通过，作业退出后 `squeue` 为空。
- **`P2A_A800_COMPLETE_PARTIAL`**：全部精度、安全（`128-bit-ternary`）与零泄漏检查通过，但性能加速目标未完全达到或个别 `dual` 配置异常。
- **`P2A_A800_BLOCKED` / `P2A_A800_FAILED`**：构建/运行中断或任一 `single` 配置原逐槽容差未过。

### 4.3 汇报要求

汇报须包含：
1. 改动文件 + Mac 定向测试（T1–T5）与既有回归（10/10）输出 + `git diff --check`；
2. 队列选择实查记录（四级优先顺序下命中的集群/队列/节点与作业号，退出后空队列核验）；
3. 核心性能与精度对照表（同表对比 **P1B 6 路拆片**、**P2A 多输出 `reopen` / `persistent` (`single` & `dual`)** 与 **Poseidon R27a** 的耗时、显存、原逐槽 CKKS 容差与正式安全准入 `128-bit-ternary` vs `NOT_MET`）；
4. G8 CPU `auto` 回归结果、与 spec 不一致之处与未完成项。
