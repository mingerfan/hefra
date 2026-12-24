# P2B：`hefra` 延迟重缩放优化、真实 BERT-base 校准多输出与代价模型回填规格

- **日期**：2026-12-13
- **所在仓库与分支**：`/Users/lhohy/Projects/hefra` · `dsl`（基线提交 `2d1206c`，已完成 `origin/main` `11d6647` 合并与 P2A 12/12 A800 `128-bit-ternary` 实测）
- **核心目标**：
  1. 将 `Poseidon` 侧经 R29a/R29b 验证的核心前端算法（17 旋转深 2 `relayout_feature_token` 换排、冻结 Chebyshev 系数透传与单割旁路）同步至 `hefra/frontends/arranger/arranger/`；
  2. 利用 `hefra` Stage 1 `_native_plan.py`（L577–L597）原生支持的线性归约延迟重缩放机制，在 `hefra_arranger_bridge/exporter.py` 实现零上游改动的 `lazy_rescale=True` 图级优化，将 `Linear768` 的 `2,304` 次重缩放压至 `3` 次、`FFN1024` 的 `6,144` 次重缩放压至 `7` 次，并在 A800 上做严格同权重、同输入 A/B 实测；
  3. 切换至真实预训练 BERT-base SST-2 Layer 0 权重与授权校准样本（`train[0:256]` 校准、`train[256:512]` 留出），在正式 `128-bit-ternary` 下实测 `Linear768`、`Linear768 + relayout`、`Res+LN2` 与真实 63 阶 GELU `FFN1024`（将 P2A 合成 `FFN1024` 相对精确模型的 `1.347` 近似误差压至 `< 1e-3`）；
  4. 基于 P2A 与 P2B 实测数据，新建 `hefra_arranger_bridge/cost_model.py`，为 `arranger` 提供面向 `hefra` A800 的耗时/显存/精度评估与 `(catalog, gap, lazy_rescale)` 自动选型。

---

## 1. 范围与白名单

### 1.1 允许修改或新增的文件（仅限 `/Users/lhohy/Projects/hefra/frontends/arranger/`）

| 类别 | 路径（相对 `/Users/lhohy/Projects/hefra`） | 用途 |
| --- | --- | --- |
| 同步前端算法（4 个） | `frontends/arranger/arranger/kernels/transformer.py`、`frontends/arranger/arranger/transformer_lower.py`、`frontends/arranger/arranger/lower.py`、`frontends/arranger/arranger/stage_plan.py` | 同步 `Poseidon` `lhy-agent-dsl` 的 R29a/R29b 算法改进（保持 `paths.py` 与 `hefra_bridge.py` 原样） |
| 桥接导出器 | `frontends/arranger/hefra_arranger_bridge/exporter.py` | 新增可选 `lazy_rescale: bool = False` 图级优化及 `manifest` 统计字段 |
| 桥接执行器 | `frontends/arranger/hefra_arranger_bridge/runner.py` | 支持 `results` 中记录 `lazy_rescale` 与精确参考 L2 指标（保持 P1/P1B/P2A 既有 CLI 与测试 100% 兼容） |
| 新增代价模型 | `frontends/arranger/hefra_arranger_bridge/cost_model.py` | 基于 P2A/P2B A800 实测参数的 `hefra` 延迟、H2D、显存与精度估算及自动选型 |
| 新增导出脚本 | `frontends/arranger/scripts/export_p2b_real_bert_l0.py` | 基于缓存真实 BERT-base SST-2 权重与授权划分生成四臂夹具 |
| 新增定向测试 | `frontends/arranger/tests/test_p2b_lazy_rescale_and_cost_model.py` | Mac Tier 0 定向测试 T1–T6 |
| 结果与说明 | `frontends/arranger/results/p2b_a800/*.json`、`frontends/arranger/README.md` | A800 实测 JSON 证据与进度记录（排除 `.hefra` / `.f64` / `params`） |

### 1.2 严格禁止项

- 零改动上游 `hefra` 编译器、运行时与测试源码（`src/`、`runtime/`、`python-core/`、`include/`、`benchmarks/`、`tests/`）。
- 零改动 `/Users/lhohy/Projects/Poseidon` 仓库任何文件；零改动既有 `tests/test_p1_*.py`、`tests/test_p1b_cuda_driver_and_exports.py` 与 `tests/test_p2a_multi_output_and_hvm1.py`。
- 严禁读取 SST-2 `validation`、CIFAR `test[0:9000]`、确认集或报告集（仅读取 `~/.cache/pt_agent_models/bert-base-sst2` 下授权的 `train[0:256]` 校准集与 `train[256:512]` 留出集，核验 `split_manifest.json` 满足 `confirm_sample_reads == 0`、`report_sample_reads == 0`）。
- 严禁放宽数学容差（`1e-12 + 1e-12 * |ref|`）或原逐槽 CKKS 容差（`1e-5 + 1e-4 * |ref|`）；A800 全部配置锁定 `security_profile="128-bit-ternary"`、`encode_route="auto"`。
- 严禁执行 `git commit`、`git push` 或创建 PR；严禁干扰任何同期并行作业（如 Poseidon R29c 作业）。

---

## 2. 技术实现规格

### 2.1 `exporter.py`：图级延迟重缩放优化（`lazy_rescale=True`）

`hefra/python-core/stage1/_native_plan.py`（L577–L597）在检测到显式 `fhe.rescale_next(root)` 时，会自动将其沿着仅含线性算子（`fhe.add`、`fhe.sub`、`fhe.neg`、`fhe.rotate`、`fhe.conjugate`）且所有消费者一致的 `mul_plain` 归约树向叶节点回溯，仅在根节点执行一次 `rescale_next`。

在 `exporter.py` 中新增图变换 `_apply_lazy_rescale(fn: ExportedFunction, output_vids: list[str]) -> tuple[ExportedFunction, dict]`，仅当 `lazy_rescale=True`（默认 `False`，保持 P1/P1B/P2A 行为逐字节一致）时生效：

1. **构建消费图与同深 `pre_rescale` 集合**：
   - 统计每个 SSA 值 `vid` 的所有消费者（含模块 `return` 列表 `output_vids`）。
   - 记录每个 SSA 值进入 `mul_plain` 前的输入深度 `in_depth`（`x_i` 为 `0`，`mul`/`square`/`mul_plain` 深度 `+1`，线性算子保持深度不变）。
   - 标记 `pre_rescale_depth[vid]`：
     - 若 `op.op == "mul_plain"`：`pre_rescale_depth[op.result] = depth[op.args[0]]`；
     - 若 `op.op in ("add", "sub", "neg", "rotate", "conjugate")` 且所有密文输入均已在 `pre_rescale_depth` 中，**且它们的 `pre_rescale_depth` 完全相同**：则 `pre_rescale_depth[op.result]` 继承该统一深度；
     - 其余算子（`mul`、`square`、`add_plain`、`sub_plain`、`bootstrap`）终止归约树。
2. **定位最大合法延迟重缩放根节点**：
   - 一个 `vid in pre_rescale_depth` 若至少有一个消费者属于非 `pre_rescale_depth` 节点（例如 `add_plain`、`sub_plain`、`mul`、`square`、`mul_plain`、`return` 或跨深度 `add`），且从该 `vid` 向上可达的同深 `mul_plain` 叶子数 `>= 2`，并且该归约子树中所有内部节点的全部消费者都位于该子树内（与 `_native_plan.py:594` 约束严格对齐），则将该 `vid` 标记为延迟重缩放根。
   - 若某 `pre_rescale_depth` 内部节点同时向子树外暴露，则禁止跨该节点向上合并，确保被延迟的每个 `mul_plain` 的全部下游消费者均经过对应的 `fhe.rescale_next`。
3. **插入 `fhe.rescale_next` 并记录统计**：
   - 对每个选定根节点 `root`，紧随其定义后插入 `HefraOp(result=f"{root}_rs", op="rescale_next", args=(root,))`，并将 `root` 的全部外部消费者（含 `output_vids`）替换为 `f"{root}_rs"`。
   - `_format_op` 新增 `rescale_next` 渲染：`f"    {op.result} = fhe.rescale_next({op.args[0]})"`。
   - `layout_manifest.json` 的每个函数条目新增 `"lazy_rescale"` 字段：`{"enabled": bool, "rescale_roots": int, "deferred_mul_plain_count": int}`（`lazy_rescale=False` 时均为 `0`）。

### 2.2 真实预训练 BERT-base L0 四臂夹具（`export_p2b_real_bert_l0.py`）

从 `/Users/lhohy/.cache/pt_agent_models/bert-base-sst2` 加载真实 Layer 0 权重与授权样本（`calibration = train[0:256]` 校准，`heldout = train[256:512]` 取既有代表样本 `p10` 生成 `inputs.npz` 与 `reference_tensor.npz`；校验 `confirm_sample_reads == 0`、`report_sample_reads == 0`），全部采用 `SLOTS = 32768`（`N = 65536`）、`multi_feature(gap=256)`（`3` 输出）、`single_output_split=False`：

| 臂编号 | 导出目录名 | 真实模型模块与关键配置 | 输入 / 输出密文 | 乘法深度 | 核验重点 |
| --- | --- | --- | ---: | ---: | --- |
| **Arm 1A / 1B** | `real_l0_q_dense3_eager` / `real_l0_q_dense3_lazy` | 真实 Layer 0 `W_Q, b_Q` + `p10` 嵌入，`lazy_rescale=False` vs `True` | 3 / 3 | 1 | A/B 实测 `2,304 -> 3` 延迟重缩放的编译与 GPU 执行提速 |
| **Arm 2** | `real_l0_q_to_token_lazy` | 真实 Layer 0 `W_Q, b_Q` + R29a 17 旋转深 2 `relayout(layout="multi_token", gap=256)`（`lazy_rescale=True`） | 3 / 3 | 3 | 首次在 `hefra` A800 `128-bit-ternary` 上验证 R29a 无损换排 |
| **Arm 3** | `real_l0_res_ln2_dense3_lazy` | 真实 Layer 0 `ffn.b2, ln2.w, ln2.b` + 校准 15 阶 Remez `rsqrt` 定义域 + `p10` 真实残差/FFN 输入（`lazy_rescale=True`） | 6 / 3 | 8 | 真实权重与校准激活下的 `Res+LN2` 精确近似 L2 与 A800 吞吐 |
| **Arm 4A / 4B** | `real_l0_ffn1024_cal_d63_eager` / `real_l0_ffn1024_cal_d63_lazy` | 真实 Layer 0 FFN 分片 0（`768->1024->768`，无输出偏置），用 `train[0:256]` 校准窄域 `[lo - 0.15*span, hi + 0.15*span]` 拟合 **63 阶 Chebyshev GELU**，`lazy_rescale=False` vs `True` | 3 / 3 | 10 | 解决 P2A `1.347` 近似误差（目标相对精确 GELU L2 `<= 1e-3`）+ A/B 实测 `6,144 -> 7` 延迟重缩放收益 |

所有夹具在 Mac Tier 0 上经 `MockBackend`、`sim_hefra` 与独立 NumPy 精确/近似参考核验：
- `sim_hefra` 与 `MockBackend` 逐槽最大绝对差 `<= 1e-12`；
- Arm 1B、Arm 4B 与对应 `eager` 版本在 `sim_hefra` 上逐槽最大绝对差 `<= 1e-12`；
- Arm 3 与 Arm 4 的冻结近似输出相对精确 PyTorch/NumPy 参考的整张量相对 L2 均 `<= 1e-3`；
- Arm 4 在全部 `256` 条授权留出样本上 GELU 定义域越界数 `== 0`。

### 2.3 `hefra` 代价与选型模型（`hefra_arranger_bridge/cost_model.py`）

建立面向 `hefra` A800（`128-bit-ternary`）的透明解析模型（数据锚定 P2A 与 P2B 实测 JSON）：
1. 提供 `HefraA800Profile`（记录从 `results/p2a_a800/` 与 `results/p2b_a800/` 拟合得到的单卡参数：常量 H2D 带宽系数、EVK 传输系数、每类算子与 `rescale_next` 边际耗时、`single` vs `dual` 速度与误差倍率、显存估算系数）。
2. 提供 `estimate_bundle_cost(manifest, *, catalog="single") -> dict`：输出预计 `exec_ms`、`h2d_mib`、`reserved_vram_gib`、`expected_max_abs_err` 与 `rescale_count`。
3. 提供 `recommend_hefra_config(manifest, *, max_abs_err_budget=1e-7) -> dict`：按误差预算自动在 `single`（u64，延迟优先）与 `dual`（u32，高精度 `<= 1e-9` 场景）之间选型，并基于归约树特征给出 `lazy_rescale` 与 `gap=256` 建议。

---

## 3. 四级 GPU 调度与 A800 实测矩阵

### 3.1 四级 GPU 队列选择规则（按序实查 `scontrol show node` 空闲 `gres/gpu`）

1. 西南一区独占队列 `dzeshell` · `dzagexclu12` 有空闲卡 → 立即上；
2. 西南一区共享队列 `dzeshell` · `dzagnormal` 有空闲卡 → 立即上；
3. 华东四区共享队列 `qdeshell` · `qdagnormal` 有空闲卡 → 若目标机工具链已就绪则上（不挤占 25G `/work` 配额）；
4. 三者均无空闲卡 → 排西南一区独占队列 `dzeshell` · `dzagexclu12`（`--time=01:30:00`，作业自动退出，严禁干扰同期其他作业如 R29c）。

### 3.2 A800 单卡实测矩阵（6 组配置，全部 `single` u64、`128-bit-ternary`、`encode_route="auto"`、`extra_depth=1`、`persistent` 1+5 次）

1. **Arm 1A**：`real_l0_q_dense3_eager`（基线）
2. **Arm 1B**：`real_l0_q_dense3_lazy`（验证 `2,304 -> 3` 延迟重缩放 A/B 收益）
3. **Arm 2**：`real_l0_q_to_token_lazy`（验证 R29a 17 旋转换排 + 延迟重缩放）
4. **Arm 3**：`real_l0_res_ln2_dense3_lazy`（真实权重 + 校准激活）
5. **Arm 4A**：`real_l0_ffn1024_cal_d63_eager`（63 阶 GELU 基线）
6. **Arm 4B**：`real_l0_ffn1024_cal_d63_lazy`（验证 `6,144 -> 7` 延迟重缩放 A/B 收益与 `< 1e-3` 精确 L2）

注：远端直接使用西南一区已完成 `11d6647` 增量构建的 `$HOME/hefra-tier1/hefra` 与独立 Release CUDA `libhefra_runtime.so`（零重编上游 `hefra` 编译器与 Runtime，仅同步 `frontends/arranger/` 与导出夹具）。

---

## 4. 测试与验收标准

### 4.1 Mac Tier 0 单元测试（`test_p2b_lazy_rescale_and_cost_model.py`，T1–T6）

- **T1（`lazy_rescale` 正确性与保守边界）**：在合成多路 `mul_plain` 归约树、跨深度加法与多消费分叉图上验证 `_apply_lazy_rescale` 仅合并同深纯线性归约，绝不产生非法跨层合并，且 `sim_hefra` 输出与未优化版最大绝对差 `<= 1e-12`。
- **T2（同步后的 `relayout_feature_token` 契约）**：验证同步到 `hefra/frontends/arranger/arranger/` 后的 17 旋转 `relayout` 导出为单函数 3 输出，在 `sim_hefra` 上与 `MockBackend` 及独立 NumPy 参考误差 `<= 1e-12`。
- **T3（Arm 1A/1B 真实 `W_Q` 导出与重缩放压缩比）**：验证 `real_l0_q_dense3_lazy` 的 `rescale_roots == 3`、`deferred_mul_plain_count == 2304`，与 `eager` 逐槽等价。
- **T4（Arm 3 真实 `Res+LN2` 与 Arm 4A/4B 真实 63 阶 `FFN1024` 精度与零越界）**：验证 Arm 4B `rescale_roots == 7`、`deferred_mul_plain_count == 6144`，256 条留出 GELU 定义域越界 `== 0`，Arm 3 与 Arm 4 相对精确参考的整张量 L2 均 `<= 1e-3`。
- **T5（`cost_model.py` 拟合与选型单调性）**：验证 `estimate_bundle_cost` 在 P2A 实测点上相对误差合理（无 NaN/负值），`recommend_hefra_config` 在 `1e-7` 预算下优先选 `single`、在 `1e-9` 预算下自动切换 `dual`，且对线性/FFN 块推荐 `lazy_rescale=True`。
- **T6（数据划分审计）**：验证 `export_p2b_real_bert_l0.py` 仅读取授权 `train[0:256]` 与 `train[256:512]`，`confirm_sample_reads == 0`、`report_sample_reads == 0`。

既有 P1（7 项）+ P1B（3 项）+ P2A（5 项）共 **15/15** 回归测试须原样零改动全通过。

### 4.2 A800 验收标准与状态判定

- **`P2B_MAC_BLOCKED`**：Mac T1–T6、15 项既有回归或夹具精度/零越界门禁任一失败（禁止启动 A800）。
- **`P2B_A800_COMPLETE`**：
  1. A800 全部 6 组配置在 `128-bit-ternary` 与 `encode_route="auto"` 下编译执行成功，全部输出密文与整张量重构 **100% 通过原逐槽 CKKS 容差（`1e-5 + 1e-4 * |ref|`）**，关闭后 `live_allocations == 0`、`current_vram_bytes == 0`、`validation_bytes_read == 0`；
  2. **真实模型精确精度达标**：Arm 3（`Res+LN2`）与 Arm 4A/4B（63 阶 `FFN1024`）实测真密文解包整张量相对精确 PyTorch/NumPy 参考的相对 L2 均 `<= 1e-3`；
  3. **延迟重缩放实测收益**：Arm 1B 相对 Arm 1A、Arm 4B 相对 Arm 4A 的 A800 稳态执行耗时（`steady_exec_ms_median`）与 Stage 2 编译耗时均明显下降（如实记录加速比，不放宽精度容差）；
  4. **代价模型闭环**：用 P2A + P2B 实测 JSON 校核 `cost_model.py` 预测误差，记录预测 vs 实测表；
  5. 回传全部 JSON 证据至 `frontends/arranger/results/p2b_a800/`，`git -C /Users/lhohy/Projects/hefra diff --check` 通过，P2B 自身无残留作业。
- **`P2B_A800_COMPLETE_PARTIAL`**：全部 6 组精度、安全（`128-bit-ternary`）、真实模型 L2 `<= 1e-3` 与零泄漏均通过，仅延迟重缩放实测提速未达预期（例如仍受 H2D 带宽主导导致加速有限，须如实定量归因）。
- **`P2B_A800_BLOCKED` / `P2B_A800_FAILED`**：构建/运行中断、任一配置原逐槽容差未过或真实模型精确 L2 超限。

### 4.3 汇报要求

汇报须包含：
1. 改动文件 + Mac 定向测试（T1–T6）与 15 项既有回归输出 + `git diff --check`；
2. 四级 GPU 调度实查记录、作业号、退出状态与本轮无残留核验；
3. A/B 对照表（Arm 1A vs 1B、Arm 4A vs 4B 的 `rescale` 数、Stage 1/2 编译耗时、稳态执行/含下载耗时、H2D 字节、显存、原逐槽容差、相对精确参考 L2 与正式安全 `128-bit-ternary`，同表列出 Arm 2 `relayout` 与 Arm 3 真实 `Res+LN2`）；
4. `cost_model.py` 预测与实测对比、与 spec 不一致之处与未完成项。
