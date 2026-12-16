# B4.6.2c：KeySwitch 原生候选策略

`KeySwitchStrategy.cpp` 是 Benchmark 层研究扩展，与原来的 `bench-ckks-bootstrap-chain` 共用 `BootstrapChain.cpp` 的注册入口。先加载 `hefra.bench.ckks_bootstrap` 并调用 `ckks_bootstrap.register_passes()`。下面是六个独立的 `builtin.module` Pass；用 Stage 1 试规划时，外部候选需要研究授权。固定方案留作独立对照，不在扩展内重建或重新校验密码学方案。

| Pass | 选择规则 |
| --- | --- |
| `bench-ckks-bootstrap-ks-digits` | 逐站点最少活动 digit，相等保留靠前项；固定方案并列时仍用固定。 |
| `bench-ckks-bootstrap-ks-bytes` | 逐站点最小活动 EVK 字节数，再比 digit 数。 |
| `bench-ckks-bootstrap-ks-moddown` | 逐站点最短 P，再比活动字节数。 |
| `bench-ckks-bootstrap-ks-reuse` | 每个逻辑 key 强制一种共同方案，优先最少驻留行，再比工作量。即使跨层、跨源也复用；固定专用点会约束整组。 |
| `bench-ckks-bootstrap-ks-hoist` | 每个同源组强制一种共同方案，优先最少工作量，再比驻留行。不同 key 可共享分解，但不能省掉各自的内积。 |
| `bench-ckks-bootstrap-ks-adaptive` | 在聚合 EVK 预算内平衡驻留与工作量，允许为高频子集单独开一把密钥。 |

只有 `adaptive` 接受选项：`ranks` 是正整数，默认 `1`；`budget-mib` 是非负整数，默认 `0`（无限制）。例如 `builtin.module(bench-ckks-bootstrap-ks-adaptive{ranks=2 budget-mib=324})`。两项都是 `Pass::Option<int>`，不注册全局命令行开关。

## 数据边界

输入为空模块，只有 discardable 字典 `hefra.keyswitch_problem = {version, N, sites}`，版本为 1。`sites` 各项为 `{site_id, source_value_id, key, kind, q_count, options}`。`key` 为不带方案后缀的原始逻辑名称，`kind` 为 `rot`、`conj`、`relin` 或 B4.6.3 的 `cross`。`options` 每项恰有 `{p_count, digit_width, digits, active_digit_ids, margin_millibits}`。数字为 `i64`，列表为 `ArrayAttr`。普通站点选项 0 的宽度 0 指原始全局分区，不代表分区长度；普通固定项即使余量为负也可用。`cross` 只有合同指定的一项：切入 Q2/P2/w2、原始行 `[0]`，或切回 Qtop/完整 P/宽度 0、全部原始行。两端都要求严格正的精确乘积裕量。两次刷新时同一方向的 EVK 只计一份容量，工作量计两次，见 [SSE 结果](sse-results.md)。合法性由 L0 以精确乘积等条件检查，不从舍入的余量推断。

输出只增加 `hefra.keyswitch_choice = {version = 1 : i64, indices = [...]}`，逐站点按**输入顺序**返回本地选项下标（`ArrayAttr<i64>`）。比较和共享时用 `(p_count, digit_width)`，不把不同站点的同一下标当作同一方案。非空问题上，预算内未找到方案返回空数组供上层尝试下一候选；非法参数或错误输入结构导致 Pass 失败，不覆盖原模块。Pass 不读取应用图、文件或 GPU，不执行 Python 回调。

## 评分与限制

以一行 `[b,a][N]` 的 `16*N` 字节为单位，记 `q=q_count`、`p=p_count`、`d=digits`、`B=(q+p)*d`：

- 单次活动 EVK 估计为 `16*N*B` 字节。驻留行 `R` 对每个 `(key,p,width)` 只计一次：`(max(q)+p) * |原始活动 digit ID 并集|`，再对所有密钥求和。同一方案可跨层共享；换 P 或换分区是独立密钥。嵌套基时 `max(q)` 即并集大小；非嵌套时问题没有 Q 的具体 ID，这仅是估计。
- 工作量 `W` 每次请求都计 `B + (q+p)*peak + 2*p`。`peak` 是按 **原始** `digit_id % ranks` 分配后最忙 owner 的 digit 数。每个 owner 处理完整 Q ‖ P，不能简单用 `d / ranks`；末项代理两路 ModDown。另外每个不同的 `(source_value_id,q,高分量,p,width,active_digit_ids)` 加一次 `B`，代理可共享的 ModUp/NTT。旋转、共轭用 c1，重线性化用 c2。串行重复使用同一把密钥并不意味着同源。
- `adaptive` 从固定方案出发，先按 key 为可变点联合选最少驻留行的方案；固定专用点始终纳入总账。然后做两轮确定性改进，依次尝试整把 key、同 key 同 q、同源高分量组以及单站点。每次比较该组可共同选择的各方案及当前组合。超预算时优先降低超额，满足预算后最小化 `R+W`。按有序组、站点和候选顺序遍历，同分保留当前解。有限轮局部搜索，不保证全局最优，空结果不是任意输入无解的证明。

`budget-mib` 限制的是全图唯一 EVK 的**聚合 u64 估计**，不是每卡显存、其他参数、重载或传输字节。上述权重是静态假设，不代表实测时间、实际 CSE 次数、误差或安全证明。

## 隔离复现

在已配置离线依赖的仓库根目录执行（无需 Stage 1、GPU 或远端）：

```bash
HEFRA_JOBS=2 uv run --locked hefra --extra-ext benchmarks/ckks_bootstrap benchmarks/ckks_bootstrap/test_ks_pass.py
```

测试直接构造 MLIR 属性，在独立 PassManager 中运行并检查模块验证、输入保持和精确输出。例如 N=65536 时每行恰为 1 MiB，Q24 的 P11/固定、P8/w8、P6/w6 分别为 105、96、120 MiB，前三个策略依次选择下标 0、1、2。对同 key 的 Q43 固定点和四个不同源的 Q24 请求，`adaptive` 在 216 MiB 下全部复用固定，预算充足时另开 P8/w8；再加两个 Q6 请求可以在 324 MiB 内用第三把 P6/w6。另测不连续原始行、同源不同 key、固定专用点、非法输入和不可行预算。常规 `unittest` 导入时跳过，不会加载该扩展。
