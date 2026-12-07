# P01. 4×V100（无 NVLink）拓扑：PCIe P2P / host-staged 集合通信后端

## 动机

实测多卡验收机（4× Tesla V100-SXM2-32GB，`sm_70`，驱动 535，CUDA 12.2）：

- `nvidia-smi nvlink -s`：**所有 NVLink 链路 inactive**；`nvidia-smi topo -m` 四卡两两为 `PIX`（同一 PCIe switch）。
- 机器上未安装 NCCL。

原文 04-spec §三把多卡集合通信写为“NCCL 成组提交”，host-staged 只作为点对点传输回退（`flow.tensor.transfer` / `stream.resource.transfer`），**没有覆盖“无 NCCL 时集合通信（broadcast / all_gather / all_reduce_mod）怎么做”**。仅靠 NCCL 的实现在此机器上无法完成 M2。

## 修订内容

### 1. `HefraChannel` 拥有三种后端（同一逻辑语义，Plan 期显式选定）

| 后端 | 当前实现状态 | 适用 | 实现 |
| :--- | :--- | :--- | :--- |
| `nccl` | **未实现（显式延期，遇 `nccl` Plan 严格 fail-closed 拒载）** | 具备 `libnccl` 的多卡机 | 原文 04-spec §3.2 的成组提交协议；待具备 NCCL 硬件后实现并补故障隔离验收 |
| `p2p` | 已实现并在 3×V100 实测 | 无 NCCL，但 `cudaDeviceCanAccessPeer` 成立（PIX/PXB 同 switch） | `cudaMemcpyPeerAsync` + 事件依赖实现 broadcast / all_gather；`all_reduce_mod` 由各卡收齐 partial 后**本地模加**（不依赖整数回绕求和，天然无溢出） |
| `host_staged` | 已实现并在 3×V100 实测 | 无 NCCL 且禁 peer（或强制） | 每 rank `D2H → pinned host chunk`；broadcast/all_gather 在 host 拼接后 `H2D`；`all_reduce_mod` 在 host 端按素数做模加后 `H2D`（或 H2D 各 partial 后在卡上模加） |

- `p2p` 与 `host_staged` 后端的 `all_reduce_mod` 一律为“收集 + 模加”，不走 `ncclSum` 溢出判据；原文溢出证明只约束 `nccl` 后端。
- 后端选择属于 Plan 身份（进入 Stage 2 / Plan 缓存键），启动体检第 2 步实测 peer 能力：Plan 要求 `p2p` 而实测不可用时拒绝该 Plan，绝不静默改走 `host_staged`。

### 2. 拓扑配置

- `target.toml` 的 `collective_domains[].transport` 允许 `"nccl" | "p2p" | "host_staged"`；`links[].transport` 允许 `"nvlink" | "pcie" | "host_staged"`。
- 新增示例 `targets/4x_v100_pcie.toml`（`cuda-sm70`、`shared_mem_per_block = 98304`、`memory_bytes = 34_359_738_368`、PCIe 链路）。

### 3. 验收

- 4×V100 上同一密文 Limb + Digit KeySwitch 跨卡归约，分别在 `p2p` 与强制 `host_staged` 后端下与单卡/CPU 逐系数一致。
- `nccl` 后端在有 NCCL 的环境再补测（若验收机后续安装 NCCL）。

## 影响条款

- 04-spec §三（NCCL 成组提交）→ 变为 `nccl` 后端的规格；新增 `p2p` / `host_staged` 后端。
- 05-spec §4.1 target.toml 示例 → 增补 transport 取值。
- 03-spec §3.1 `all_reduce_mod` 溢出证明 → 仅约束整数回绕求和型后端。
