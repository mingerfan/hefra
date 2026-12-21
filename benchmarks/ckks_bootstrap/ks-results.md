# B4.6.2d：密钥容量与实际代价

**结论：固定紧凑源可以省文件，但不要再计一次 CUDA 投影的收益。** Q43/P11 只做 Q6 旋转时，源文件从 216 降到 17 MiB，实际初始化仍读 17 MiB。换方案可以减少算术，也会失去复用。Q24/Q6 混合图在单卡上偏好 P8/P6；同图双卡有时反而是占 1284 MiB 的 P1 最快。现有完整刷新图没有稳定的明显提速。因此保留固定默认，不按 P、digit 数或一次计时自动切换公共方案。

[逐配置 CSV](ks-results.csv) · [六个策略和评分公式](ks-pass.md) · [L0 方案与验证契约](../../docs/roadmap/boot/B4.6.2-keyswitch.md) · [同步后 1R 基线](baseline.md)

## 方法

- 160 个常规配置：N=8 三图 27，N=1024 连续刷新 9，N=65536 低层与混合图 64、追加 SM80 多卡 36、紧预算 10、流式 8，完整刷新 6。V100 84，A800 76。A800 在 `gpu9` 以 Slurm 作业 6910600、6910610 运行；V100 使用空闲物理 2/3，单卡为 2。复用 1R 匹配的 Runtime，独立部署和报告。本轮全为 u64、普通文件挂载，不混入 trace、锁页、诊断同步或离线验包时间。
- 同图同输入、接口和逐位 scale。按方案生成真实 EVK，在 CPU HVM1 解密检查所有复数槽，**不是**各方案之间逐余数比较。固定 full 与 compact 则另对拍完整文件投影、直接生成和 CPU 密文。小环整数 Oracle 见 `tests/test_ckks_compact.py`、`tests/test_stage2_ks_storage.py`，大环金标是经解密校验的 CPU 密文，不是独立大环整数 Oracle。
- 每配置一个 Session，首调一次、稳态三次，640 次调用的**每个输出**均与各自 CPU 密文逐余数相同。重放 HVM1 初始化/推理加载和 HCG1 通信，核对每次计数及关闭后分配、隔离和验证读取为零。`owner_digits` 按化简后原始 digit ID 取模统计，不是 SM 占用率。`init_evk_B_per_rank` 与 owner 列用 `:` 分隔。所有行的推理内重复加载为零；流式每次重新挂入不等于同次调用中换出后重载。
- 表中时间单位 ms，容量为 MiB。`steady_exec_ms` 是 Runtime 执行段，含推理期间的上传与通信；`steady_end_to_end_ms` 另含下载。CSV 列出编译机准备、CPU、CUDA 编译、初始化、首调、稳态中位数和 MAD。`provision_s` 有冷生成和已缓存核对两种情况；同一夹具导出多目标共享前处理。只有明确冷启动的数值可用于估算生成时间。首次刷新控制包沿用 1R 的编译记录和工件，在本轮重新开 Session、重新计时，旧包没有新 digit 统计的列留空。A800 共享存储的 Session 时间尤其不稳定，不能用一次开销比推导带宽。三次样本未给出置信区间。

## Q43/P11：N=65536，32768 个复数槽

`wide.context('q43p11')`，全局 1709/1770 bits，Q6 是逻辑 level 3，Q24 是 level 21。`Random(41)` 的实部和虚部分别在 `[-.5,.5]`，测试密钥 seed=17，nonce=43，输入 `2^45`。`low` 是一次 +1 旋转；`mixed` 在 Q24 同源 +1、+2 旋转，结果各降到 Q2；另将输入降到 Q6 后做串行四次 +1、共轭和平方后 relin，共八次切换、五个输出，阈值 `1e-7`。选择发生在 Stage 1，Stage 2 不修改 P 或 digit。

`low` 的 full / compact / bytes：源 216 / 17 / 12，初始化 17 / 17 / 12，冷准备 0.979 / 0.113 / 0.077 s，CPU 单次 62.14 / 32.47 / 25.61 ms。前两者逐位等价，bytes 使用新 P6/w6 行。V100 全驻留执行 2.20 / 2.15 / 2.01，A800 2.23 / 2.22 / 2.14。阈值和安全预算均未因换方案而放宽。

### 混合图：每卡 2048 MiB，resident

| 策略 | 唯一 key | 源 / 实际加载 | 化简后 ModUp / digit | 最大槽误差 | V100 执行 / 含下载 | A800 执行 / 含下载 |
|---|---:|---:|---:|---:|---:|---:|
| full | 4 | 864 / 244 | 8 / 12 | 3.68e-9 | 15.13 / 23.13 | 10.27 / 14.53 |
| compact | 4 | 244 / 244 | 8 / 12 | 3.68e-9 | 13.96 / 22.02 | 10.28 / 15.37 |
| digits | 4 | 244 / 244 | 8 / 12 | 3.68e-9 | 14.07 / 21.98 | 10.28 / 15.43 |
| bytes | 5 | 228 / 228 | 8 / 12 | 4.41e-9 | 11.79 / 19.92 | 9.17 / 13.90 |
| hoist | 5 | 228 / 228 | 8 / 12 | 4.41e-9 | 11.79 / 19.77 | 9.21 / 14.54 |
| adaptive | 5 | 228 / 228 | 8 / 12 | 4.41e-9 | 11.77 / 19.70 | 9.21 / 13.96 |
| reuse | 4 | 216 / 216 | 9 / 12 | 4.00e-9 | 12.96 / 20.98 | 9.19 / 13.94 |
| moddown | 4 | 1284 / 1284 | 54 / 84 | 8.83e-9 | 21.76 / 29.94 | 15.10 / 20.53 |

固定的 +1 在两层共用一把 Q24 密钥 105，而不是 105+17；加 +2、共轭、relin 得 `105+105+17+17=244`。bytes、hoist 和不限制聚合 EVK 容量的 adaptive 在这张图上同解：两把 Q24/P8 各 96，三把 Q6/P6 各 12。reuse 的 +1 全用 P8，省一把 12，但第一次 Q6 旋转不能和同源 P6 共轭共用 ModUp。P8/w8 和 P6/w6 最小乘积余量约 0.0735 和 0.0610 bit；准入用严格整数而非这些显示值。P1/w1 使 Q24 变成 24 个 digit。`digits` 在原方案并列时保留固定，`hoist` 只定组合，不实现 Double Hoisting。

### 相同混合图：驻留约束

每卡 `auto` 216 MiB，adaptive 的策略预算也设成聚合 216 MiB（两个独立选项）。对照 streaming 为每卡 2048 MiB，与上表 resident 同预算；不限制槽数时，固定图 streaming 要 244 MiB，给 216 会被 Stage 2 拒绝，不能作为有效时间。

| 策略 | auto 初始化 / 推理 | auto V100 / A800 | streaming V100 / A800 |
|---|---:|---:|---:|
| full | 105 / 139 | 38.45 / 27.71 | 55.07 / 43.07 |
| compact | 105 / 139 | 39.82 / 26.54 | 56.05 / 42.08 |
| bytes | 204 / 24 | 12.59 / 9.46 | 53.42 / 40.95 |
| reuse | 216 / 0 | 12.97 / 9.20 | 50.86 / 37.63 |
| adaptive | 216 / 0 | 12.98 / 9.21 | — |

受限 adaptive 回到 reuse 的四把密钥；此时零稳态参数上传不代表零输入，也不保证最快。再降到 215 MiB 时该策略在这张图上返回空索引。若用户另给 fixed 作为下一候选，可以得到固定方案，但它并不满足 215 MiB 全驻留要求。

### 多卡：相同 resident 预算

| 策略 | 双卡初始化 EVK | 双卡 P2P / staged 下行 / 上行 MiB | V100×2 P2P / staged | A800×2 P2P / staged | A800×8 P2P ms / MiB |
|---|---:|---:|---:|---:|---:|
| compact | 174:70 | 224.5 / 277 / 379 | 48.36 / 98.09 | 15.69 / 108.34 | 94.06 / 1342 |
| adaptive | 164:64 | 182.5 / 235.5 / 307.5 | 39.40 / 83.23 | 13.81 / 76.64 | 71.58 / 1006 |
| reuse | 152:64 | 192 / 245 / 325 | 41.23 / 86.82 | 14.64 / 79.43 | 76.38 / 1064.5 |
| moddown | 642:642 | 111 / 206 / 206 | 30.79 / 77.45 | 11.99 / 69.61 | 39.89 / 825 |

前 3 行双卡 owner 都是 `10:2`，八卡 `8:2:2:0:0:0:0:0`，P1 为 `42:42` 和 `12:12:12:12:12:12:6:6`。后者虽然多做内积，但减少了 P 副本通信且分工更均匀；在这些多卡对照中更快，仍慢于最好的单卡。不同排名不等于证明了单独某项成本的因果关系。SM80 多卡 adaptive 用 `ranks=2` **冻结同一方案**再部署到 2/8 卡，其余未指定时为 1。

## 实际刷新图

- N=8 的 dense / chain / double 对照 full、compact、adaptive。前两者各 43 次切换，完整源分别 161920/97152 B，紧凑源 152192/87424 B，adaptive 沿用固定。double 在一次调用中 `0→Boot→2→x⁴→0→Boot→1`，共 88 次，应用和两次刷新共享 relin。
- N=1024 radix2，同一连续刷新结构，512 槽，使用本轮 `Random(41)` 输入，**不是**直接复用 1R 的输入。固定 19 把，源 121.125→95.75 MiB，实际 EVK 加载均为 95.75。748 个计划 digit 化简到 724，ModUp 580。adaptive 25 把、五种方案，97.09375 MiB，740→716，ModUp 574。三个输出最大误差固定 `4.11e-8 / 3.23e-8 / 5.73e-8`，adaptive `4.11e-8 / 3.23e-8 / 4.48e-8`。V100 单卡 full / compact / adaptive 为 58.48 / 56.10 / 53.93，A800 为 79.92 / 80.66 / 79.33。小环仅 `test-only-ternary`。
- N=65536 使用 [原 25 层满槽复数图](README.md)，Q28/P3 共 1767 bits，32768 个复数槽，真实 `0→27→24→5→2`，177 次切换；输入、PT 和返回 scale 与 1R 一致。只接入该实验图的**单次刷新**：在 FHE 图上先冻结方案，再转换；绑定真实升基后旧入口成为首个 `ct_pack`，所有 CT 编号加一，Gate 1B 重验最终真实连线。没有把私有 FFT 图注册为公共 Bootstrap 配方。`twice` 在此大环仍用 1R 的固定方案。

| N=65536，resident 8192 MiB | key / EVK 源 MiB | 初始化参数 / 总预留 MiB | V100 执行 ± MAD / 含下载 | A800 执行 ± MAD / 含下载 |
|---|---:|---:|---:|---:|
| 1R 全量工件重跑 | 10 / 3100 | 6154.5 / 8057.16 | 744.65 ± 0.45 / 752.23 | 487.55 ± 0.09 / 494.91 |
| compact | 10 / 2717 | 6154.5 / 8057.16 | 745.28 ± 0.32 / 753.02 | 483.30 ± 0.03 / 488.19 |
| adaptive | 12 / 2741 | 6178.5 / 8080.16 | 744.80 ± 0.12 / 752.23 | 481.61 ± 0.01 / 486.18 |

完整源按原行列独立切片与直接生成的 2717 MiB **逐字节相同**，CPU 输出摘要前缀均 `7981e0355a42`。adaptive 为 `rot.126977`、`rot.98305` 另开两把 Q4/P2/w2，仍有 1133 个 digit；CPU 输出 `0d0dc7151207`，最大误差从 `0.002314701716` 变为 `0.002314701755`，RMS 均约 `0.00073345`。PT 仍为 3437.5 MiB，稳态参数 H2D 均为零，输入 / 下载为 1 / 3 MiB。误差仅通过原 `1e-2` 样本阈值，**未达到 `1e-5`**。全部刷新和变化方案保持 `Unknown`。不把省下的 383 MiB 文件再算成一次 H2D 或算术加速。

## 复现

编译机需要原生 MLIR 与目标 SM 对应的 CUDA 编译工具，给大环预留足够的磁盘临时目录。`ks_matrix.py` 是显式研究入口；除固定对照外需注册本扩展。不同运行用新的空目录。示例：

```bash
export OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
ks() { uv run --locked hefra --extra-ext benchmarks/ckks_bootstrap benchmarks/ckks_bootstrap/ks_matrix.py "$@"; }
ks --cases low mixed --policies full compact bytes adaptive reuse hoist digits moddown \
   --parameter-residency resident --parameter-budget-bytes 2147483648 \
   --cache-dir build/ks-cache --export-dir build/ks-v100 \
   --targets targets/{1x_v100_pcie,2x_v100_pcie,2x_v100_pcie_staged}.toml
ks --cases mixed --policies full compact bytes reuse adaptive --planning-budget-mib 216 \
   --parameter-residency auto --parameter-budget-bytes 226492416 \
   --export-dir build/ks-tight --targets targets/1x_a800_pcie.toml
ks --cases dense chain double radix2 --policies full compact adaptive
ks --cases refresh --policies adaptive --parameter-residency resident --parameter-budget-bytes 8589934592 \
   --export-dir build/ks-refresh --targets targets/1x_a800_pcie.toml
```

`--cases refresh` 每包一个策略，改 `--policies compact` 为固定紧凑对照，完整对照按 [1R](baseline.md) 运行 `run.py --profile candidate --cases refresh`。SM80 多卡目标由仓库 `tests/test_m2_multigpu_golden.py::_m2_target` 在**编译端**生成（2 卡 `p2p`、`host_staged`，8 卡 `p2p`）；在编译时传 `--planning-ranks 2` 和对应 TOML。跨 SM 分包，部署只需可信包、标准库和独立 Runtime。先按授权和资源策略绑定空闲 GPU，再运行：

```bash
python3 -ISu "$pack/verify.py" --runtime-lib "$runtime" --repeat 3 --report-json results.json
```

每一包的 `manifest.json` 和报告记录方案、逻辑与化简后计数、误差、各阶段耗时和加载。生成与验证不是服务请求中的客户端交互，执行端不需要私钥。以上实验不覆盖稀疏秘密切换、安全证明或真实网络精度。
