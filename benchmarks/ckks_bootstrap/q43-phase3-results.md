# B4.6.7 Phase 3 — Q43 单刷新与残差块 Stage 2 Bit-Exact 核融合演进

[单站 Phase 2 6f-2 基线](q43-c2s-6f2-results.md) · [整网 ResNet-20 Phase 3 实测](../resnet20_native/b467-phase3-results.md)

基于真实 `N=65536`、32,768 槽、`canonical_u32_le`、Q43/P11、HYBRID 11/11/11/10，在单卡静态 CUDA（驻留参数、异步队列、零黑盒）下按步推进 **Step 7b → 7c → 7d.2**，每一步均在 V100（`188Server`，排除异常 GPU 0）与 A800（`gpu9` 单卡）完成无探针交错稳态计时、100% 逐余数 CPU u32 Golden 对拍及独立 Invoke-2 CUPTI 核级归因后，才设为单卡静态 CUDA 默认开启。

## 1. 单站 Q43 D3 刷新全演进（无探针稳态 exec 中位数，ms）

| 阶段 | 开启内容 | A800 exec (ms) | V100 exec (ms) | 推理 kernels | 相对 6f-2 D3 节省 (A800 / V100) |
|---|---|---:|---:|---:|---:|
| Phase 0/1 (A) | Standard/v1 | 239.74 | 333.14 | — | — |
| Phase 2 (6f-2 D3) | C2S 三层 Double Hoisting | 193.938 | 276.828 | 5,384 | 基线 |
| Step 7b (`ea04dd9`) | `+ cancel_ntt + madd + pt_view` | 160.575 | 228.869 | 4,031 | −17.2% / −17.3% |
| Step 7c (`2538fcc`) | `+ ks_digits(d2/3/4) + multi_mac(4/8)` | 147.231 | 204.808 | 3,302 | −24.1% / −26.0% |
| **Step 7d.2 (`e8bf194`)** | **`+ ntt_mod_down(add) + ntt_rescale(last)`** | **140.278** | **193.779** | **3,374** | **−27.67% (1.383×) / −30.00% (1.429×)** |

- 相对初始 Phase 0/1 Standard/v1（A800 `239.74 ms` / V100 `333.14 ms`），累计下降 **41.5% / 41.8%**，单次全精度大环 CKKS Bootstrap 在 V100 上首次压入 **200 ms 以内**（`193.779 ms`），在 A800 上压至 **`140.278 ms`**。
- 正确性：Step 7b（444 次调用）、Step 7c（384 次调用）、Step 7d.2（384 次调用）全部与缓存 CPU u32 Golden（SHA-256 `f7152e7bfe600ed0d103ad45d157a4438d5cce20fc60ab6d706d00076c719901`，每次 3,145,728 个 u32）**100% 逐余数相等**；全部 Session 关闭后五项运行时计数器全为 0。

## 2. B4.7.2 单残差块 s1b0（含 2 次刷新）演进（无探针稳态 exec 中位数，ms）

| 阶段 | A800 exec (ms) | V100 exec (ms) | 推理 kernels | 相对 7b 旧基线节省 (A800 / V100) |
|---|---:|---:|---:|---:|
| Phase 2 基线（7b `B0`） | 521.723 | 762.358 | 15,545 | 基线 |
| Step 7b (`ea04dd9`) | 458.513 | 634.749 | 12,307 | −12.12% / −16.74% |
| Step 7c (`2538fcc`) | 435.119 | 587.178 | 10,409 | −16.60% / −22.98% |
| **Step 7d.2 (`e8bf194`)** | **403.645** | **540.981** | **10,691** | **−22.63% (1.293×) / −29.04% (1.409×)** |

- Step 7d.2 全部与缓存 CPU u32 Golden（SHA-256 `cf0aca9458140e050c932f29b24c029a9264caaae02b38d18c8cd9fb6e27a093`，每次 1,048,576 个 u32）**100% 逐余数相等**。

## 3. 各步骤收益来源归因（基于独立 CUPTI Invoke-2）

1. **Step 7b（`cancel_ntt` + `madd` + `pt_view`）**：消除 Q43 连续单素数重缩放产生的相邻 `NTT → INTT` 逆元对、融合单卡 `poly_mul + poly_add → poly_madd`，并对驻留 slab 与 arena 明文启用只读零拷贝视图（`pt_unpack` 归零，Q43 D3 同步降显存 94.5 MiB）。
2. **Step 7c（`ks_digits` + `multi_mac`）**：新增 10 个零溢出静态 CUDA 核（`key_switch_inner_d{2,3,4}`、`poly_mac{4,8}`，u32/u64），单刷新两项分别独立贡献 A800 −3.23% / −4.35%、V100 −4.84% / −5.63%。
3. **Step 7d.2（`ntt_mod_down` + `ntt_rescale`）**：新增 6 个零溢出静态 CUDA 核（`ntt_crt_center`、`ntt_crt_correct`、`ntt_crt_correct_add`，u32/u64），ModDown 与孤立 RescaleLast 仅对丢弃后缀做逆变换，Q43 D3 的 INTT 总行数由 `8,891 → 5,870`（−34.0%），残差块由 `28,886 → 16,006`（−44.6%）；两项单开及叠加均在双卡稳定正向加速（D3：`ntt_mod_down` −4.21% / −4.35%，`ntt_rescale` −1.16% / −1.21%）。
