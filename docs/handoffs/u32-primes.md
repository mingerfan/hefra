# 32 位 RNS 素数：算术选择与复测

`compile_stage2_cpu` 和 `compile_stage2_cuda` 传 `residue_format='canonical_u32_le'` 即可。每个余数仍占 4 字节，不新增 ABI、配置档或密文格式。编译器在窄化前验证整个工作基和辅助基的实际素数：互异、$2<q<2^{32}$、$q\equiv1\pmod{2N}$；`canonical_u64_le` 仍要求 $q<2^{60}$。这不改变安全预算、逻辑层配对、编码系数的 `i64` 范围或默认素数链。更换素数需要重新生成上下文、密钥和模型参数。

## 为什么要分档

令 $R=2^{32}$，$k=-abq^{-1}\bmod R$。Montgomery 约减先求 $t=(ab+kq)/R$，再减至 $[0,q)$。对规范输入 $a,b<q$，有 $t<2q$。

| 静态 CUDA 镜像 | 适用范围（全部 Q、P） | 实现 |
|---|---|---|
| `HEFRA_U32_BITS=30` | $q<R/4$ | NTT 正变换在 tile 内允许 $[0,4q)$，逆变换允许 $[0,2q)$。与规范旋转因子相乘时 $ab<4q^2<Rq$，因此 $t<2q$，可以暂不减 $q$。写回全局内存前恢复规范余数。 |
| `31` | $q<R/2$ | 每步规范化。$a+b<R$ 且 $ab+kq<R^2$，无需额外进位。 |
| `32` | $q<R$ | 通过无符号溢出比较保留加法第 33 位和约减分子第 65 位。发生进位时 $t=R+r$，按 `u32` 回绕计算 `r-q` 即得到 $t-q$。 |

Stage 2 自动选择满足条件的最小档，编译参数和 `runtime/cuda/rns_u32.h` 都参与镜像缓存键。单独编译 `rns_dispatch_kernels.cu` 时默认按 32 位处理。NVPTX 逐点融合根据输出基选择进位路径，投影掉的大素数不参与计算。独立 Runtime 的通用 CUDA RNS 接口不依赖编译期目录，始终保留进位。P2P / host-staged 归约使用精确模加，不允许直接对满宽余数做回绕整数求和。

部署新素数前同步更新编译端 `runtime/cuda/`、`runtime/include/` 和部署端 Runtime；旧版集合通信、宿主 Buffer 校验可能拒绝新基。作者提供的黑盒须根据本站点的实际素数检查算术范围，不能由 `u32` 推断 $4q$ 放得下。

## 复测

编译机需准备 `aot-cuda` 原生环境和支持 SM70 的离线工具链。导出端先用独立整数 oracle 验证 CPU AOT 结果，再固化输入、密钥、两个参考输出和 GPU 镜像。输出目录应为空。

```bash
export HEFRA_PROFILE=aot-cuda HEFRA_EXTENSIONS=none HEFRA_TEST_NATIVE=1
python -m pytest -q tests/test_m2_multigpu_golden.py::test_u32_profiles_cpu_oracle tests/test_nvptx_pointwise.py
python tests/test_m2_multigpu_golden.py --export-multigpu pack --target-sm 70 \
  --skip-wrong-sm --catalogs dual --m2-u32-profiles --m2-ranks 2 3
python tests/test_m2_multigpu_golden.py --export-multigpu static-pack --target-sm 70 \
  --skip-wrong-sm --catalogs both --m2-u32-profiles --m2-ranks 2 --m2-transports p2p --no-fuse
```

将两个目录和本版 `runtime/` 传到有 3 张可互访 V100 的部署机。限定 `CUDA_VISIBLE_DEVICES` 到分配的 GPU，然后执行：

```bash
cmake -S runtime -B build -DHEFRA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure
for d in pack static-pack; do
  python3 -IS "$d/test_m2_multigpu_golden.py" --verify-exported "$d" \
    --runtime-lib build/libhefra_runtime.so --repeat 3 --report-json "$d.json"
done
```

`188Server` 验收：物理卡 1、2、3（V100-SXM2-32GB，SM70），Runtime 用 CUDA 12.2 构建，静态镜像用 12.2 生成 PTX、12.9 `ptxas` 汇编。CTest 11/11；上面两组分别 24/24、10/10 逐余数一致。每个 Session 预热一次、复测三次。新增 `N=1024` 算例覆盖两段 NTT、乘法、重线性化、双素数重缩放、旋转和加明文；其中 `full32` 的工作基含 `4267442177`、`4266393601`、`4265476097` 及超过 `INT64_MAX` 的双素数除数，`wide_p` 仅辅助基含 32 位素数。小环使用测试参数，不代表生产安全性。

### 单卡 NTT 对照

同一张 V100，`N=65536`、32 个不同 limb，数据与表已在卡上。固定输入和模数，只更换可处理该范围的静态镜像。每组预热 12 对正逆变换后，用 CUDA Event 计 11 批，每批 50 对；首轮整组预热后再运行 3 轮，表中为各轮每对耗时中位数的中位数（µs）。逐字检查逆变换恢复输入，正变换与完整进位镜像一致。

| 实际素数 | 30 位延迟约减 | 31 位逐步约减 | 32 位完整进位 |
|---|---:|---:|---:|
| 30 位 | 220.32 | 225.65 | 237.87 |
| 31 位 | — | 225.67 | 237.81 |
| 32 位 | — | — | 237.88 |

这只比较四次静态核启动（`ntt_cols → ntt_rows → intt_rows → intt_cols`），不包括建表、传输或 KeySwitch，不能据此推算不同参数链的端到端性能。
