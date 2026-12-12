# arranger 接入：配方、参数身份与容量验收

基线 `a140e8e`。本次仍是单个逻辑密文输出；测试中多卡返回的各个分片属于同一个密文，不代表多个逻辑输出。未改 Boot、跨模型重绑定或权重缓存键。

## 对接建议

- `fhe.exp(x, profile=...)`、`fhe.inv_sqrt(x, profile=...)` 要求调用方提供同名 `Recipe`，通过 `compile_stage1(..., recipes=RecipeRegistry(...))` 注册。对应的 `fn` 是 `hefra.exp@1`、`hefra.inv_sqrt@1`。输入要有可证明的实槽区间；逆平方根配方的下界必须大于零。不内置拟合，调用方对系数、误差上界和证据负责。示例见 `tests/test_stage1_native.py::test_custom_exp_and_inv_sqrt_recipes`。
- `fhe.poly_eval(x, coeffs, basis='chebyshev', domain=(lo, hi), normalize_domain=True)` 按升幂系数在 `t=(2x-lo-hi)/(hi-lo)` 上求值。`monomial` 也支持。若生成器已显式换元或已将仿射融合进系数，**不要再开启**。默认仍在原变量上求值；非平凡缩放可能消耗一层。
- 不需要为冲突切换到 `raw`。`content_id` 仍是物理字节的 SHA-256；逻辑参数按完整类型描述符区分，不含槽大小和传输 spans。一个物理文件可供多个 Scale 使用，不能把 `(scope, content_id)` 当作唯一的逻辑 ordinal。部署端按每项完整描述符匹配可信清单，不能跳过逐项检查。线上挂载校验不读取载荷，离线编码和本测试的文件完整性审计另计。
- CPU/CUDA 在 Gate 1A、1B 后做公共子表达式消除和零传播。按实际目标表示判定量化零，不按固定阈值删除系数。关闭化简的回归也独立覆盖相同零载荷、不同 Scale 的 CPU `auto` 路线；另有非零碰撞 `0.5*S == 0.25*(2*S)`。
- 不要把导出器的 `ops <= 8192` 作为 HVM1 硬门禁。以最终包的实际指令、段长度和静态站点计数为准。含别名或超过旧限制的包需配套更新 Runtime；资源上限见 [Runtime 规格](../roadmap/v0/04-runtime-spec.md)。

## 容量：区分源算术、调度站点和 VM 指令

下表为**离线编译与验包**，不是 GPU 执行时间。FHE 算术不含旋转、编码和层管理；HVM1 根据 HIM1 签名解码，含初始化器和释放指令。表中最后一列仅为 `VM_CODE + IMPORTS`，不含独立 HDS1、ELF、CUBIN 或外置参数。

| 测试 | N | 卡数 | FHE 算术 | HDS1 站点 | HVM1 指令 | CODE + IMPORTS (B) |
|---|---:|---:|---:|---:|---:|---:|
| BSGS 卷积 B1 | 32768 | 1 | 299 | 2696 | 108 | 1069 |
| BSGS 卷积 B1 | 32768 | 2 | 299 | 3811 | 891 | 6907 |
| ResNet-20 `stage3b` | 32768 | 2 | 9170 | 62607 | 6132 | 47847 |
| 合成 BSGS，连续 8 个稠密 1024×1024 映射 | 2048 | 1 | 16376 | 79088 | 4103 | 33969 |

B1 和 `stage3b` 使用仓库 benchmark 的固定种子图。`stage3b` 的数值状态为 `Unknown`（无法证明系数容量），不能将编译通过解释为数值准入。合成图使用测试参数，8192 个不同对角权重打成 2 个 slab；不是 arranger 的 FFN1024 实例。另有 CPU 真密文加法链：16384 次源加法编入单个包，最终 4 个调度点，输出所有余数均等于输入乘 16385 后按各自素数取模。

独立边界测试：C++ VM 执行恰好 262144 条静态指令、代码超过 1 MiB 的模块，拒绝再加一条指令或过大的段；CPU `dispatch_range` 一次执行 16385 个站点，超旧上限的同表在 v2 下仍拒绝。每类寄存器和 import 数上限仍为 64。新上限不是预分配大小，也不保证任意模型都能装入。

## 真机验证

V100（`sm_70`，物理卡 1/2/3，避开 0）与 A800 80GB PCIe LC（`sm_80`，Slurm 作业 `6899106`，单节点八卡）独立 Release Runtime CTest 各 **9/9**。M2 各 **22/22** 和 **20/20**，每例预热 1 次再执行 7 次，逐余数对照 CPU 与整数 Oracle。两端均验证错误 SM、整包篡改、错误可信摘要、重复或不可见 UUID、缺少授权的拒载，检查挂载校验读取为零和关闭后无存活分配。

新增 `--m2-params` 特意关闭 slab 打包，以 512 个两两抵消的不同二进制有理偏置制造控制指令压力；再组合量化零、同字节异 Scale、定义域换元、两种自定义配方和三次降层。测试用 `N=8`，有 518 个 `coeff` 描述符、517 份物理内容。下表为这组压力测试的实测值，**不是正常打包策略的吞吐基准**。耗时为 7 次 `invocation_wall_ns` 增量中位数，含调度、传输和完成等待，不含编译和 Session 创建。

| 设备 | 卡数 | HDS1 站点 | HVM1 指令 | P2P (ms) | host_staged (ms) |
|---|---:|---:|---:|---:|---:|
| V100 | 2 | 4268 | 7301 | 41.337 | 41.134 |
| V100 | 3 | 6393 | 10949 | 62.427 | 63.550 |
| A800 | 4 | 8516 | 14587 | 123.295 | 225.520 |
| A800 | 8 | 17010 | 29159 | 462.510 | 367.109 |

## 复测

编译端需带原生 MLIR、`canonicalize` / `cse`、pytest 和支持目标 SM 的 CUDA 编译工具链。打包时不需要 GPU；两套导出目录须为空。验证端使用匹配 SM 的独立 CUDA Runtime 和 Python 标准库。

```bash
HEFRA_TEST_NATIVE=1 python -m pytest -q tests/test_stage1_native.py \
  tests/test_stage2_parameter_identity.py tests/test_stage2_simplify.py tests/test_stage2_capacity.py
HEFRA_TEST_NATIVE=1 CUDA_VISIBLE_DEVICES='' python -m pytest -qs tests/test_stage2_multigpu.py -k scaling
python tests/test_m2_multigpu_golden.py --export-multigpu v100 \
  --target-sm 70 --wrong-sm 80 --m2-compute --m2-params --no-fuse
python tests/test_m2_multigpu_golden.py --export-multigpu wide \
  --target-sm 80 --wrong-sm 70 --m2-ranks 4 8 --m2-compute --m2-params --no-fuse

# 复制对应目录后，在 V100 主机执行；LIB 指向独立 Runtime 动态库。
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2,3 python3 -IS v100/test_m2_multigpu_golden.py \
  --verify-exported v100 --runtime-lib "$LIB" --repeat 7 --report-json v100.json
# 在 Slurm 分配的八卡计算节点执行，使用调度器提供的可见设备。
python3 -IS wide/test_m2_multigpu_golden.py --verify-exported wide \
  --runtime-lib "$LIB" --repeat 7 --report-json wide.json
```

本次 A800 环境以 GCC 12.2、CUDA 12.2 和站点旧系统兼容头构建。Anaconda 自带的 `libstdc++` 缺 `GLIBCXX_3.4.30`，验证命令单独设置 `LD_PRELOAD="$(g++ -print-file-name=libstdc++.so.6)"`。没有在库中引入站点专用路径或兼容头。
