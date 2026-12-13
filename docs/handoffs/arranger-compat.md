# arranger 接入：多密文返回、配方、参数身份与容量验收

基线 `a140e8e`；第一阶段截至 `896c859`。第二阶段扩展为一次调用返回一个或多个逻辑密文，未改 Boot、跨模型重绑定或权重缓存键。

## 多密文调用契约

直接从 `@fhe_func` 返回多个密文，例如 `return x, x+x, -x, y, y, y*.5`。沿用 Stage 1 `interface.outputs`，各项可以有不同的层数和 Scale。不要给每个 rank 声明一个输出。输入仍可分片上传；多卡计算结束时，每个逻辑结果都已在一张设备上形成无填充的 `[分量, limb, 系数]` 完整向量。不同结果不必位于同一张卡。

```python
# policy 包含受信摘要、格式、参数挂载、Runtime 路径等；多卡使用 MULTIGPU_BUILTINS。
results, info = run_multigpu_bundle(bundle, encrypted_x, allowlist=MULTIGPU_BUILTINS, **policy)
x0, doubled, negated, y0, y1, half_y = results
assert y0 == y1 and y0 is not y1
```

- 多结果是按声明顺序排列的 `tuple[list[int], ...]`，单结果仍是 `list[int]`。CPU 返回 `(results, host_result_or_None, info)`；CUDA 有宿主扩展输入时返回 `(results, host_result, info)`，否则为 `(results, info)`。显式 `@host_pipeline` 用 `return *graph(x), host.ext_call(...)`。下载全部成功才交付，任何失败都没有部分结果。
- 多卡或多结果使用 `hal.download_results`，自定义 allowlist 需要显式批准。无需输出模板，`output_words` 可省略，或按顺序提供期望字数作校验。单设备单结果保留原 ABI。旧多卡分片输出包需重编译；更新独立 Runtime 后再用新 Python 封装。HVM1 的引用寄存器上限仍为 64，累计宿主分配上限仍为 64 MiB，重复返回和宿主扩展分配也计入。
- `info.execution_ns` 含输入上传、运算、多卡传输、设备端重排与等待；`info.end_to_end_ns == info.invocation_wall_ns` 还包含最后的下载。两者都是同步调用内的累计时间，不含编译、Session 初始化、加解密或转换为 Python 列表。`host_staged` 的中转下载不是最终下载。细节见 [Runtime §1.3](../roadmap/v0/04-runtime-spec.md)。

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
| BSGS 卷积 B1 | 32768 | 2 | 299 | 3811 | 884 | 6809 |
| ResNet-20 `stage3b` | 32768 | 2 | 9170 | 62607 | 6126 | 47754 |
| 合成 BSGS，连续 8 个稠密 1024×1024 映射 | 2048 | 1 | 16376 | 79088 | 4103 | 33969 |

B1 和 `stage3b` 使用仓库 benchmark 的固定种子图。`stage3b` 的数值状态为 `Unknown`（无法证明系数容量），不能将编译通过解释为数值准入。合成图使用测试参数，8192 个不同对角权重打成 2 个 slab；不是 arranger 的 FFN1024 实例。另有 CPU 真密文加法链：16384 次源加法编入单个包，最终 4 个调度点，输出所有余数均等于输入乘 16385 后按各自素数取模。

独立边界测试：C++ VM 执行恰好 262144 条静态指令、代码超过 1 MiB 的模块，拒绝再加一条指令或过大的段；CPU `dispatch_range` 一次执行 16385 个站点，超旧上限的同表在 v2 下仍拒绝。每类寄存器和 import 数上限仍为 64。新上限不是预分配大小，也不保证任意模型都能装入。

## 第二阶段：完整密文真机验证

188Server 的 V100（仅物理卡 1/2/3）通过 Release Runtime CTest **10/10**、独立验证器 **32/32**。A800_XN 按 Slurm 单节点八卡申请，`gpu9` 上作业 `6902165`（4/8 卡）和 `6902167`（1/2/3 卡）各通过 CTest **10/10**，独立验证器分别通过 **28/28** 和 **32/32**。两平台合计 92 例、每例预热 1 次再测 7 次，共 736 次调用，返回 1856 个完整密文。每次逐余数对拍 CPU 与整数 Oracle；剔除中转后，D2H 字节数严格等于完整结果的无填充长度总和。挂载校验读取和 collective CPU copy 均为零，关闭后无存活分配与当前 VRAM。错误 SM、篡改、错误摘要、重复/不可见 UUID、未授权导入全部拒载。

其中 `--m2-outputs` 为 **28 个六输出用例**：`N=8`，u64 的有序 limb 数为 `[4,4,4,3,3,2]`，u32 为 `[7,7,7,5,5,3]`。覆盖输入透传、相同形状的不同值、同一值两次返回、两次降层、空发送者、无本地行的 root，以及 P2P / host_staged 两种路径。另用 Python `run_cuda_bundle` / `run_multigpu_bundle` 验证两平台所有六输出包及每平台 4 个无参数 `return y,x,y` 透传包（含单卡同步、异步）。V100 **14/14**、A800 作业 `6902171` **22/22** 通过，未重复计入上面的独立验证器统计。

下表是六输出 u64 的 7 次稳态中位数，单位 ms，按 **执行 / 含最终下载** 列出。微型图用于验收返回契约，不是吞吐或加速比基准。

| 设备 | 卡数 | 单卡 / P2P | host_staged |
|---|---:|---:|---:|
| V100 | 1 | 1.317 / 1.487 | — |
| V100 | 2 | 1.056 / 1.217 | 1.321 / 1.497 |
| V100 | 3 | 1.460 / 1.635 | 1.610 / 1.786 |
| A800 | 1 | 1.421 / 1.740 | — |
| A800 | 2 | 2.229 / 2.564 | 2.086 / 2.430 |
| A800 | 3 | 3.179 / 3.514 | 2.736 / 3.072 |
| A800 | 4 | 3.792 / 4.137 | 2.803 / 3.089 |
| A800 | 8 | 5.213 / 5.553 | 3.654 / 4.018 |

## 第一阶段：原单输出包的历史真机数据

V100（`sm_70`，物理卡 1/2/3，避开 0）与 A800 80GB PCIe LC（`sm_80`，Slurm 作业 `6899106`，单节点八卡）独立 Release Runtime CTest 各 **9/9**。M2 各 **22/22** 和 **20/20**，每例预热 1 次再执行 7 次，逐余数对照 CPU 与整数 Oracle。两端均验证错误 SM、整包篡改、错误可信摘要、重复或不可见 UUID、缺少授权的拒载，检查挂载校验读取为零和关闭后无存活分配。

新增 `--m2-params` 特意关闭 slab 打包，以 512 个两两抵消的不同二进制有理偏置制造控制指令压力；再组合量化零、同字节异 Scale、定义域换元、两种自定义配方和三次降层。测试用 `N=8`，有 518 个 `coeff` 描述符、517 份物理内容。下表为这组压力测试的实测值，**不是正常打包策略的吞吐基准**。耗时为 7 次 `invocation_wall_ns` 增量中位数，含调度、传输和完成等待，不含编译和 Session 创建。

| 设备 | 卡数 | HDS1 站点 | HVM1 指令 | P2P (ms) | host_staged (ms) |
|---|---:|---:|---:|---:|---:|
| V100 | 2 | 4268 | 7301 | 41.337 | 41.134 |
| V100 | 3 | 6393 | 10949 | 62.427 | 63.550 |
| A800 | 4 | 8516 | 14587 | 123.295 | 225.520 |
| A800 | 8 | 17010 | 29159 | 462.510 | 367.109 |

## 复测

编译端需带原生 MLIR、`canonicalize` / `cse`、pytest 和支持目标 SM 的 CUDA 编译工具链。打包时不需要 GPU；各导出目录须为空。验证端使用匹配 SM 的独立 CUDA Runtime 和 Python 标准库。

```bash
HEFRA_TEST_NATIVE=1 python -m pytest -q tests/test_stage1_native.py \
  tests/test_stage2_parameter_identity.py tests/test_stage2_simplify.py tests/test_stage2_capacity.py \
  tests/test_stage2_outputs.py tests/test_multi_output_host.py tests/test_m0_golden.py
HEFRA_TEST_NATIVE=1 CUDA_VISIBLE_DEVICES='' python -m pytest -qs tests/test_stage2_multigpu.py -k scaling
python tests/test_m2_multigpu_golden.py --export-multigpu v100 \
  --target-sm 70 --wrong-sm 80 --m2-compute --m2-params --m2-outputs --no-fuse
python tests/test_m2_multigpu_golden.py --export-multigpu wide \
  --target-sm 80 --wrong-sm 70 --m2-ranks 4 8 --m2-compute --m2-params --m2-outputs --no-fuse
# A800 的 1/2/3 卡矩阵：改用空目录 narrow，去掉 --m2-ranks 4 8；同样在八卡作业内验证。

# 复制对应目录后，在 V100 主机执行；LIB 指向独立 Runtime 动态库。
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2,3 python3 -IS v100/test_m2_multigpu_golden.py \
  --verify-exported v100 --runtime-lib "$LIB" --repeat 7 --report-json v100.json
# 在 Slurm 分配的八卡计算节点执行，使用调度器提供的可见设备。
python3 -IS wide/test_m2_multigpu_golden.py --verify-exported wide \
  --runtime-lib "$LIB" --repeat 7 --report-json wide.json
```

本次 A800 环境以 GCC 12.2、CUDA 12.2 和站点旧系统兼容头构建。Anaconda 自带的 `libstdc++` 缺 `GLIBCXX_3.4.30`，验证命令单独设置 `LD_PRELOAD="$(g++ -print-file-name=libstdc++.so.6)"`。没有在库中引入站点专用路径或兼容头。
