# 实验交接：Benchmark 自定义静态多端口黑盒与 FHE → Flow 下降

状态：`feature/fhe-sideway` 已实现通用 v3 和可选计划工件，**待审阅，未合入 main**。接口以[作者契约](../black-box-author.md)、[绑定说明](../external-kernels.md)和 [SDK](../../include/hefra/ExtFunc.h) 为准。下文保留设计过程、早期探针和未实施的方向，不能将建议当作已支持的 API。调研基线 Hefra `06a0f5c`、Poseidon `b3754929`；`gpu/` 和 `runtime_api/` 相对 Poseidon 的 `src/poseidon/`，不构成 Hefra 构建或运行依赖。

## 实际路径与证据

```text
默认 v1：Gate 1A → 原生 RNS → Gate 1B → program.rns.mlirbc ─────────┐
可选 v2：Gate 1A → program.mlirbc → 新 Context 重验、已知 target   │
                                     ↓ 每个匹配站点一次 select     │
                         NATIVE / 未绑定  │  临时受检 Route B       │
                          原生数学分解    │  仅转换端口类型          │
                                      Gate 1B ────────────────────┘
                                              ↓
             同一 SSA 图：原生 dispatch + flow.buffer_call → Stream / HAL / VM
```

- `compile_stage1(..., preserve_fhe=True)` 开启 v2；默认 v1 仍可通过显式 Route B 使用多端口。不通过 v1 恢复 FHE。v2 的 `prelower_neg=True` 只接受经验证的私有 RNS 取负体；不接受任意混合函数、Route A 和非线性 recipe。外调未获数值认证时保持 `Unknown`。
- [独立交付](../../benchmarks/buffer_butterfly/)仅 6 个 Benchmark 文件。CPU 和 V100 单卡、双卡 host-staged，u32/u64 均逐余数通过；同一 Session 重复输入、交换敏感的有序输出、未用结果、调用计数、失败不发布。GPU 示例由作者经主机中转，不是 CUDA 算术加速。另在两张 V100 上交换设备顺序、各跑两组输入，验证两个站点复用单个 PT 槽，只有 Q1 结果在 rank 1 为空，原生消费者正确，结束后无存活分配。
- [真实 Poseidon 复测步骤](../../apis/poseidon/README.md)：单 V100，CUDA 12.2，u32，显式注册，不改上游源码。N=4096 的同一 Session 两次调用共 2 个成对加、4 个旋转、2 个显式 2→6 hoisted batch；一次复测中旋转和后续减法的槽误差上界分别小于 `3e-10`、`4e-10`，Poseidon/RMM 峰值存活 7,143,984 字节。另测同一 `ckks.rotate` 选择器依次走外调 `+1`、原生 `+2`、外调 `+1`，原生仅需 `ks0.rot.25`。共享 PT 与减法逐余数一致；原生乘积 C3(Q4) 经 P3 外调融合重线性化降至 C2(Q2)，再由原生取负，对独立负循环卷积的槽误差上界小于 `9e-9`。
- [完整密文图](../../apis/poseidon/tests/boot.py)：N=65536，原生 Q7 乘明文、rescale → 外调 Boot(Q6→Q31) → 原生 mod-drop、rotate(+1)、乘明文、rescale → 再 Boot。原生 P4 和 Boot 使用同一测试秘密多项式的不同 EVK。`Performance` 模式 13 个 P 分组、安装 15 个参数层。一次复测两组密文、4 个站点执行，逐槽对手工实部正弦映射的最大绝对误差分别为 `4.00484e-5 / 3.12771e-5` 和 `3.77338e-5 / 3.39577e-5`；含准备阶段的 Poseidon/RMM 跟踪峰值 10,164,696,468 字节，不是整卡显存。误差是实测样本，不是通用保证。
- **部署边界**：Galois 和重线性化包已有离线准备、受信摘要、独立服务加载接口。Boot 则在可信测试进程内建钥并移交已上传 Profile，回调不使用私钥，但尚无独立服务的 Boot 离线包。`test-only-ternary` / `sec_level_type::none`，Q50/P25 约 2344 bits，超出 1770-bit 预算。未放开原生 `fhe.bootstrap`，未实现自动子图匹配、多卡 Poseidon、生产安全或加速证明。
- **回归**：`HEFRA_TEST_NATIVE=1` 和离线 CUDA 工具链下 `pytest tests` 726 passed、80 skipped、875 subtests passed；独立 CPU Runtime CTest 9/9。移走整个 `apis/poseidon` 后层注册、打包和 sideway 回归 32 passed，`scripts/build_wheel.py --verify` 通过；仅解压 Wheel、复制独立 Benchmark 并使用轮内 SDK 重新编译，CPU 两种字宽均通过。正式 manylinux 发布仍需处理 `libzstd.so.1` 可移植性提示。

下文第 1–5 节是方案演进记录，尤其是“当前”限制和编译探针均以各自调研阶段为准。

## 首要验收：Benchmark Agent 能独立交付一个黑盒

**Hefra 提供静态多端口外部函数；Poseidon 是使用这套公开接口的适配实例。** 完成通用机制后，新增一个黑盒只能要求作者改动自己 `benchmarks/<name>/` 下的文件。既不需要加入 `apis/`、修改全局注册表或提交核心补丁，也不依赖其他 Benchmark。`apis/` 是可选的共享适配库，不是作者准入条件。目录发现不代表运行授权。

作者交付三样东西：逻辑契约（已有语义可复用）、按调用点的 `select(call, target)` 和本地可构建的实现，以及与原生路径对拍的用例。**显式自定义函数不要求作者写 FHE 子图匹配 Pass**；需要自动替换既有算子时再单独做匹配。静态指编译时已知端口数、每个端口的类型和大小、调用参数；不把运行期动态输出、任意 C++ 对象或未声明的别名纳入保证。Core 负责检查边界、安排存储与依赖；作者负责内部算法、私有资源、失败清理与数值对拍。

首个独立用例：在一个 Benchmark 内实现 `butterfly(x, y) → (x+y, x−y)`，两个输入是同类型 CT，两份输出直接交给原生运算。只使用本地契约、选择器和独立编译的 C 实现，不需要 Poseidon、密钥切换、额外设备库或新的内建 `butterfly` 操作。按[作者契约](../black-box-author.md)使用 `bench_<name>_` 符号和独立部署授权。C/CUDA 实现与 MLIR Pass 分开构建，若实现使用 `.cpp`，在本地 `hefra_ext.py` 显式列出应由 Hefra 编译的 Pass 源文件，勿把独立 DSO 自动编入 MLIR 扩展。

- 对不同输入分别核对两个有序结果与原生加减的每个余数；再检查原生消费者 `out0 − out1 = 2y`。只测 `out0 + out1` 不能发现输出调换。覆盖 `x == y` 的重复输入、多消费者、丢弃一个输出和失败不发布的情况。核对一次站点仅调用一次，构建时间不计入执行时间。
- 再用异形多端口校验 `CT + PT → 多个不同层 CT`、同一入口不同静态参数和多 rank。端口数与 rank 数独立，不为任何具体元数新增 VM 指令。
- 冻结同一接口后再接 `add_pair`、共享 PT 的 Batch、Hoisted Rotation 和真实 Bootstrap。逐个记录仅改适配器即可解决的问题，以及不得不修改通用接口的反例。不得为 Poseidon 加名称分支、私有密钥格式或内部调度策略。移除适配库后，独立 Benchmark 与原生编译路线仍须通过。

## 实验基线和审阅范围

实验分支 `feature/fhe-sideway` 从 `main` 的 `06a0f5c` 合入 `feature/u32-full` 的 `f635777`，合并点 `1e6918c`。审阅新功能用 `git diff 1e6918c...HEAD`，不将已经实现的满宽 u32 计入本次工作。核心不得依赖 Poseidon 源码或动态库；以本文列出的代表性算子验收，不以覆盖 `GpuEvaluator` 的全部重载为目标。

| 提交分组 | 审阅证据 |
|---|---|
| Benchmark 作者路径 | 只提交一个 Benchmark 目录内的契约、选择器、实现和对拍测试，能够独立运行且原生算子能直接消费其输出 |
| 数学工件 | 旧版 RNS、已定型 FHE、带明确签名的混合图可独立重载；拒绝篡改的跨层类型、逻辑密钥和契约 |
| 逐站点选择与下降 | 同图中一条旋转外调、一条原生；只有后者展开 KeySwitch。绑定失败不得静默回退；无适配包时原生图不变 |
| 多端口 ABI 和排程 | CPU 整数对拍、CUDA 离线排程和设备实测分别记录。覆盖异形端口、PT 槽、不同空 rank、错误同步和旧 ABI |
| 密钥规划与绑定 | 选择仅执行一次；可信端按计划置备密钥，服务端不带私钥；检查错密钥包、错 Context 和缺失资源 |
| API 接入层 | 可选子包独立构建；发行 Wheel 不含 Poseidon 依赖。无扩展、启用扩展和独立 Runtime 分别验收 |
| 实库互操作 | 先 `add_pair`，再 Rotate 和批量 Hoisting，再带 Variable P 的真实 Bootstrap。报告原生→外调→原生的解密误差、实际调用次数和设备内存峰值，不能用模拟结果替代 |

在合并点运行 `tests/test_stage1_native.py`、`tests/test_stage2_sync_host_buffers.py`、`tests/test_stage2_residency.py`：合计 61 例通过（含 CUDA 离线编译，非 GPU 真机验收）。本机单张 SM89，当前编译器仅声明 SM70/80，Runtime 严格匹配 SM。真机验收需要受支持的设备，不能通过伪写架构或关闭检查绕过。

## 1. 一个选择接口，不设后端模式

**自动发现决定能导入哪些代码，`select(call, target)` 决定这一次调用用什么，部署方决定允许运行什么。** 不加 `lowering="hybrid"`、`providers=[...]`、全局优先级或由模型指定的动态加载路径。即使多个适配库都已安装，导入它们也不应改变任何调用的实现。

保留 [现有绑定方式](../external-kernels.md) `kernel_bindings[(semantic_id, contract_sha256)] = select`。扩展的是可供选择的调用点和返回值，不是再做一个调度器。示意（`model.s1` 需用 `preserve_fhe=True`，`provision` 由客户端提供）：

```python
from hefra.api.poseidon import ops
from hefra.stage2 import ckks, NATIVE, compile_stage2_cuda

def select(call, target):
    if call.params['step'] in (1, -1):
        return ops.rotate.select(call, target)
    return NATIVE

compile_stage2_cuda('model.s1', 'model.hefra', hw_query='targets/1x_a800_pcie.toml',
                    kernel_bindings={ckks.rotate.key: select}, allow_research=True,
                    evk_content_ids=provision, residue_format='canonical_u32_le')
```

- 如果所有旋转都指定这个实现，直接传 `kernel_bindings={ckks.rotate.key: ops.rotate.select}`。用户编写的策略和适配库暴露的函数签名相同，可以直接组合。不支持就由适配库明确报错；若希望按能力分支，可在用户的 `select` 中先调用库提供的 `supports(call, target)`。
- `ckks.rotate.key` 是语义契约的二元组，不是厂商名。内建 FHE 站点没有绑定时维持原生展开；`NATIVE` 表示主动保留原计算。仅外部可实现的 `custom_call` 不存在原生展开，缺绑定或返回 `NATIVE` 必须报错。`None`、异常、非法 ABI、选定后布局不符都不是回退指令。研究态和数值证据独立检查。
- `select` 只接收与 IR 脱离的站点描述和目标，不修改 IR。内建站点也从已验证类型投影出有序 basis 等端口信息；由 SDK 从 `call` 构造绑定，作者不手抄形状。选择结果经核心核验后固化，执行时不运行 Python。相同 key 的不同站点可以做不同决定。
- **识别子图和选择实现是两件事。** 单个 `rotate` 的 `KernelCall` 看不到另五个旋转。首版先让单算子和显式多端口站点使用同一选择接口。自动批处理时，由扩展的匹配逻辑提出候选，保留原子图，核心核对覆盖关系、逃逸值、端口映射与依赖；对候选仍只调一次 `select`。选 `NATIVE` 就保留原图。匹配不能把普通算子无条件改成不再有原生实现的必选 import。结构检查不能证明第三方二进制的数值等价。

### 对接库与构建边界

```text
apis/poseidon/                       # 建议的新可选层，和 examples/ 并列
  hefra_ext.py                       # 只向 Hefra 声明 Python 接口
  ops.py                             # select / supports、参数检查及编码
  bridge/                            # Hefra C ABI ↔ Poseidon C++ View
  Makefile                           # 作者侧独立构建、测试、发布
  dist/libposeidon_bridge.so         # 示例产物，不是 Hefra Wheel 内容
```

- 仅在 [layers.py](../../python-core/layers.py) 增加通用 `LayerSpec`，映射 `apis/<name>` 到 `hefra.api.<name>`，默认不启用、不随核心轮子发布。`ExtensionSpec(sources=(), python_sources=('ops.py',))` 防止桥接 `.cpp` 被当作 MLIR Pass 自动编译。`hefra --extra-ext apis/poseidon ...` 只提供源码构建可见性，不是调用选择。作者的 Makefile 预编译或安装独立产物；不在导入、模型编译或 Session 打开时隐式跑 Make。不要假设 Python 子模块旁会被复制一份 `dist/`。
- Poseidon 依赖 CUDA Runtime 等私有依赖，优先让服务显式加载受信桥接库并在同一个 Runtime 中预注册，编译期只绑定符号与站点参数。不要把这种 `.so` 当作符合嵌入镜像限制的宿主 DSO。**增加目录不等于获得注册权限**：当前 `_sync_host.py` 和 `runtime/src/bundle.cpp` 限定符号前缀，`_build/generate.py` 只为 `has_host_funcs` 生成 Python 内置 Runtime 的允许前缀，纯 Python 层不会入表。原型可用独立 Runtime 和既有合法 `ext_` 命名；内置 Runtime 要有显式声明和授权的通用办法，不能因导入 Python 而自动放行。
- 双方都可调整接口。Hefra 提供借用端口、布局、同步和错误契约；Poseidon 可在自己的库中公开 `add_pair_into` 一类 View 入口，不必依赖 Hefra 或改变原有拥有型 API。`gpu/gpu_evaluator.cpp:2961` 的 `add_pair` 准备目的地后，快路径实际调用 `gpu/gpu_elementwise_handler.cpp:1417` 的 `add_or_sub_ciphertext_pair`，已接受四份只读 View、两份可写 View。桥接层负责建立匹配的参数表和 View；不能跳过原 evaluator 的前置检查。首测限定单卡、连续、相同有序 Q、兼容 u32 表示，逐余数对拍。逐点模加无需解释 NTT 坐标对应的根；这不代表旋转、换基或 Boot 可以免转换。

### FHE 的分叉点与批处理用例

同一份模型，用户仍写普通 `fhe.rotate`，不必把每个算子手工改成 `custom_call`。例如：

```python
from hefra.dsl import fhe, fhe_func

@fhe_func(logN=3)  # 仅用于小环编译探针，不是 GPU 参数
def graph(x: fhe.Ciphertext, y: fhe.Ciphertext):
    return tuple(fhe.rotate(v, s) for v in (x, y) for s in (1, 2, -1))
```

在原生 MLIR 上用 N=8、3 个 Q、2 个 P、2 个 digit 的测试目录实测，Gate 1A 后是 6 个 `fhe.rotate`，`convert_fhe_to_rns` 后是 108 个 `rns.*`（均不计返回，未经 Stage 2 优化）。这些数字是 IR 规模，不是 GPU 启动次数或加速比。**在拆成多项式之前**就能看出两个同层源共享同一有序步长集合。预期直接生成一个 2→6 的 Flow 调用：

```text
%a, %b, %c, %d, %e, %f = flow.buffer_call(%x, %y)
    {semantic = "ckks.rotate_batch@1", steps = [1,2,-1], ...}
# output[source * 3 + step_index]，按输入顺序，再按 steps 顺序
```

这里的 `flow.buffer_call` 是 IR 简写，实际步骤参数在有序站点表中。一次进入 C 入口，调用 `GpuEvaluator::rotate_many_hoisted_batch`；Poseidon 内部可以分块，不能因此宣称只发了一个 CUDA kernel。匹配必须核对 SSA 来源、相同参数层、执行设备、直接 Galois key 和合法步长，保持外部结果顺序。零步走恒等，不塞入要求非零步的 many 接口。合并前检查无依赖环，所有逃逸值都成为结果，不能丢掉多消费者或把不同版本的值混用。

```text
跟踪 → 展开配方 → level/scale 规划 → 验证已定型 FHE
                                         ↓
                                逐站点 select(call, target)
                                         ├─ 保留：FHE → RNS → 原生 Flow 调度
                                         └─ 外调：FHE → flow.buffer_call
                                                         ↓
                                           共用 Stream / HAL / VM / Runtime
```

- 插入点：[stage1/native.py](../../python-core/stage1/native.py) 的 `verify_fhe_crypto_contract` 之后、`convert_fhe_to_rns` 之前。旁路跳过 **RNS 算术分解**，不跳过类型、数值、密钥身份、研究授权和部署验证。可以复用 basis/CT/PT 的描述；不应先展开全部 RNS 再反推 FHE 图。
- 原型直接在内存中消费已验证的 FHE。正式离线交付的 v2 保存逻辑图、Context、精确 scale bits、输入约束、常量摘要、逻辑密钥需求、研究标记和契约摘要，不把设备、共享库路径写进 Stage 1。v1 仍只接受 `program.rns.mlirbc` 等固定内容，不附加文件或放宽 Gate 1B。Stage 1 缓存与具体实现无关；Stage 2 缓存须区分最终绑定、站点参数和实现版本。
- 选择的单位从一开始就是调用点，不要求整函数由一家库覆盖。Stage 2 取得实际 target 后，在已定型 FHE 上完成选择，再只把保留的片段降到 RNS；同侧连续操作可合成一个调用。`fhe.region` 当前会提前内联，若要保留手工分区，需在内联前记录边界，或在定型后按 SSA 匹配。不可静默回退。
- v3 两条入口共享同一个 Flow op：已定型 `fhe.*` 的直接选择；原有研究态 `rns.opaque_call` 的 Buffer 绑定。保留原 `flow.extern_kernel` 的单次设备 launch 语义和顶层 `flow.ext_call` 宿主编排语义。不能用只声明输出类型的 `fhe.custom_call` 冒充已验证的 `fhe.bootstrap`；Boot 需显式、受限的 profile 契约与门禁，缺数值证明时保持 `Unknown`。

### 原生 `FHE → RNS → Flow` 如何与外调共存

保持一份 MLIR SSA、一套类型转换和一份后续排程。**所有跨算子的值都做端口降型，只有选择原生展开的算子才做 RNS 算术分解。** 这里的 `!rns.ct` / `!rns.pt` 是宿主图上描述值的类型，不是要求执行 RNS 算法的指令。`PortConverter` 用 `basis_at_level[level]` 得到有序基，保留 Context、密文 Keyset/分量数、精确 scale 并明确 NTT 域。降型本身不分配或复制内存。

以 `rotate(x, 1) + rotate(x, 2)` 为例。选第一个旋转外调、第二个旋转和加法原生。以下为简写，`%x` 与 `%a` 是整密文，`%b0`、`%b1` 等为多项式：

```text
%a       = flow.buffer_call @rot1(%x)              // 无 Hefra KeySwitch 展开
%x0,%x1  = rns.ct_unpack %x
%b0,%b1  = ... switch-first KeySwitch + automorphism(step=2) ...
%a0,%a1  = rns.ct_unpack %a
%c0      = rns.poly_add %a0, %b0
%c1      = rns.poly_add %a1, %b1
%out     = rns.ct_pack %c0, %c1
```

1. **先决定站点，再跑转换。** 在定型图上一次性记录站点、原始输入/输出 SSA 对应、静态参数和选定的实现。不要在 MLIR pattern 尝试或回溯中重复执行 Python `select`。外调未选中时，原有 FHE 操作保持原样；外调选中后不可再次匹配其内部操作。
2. **一次转换整张图。** 早期探针曾使用临时 `func.call`，实际实现由 [_native_fhe.py](../../python-core/stage2/_native_fhe.py) 为绑定的内建站点建立临时精确契约，复用 `fhe.custom_call → rns.opaque_call`。现有 [ConvertFheToRns.cpp](../../src/Transforms/FheToRns/ConvertFheToRns.cpp) 已经转换函数签名、调用和返回，普通节点继续用 Arithmetic / LevelAndScale / KeySwitch patterns。 [Lowering.cpp](../../src/Transforms/FheToRns/Lowering.cpp) 的 `unpackCiphertext` 会直接复用上游 `ct_pack` 的分量；遇到外调结果则生成 `ct_unpack`。反向边上，外调读的是完整 CT，因此其依赖的 `ct_pack` 仍有使用者。不能把每个原生算子封成独立子函数或强制每条边落地。
3. **兑现站点并消除临时符号。** 用已核验的站点表逐个替换临时调用：同步多端口 → 新 `flow.buffer_call`，符合单核 ABI 的设备实现 → `flow.extern_kernel`。不重跑 selector。原生部分继续执行 `simplify_rns`、目标相关的优化和 `hefra-flow-fuse-pointwise`。不能假设此时已有纯 Flow 宿主图：当前 [FlowFusePointwise.cpp](../../src/Transforms/FlowFusePointwise.cpp) 只把合适的逐点表达式提取成 `flow.executable` + `flow.dispatch`；[to_stream](../../python-core/stage2/_native_stream.py) 的 `_entry` 还会为其余支持的 RNS 计算原语构造 executable。第一版保留这个分工，单独给新站点加读写集与完成依赖，无需先重写全部 RNS→Flow。将来若需要替换单个 NTT 等，可在 RNS 层给该语义独立的绑定键，不能把 FHE 选择重复应用到其分解步骤上。
4. **验证和工件分开。** 老 `.s1` 的 RNS 路线不变，不从 RNS 反推原始 FHE。新工件重载时独立验证定型 FHE；转换后复用原生基、域、digit 来源、EVK 方向及常量检查，另验外调站点和原图对应、输入输出、授权、数值状态。C++ `applyFullConversion` 和内置 RNS verifier 接受类型合法的 `func.call`，但 Python `function_layout` / `finish_templates` 仅接纳已注册的 Route A 临时声明，磁盘 `_scan` 也不接受任意调用。必须有专用的内存中间态校验，不能伪造 Route A 声明、放宽磁盘白名单或把占位符发布出去。最终按实际原生 `evk_ref` 决定 Hefra 参数挂载；外调仍需对应自己的密钥材料。

**编译探针**：N=8、3 个 Q、2 个 P、2 个 digit，真实 Gate 1A 后用临时私有签名模拟第一个站点，直接跑 C++ `hefra-convert-fhe-to-rns`、`hefra-flow-fuse-pointwise`，两步均通过 `module.operation.verify()`。全原生时有 2 个 `key_switch_inner`、`ks0.rot.5` 和 `ks0.rot.9`；占位后只剩 1 个 `key_switch_inner` 和 `ks0.rot.9`，临时调用得到 `!rns.ct → !rns.ct`，直接使用者为 `rns.ct_unpack`。两次融合后宿主图末尾均有 2 个 `flow.dispatch`。这验证了跨边界类型连接和原生展开，不是对新 Flow op、工件重载、密钥正确性或 GPU 执行的验收。

### `.s1` 是可继续下降的数学工件

v2 只保存一份权威 `program.mlirbc`，可为已定型 FHE 或带已验证私有取负体的混合图，纯 RNS 继续用 v1。由 IR 决定还有哪些工作，**不是让用户配置路线**。旧版 `program.rns.mlirbc` 继续按旧规则读取。优先保留还要按目标选择的 FHE 操作；已展开的 RNS 部分只能从当前粒度继续优化，除非保留了可验证的原始语义。一般不需要同时保存两份完整图。

- 对混合 IR，建议只放行明确边界：例如 FHE 主图引用带有逻辑契约的私有 RNS 子函数，输入输出经 `PortConverter` 后须与子函数逐项相等。重载检查上下文与类型、调用目标、禁止递归或任意外部符号、各层内部规则、常量和密钥需求。若无法证明子函数实现了声明的数值语义，不得仅凭签名延续 `Verified`。禁止将任意 `unrealized_conversion_cast` 当成数学等价证明。
- 本地探针：`rotate(x, 1) + neg(x)` 定型后单独写入 MLIR 字节码，在新 Context 读取、重做 Gate 1A、继续转 RNS 成功。第二次将 `neg` 预先展开为同模块私有 RNS 函数，主图保留 FHE 操作和有类型的调用占位。新 Context 重载后，C++ 转换剩余 FHE，实测站点签名与 RNS 函数相等；探针手工内联及折叠一次 `ct_unpack(ct_pack(...))`，通过 C++ RNS verifier，通用 MLIR 文本与整图原生下降一致。此为 v2 落地前的字节码机制验证；当前发布/重载协议见 [_native_planned.py](../../python-core/stage1/_native_planned.py)。相反，直接用临时 cast 混接虽能读写，但现有 Gate 1A、1B 和完整转换均拒绝该例。

### EVK：选择决定谁要密钥，客户端生成，服务端装载

示例 `rotate(x, 1) + rotate(x, 2)`。`.s1` 可知同一个 `ks0` 上有两次逻辑旋转，但不能预设一定要生成两份 Hefra 格式的密钥。第一个站点选择外调、第二个原生后：

| 阶段 | 原生 step=2 | API step=1 |
|---|---|---|
| Stage 2 规划 | 从存活的 `rns.evk_ref` 导出 `ks0.rot.9`（仅 N=8 示例） | 适配包根据已选站点和参数生成对该包有意义的密钥请求，例如这个层的直接旋转 +1 |
| 可信客户端 | 用应用秘密多项式 `s` 生成 Hefra EVK，得到文件、内容 ID 和挂载 | 将同一个 `s` 在 Poseidon Context 中正确表示，生成其 GaloisKeys 并持久化；不能只对齐 seed 或 `ks0` 名字 |
| 静态绑定 | 沿用 `evk_content_ids` 与 PARAM_INDEX | 部署方将受信模型、实现、配置、实际密钥集身份及 API 密钥包摘要绑定，不把秘密或本地路径写入 IR |
| 执行服务 | ParamStore 加载、按需投影到 GPU 槽 | 适配库验包、上传、构造长期 Engine，注册回调及 `user_data`；回调借用 CT，并从 Engine 查实际密钥 |

先规划再绑定可作为两个内部步骤，中间输出可交给离线客户端的需求清单；不再次执行 `select`。选完才知道需要哪一种材料，而旧 `compile_stage2` 在生成参数表时就需要原生 EVK 摘要。API 包首期由作者管理，无需通用私有资源调度。当前注册作用域为进程而非 Session；第一版不同客户隔离进程。v2 回调不接收 `step`，故不要让它猜调用点；多步共用同一入口需要已绑定的站点参数。Boot 按同样方式对外只请求一个 profile，包内多组 P、旋转、重线性化和切换密钥由作者展开；Poseidon 现有构建器中生成密钥与上传交织，需要分离离线导出和无私钥加载。

## 2. Poseidon 接口分类

直接适配 `gpu/gpu_evaluator.h`。`runtime_api/poseidon_gpu_api.h` 的 `compute()` 只返回一个 `Value`，并带有自己的设备、执行计划和资源管理；可参考其检查，不引入第二套调度器。Boot 只接真实同态实现，不使用 `DecryptReencrypt`。

下表的输入输出只数图上值，`C2/C3` 为两/三分量密文，`T` 为已编码明文，`B` 为 batch 大小，`K` 为步长数。矩阵若为图上权重必须保留内容身份；预处理后的私有格式可由实现持有。

| `GpuEvaluator` 方法族（`gpu/gpu_evaluator.h` 行号） | 图上端口 | 对选择器或适配器的要求 |
|---|---|---|
| `add/sub/negate`、`add_plain/sub_plain/multiply_plain`（468–508） | `C,C→C`、`C→C`、`C,T→C` | 区分 PT 与 CT，检查有序基、分量、scale 关系；相同只读输入可重复 |
| `multiply/square`、`relinearize`（552–573、788） | `C2,C2→C3`、`C2→C3`、`C3→C2` | 乘法产生乘积 scale；relin 使用对应的私有 key。中间 C3 有其他使用者时不得吞掉 |
| `*_q_prefix`、`multiply_plain_sum_q_prefix`、`add_sub_q_prefix`（509–542、564、1095） | 不等 Q 的 `C,C→C`；`k×(C,T)→C` | 必须真前缀或相等，不只比 limb 数。sum 支持 1–4 项、公共 PT 层、产品 scale 对齐；累加器旧值是显式输入 |
| `drop_modulus`、`rescale[_x2/_many/_dynamic]`、`relinearize_rescale_x2_hybrid`（574–603、723、806） | `C→C'`、`C3→C2'` | 区分投影与除模。按实际丢弃素数和舍入规则决定可否融合。`dynamic` 只在给定 scale 和素数链能静态确定结果时外露 |
| `add/sub/multiply_pair`、对应 `*_batch`、`square/relinearize/rescale/conjugate` 的 pair/batch（604–721、793–827、960–983） | `4→2`、`2B→B`、`B→B` | 冻结 lane 对应关系，检查各 lane 的对齐和调用上限，不能只验证第一对 |
| `multiply_plain_pair/batch`（653、669） | `B C + 1 T → B C` | 共享同一 PT，不创建 B 份权重；PT 读依赖直到整次调用完成 |
| `rotate/conjugate`、`rotate_many_hoisted[_batch]`（836–910） | `1→1`、`1→K`、`B→B·K` | 有序有符号 steps、直接 key、格式与层级；`_contiguous` 是物理输出选择，不是新数学功能 |
| `multiply_by_diag_matrix_bsgs*`、`dft*`、`giant_reduce_q_groups*`（997–1093） | 通常 `C→C`；可有一组输入 | 大矩阵、QP 对角线、giant steps 和预计算表以受信 profile/权重身份绑定；原始批指针仅在实现内部使用 |
| `coeff_to_slot*`、`slot_to_coeff*`、`eval_mod_high_precision_pair`（1106–1161、1276） | `1→2`、`2→1`、`2→2` | 固定 real/imag 顺序、阶段 scale、层级、DFT 矩阵、±i 明文与工作区；不能把任意两个 CT 当成匹配的实虚部 |
| `bootstrap`、`bootstrap_manual_projections`、`bootstrap_*` 子阶段（1170–1266） | `1→1`、实验性 `1→2` | 声明输入域、实际输出映射、升层和精确 scale；前期整个 Boot 是一个站点。内部任意改 scale 或 ModRaise 不是通用 FHE 操作 |
| `rotation_hoist/rotate_from_hoist`、baby cache、`*_inplace` / `*_accumulate`、`ntt_fwd/inv`、`switch_key` | 不直接导出为普通同 keyset CT 调用 | Hoist 和缓存依赖源版本及所有权，放在同一次调用内；in-place 只用于独占私有副本。若要跨调用传递 hoist、改变 keyset 或公开 coeff 域，需单独类型、寿命及验证契约 |

`bench/manual/llama/source_ops.hpp` 中已经有按形状选择 pair、Q-prefix 和 fused relin 的调用实例。可借鉴前置条件，不应把 benchmark 当作运行依赖。

## 3. 首期通用接口：静态 M 输入、N 输出，而非逐算子扩 ABI

| 类别 | 例子 | 处理方式 |
|---|---|---|
| 动态值 | CT、PT、共享输入、多个不同层结果 | 有序输入/输出端口；在编译期固定数量、类型、大小和布局 |
| 调用点常量 | `steps[]`、目标 Q、rescale 数、整数乘数、profile 标识 | 校验类型、范围、顺序和长度，写入已授权的站点记录并绑定摘要，不传 Python 对象或主机指针 |
| 实现私有状态 | 对应密钥的 evaluator、预上传矩阵、逐层 P、scratch | 作者预注册，按模型/密钥身份/设备关联。不能跨调用保留借用指针；共享 workspace 要串行或隔离 |

**站点不是 symbol。** `rotate(x,1)` 和 `rotate(x,-1)` 可用同一入口和相同端口类型，但必须拿到不同参数。v2 没有参数块；v3 使用受模型摘要保护的站点记录，向回调传只读 canonical JSON，默认 `call.params`，允许作者在 `ports(params=...)` 整体替换。`params_size` 最多 65536 字节。私有包应另行审批。不要为每个 step、每层和每份权重创建新 VM import。

- **Flow**：站点保存逻辑语义/契约摘要、输入输出独立类型、实现绑定、配置和布局。普通 FHE 算子的结果从已验证 SSA 取，不让 selector 重推类型。对显式黑盒补足精确输入、输出 basis/scale 和跨端口规则。当前 `CustomContract.infer()` 不接 `params`；`steps` 决定输出数时须在定型前特化，且重载时核验，不能只在 selector 中检查。
- **Stream/HAL**：对每个输入做读集与最后使用分析，每个输出有独立 def、大小、存活区间；允许 `f(x,x)`，禁止输出与任意输入或其他输出重叠。单个站点一次提交、一个完成点；即使某个输出未使用也要按已绑定签名交付有效目的地，除非重新选择了另一个合法签名。一个结果失败时不发布任何结果。
- **ABI v3**：保留 VM 的 `site/wait/signal` 调用方式及作者端两份只读 List，分别扁平化输入、输出的 `[port][rank]`。上下文提供 `inputs[]/outputs[]` 描述和按方向、端口、rank 查询的 `get_shard`。每个描述包含 `ncomp`、`basis_count`、`scale_bits`、有序 basis/moduli。`ncomp=1` 为 PT，2 或 3 为 CT。N、dtype、rank 数是调用上下文公共字段；全 Plan 同字宽，端口为 NTT 域。空分片独立存在，不能要求输入空则输出也空。先校验计数上限、乘加溢出、分片覆盖、stride、只读性、跨度与别名；不靠 VM 为每个分片增设寄存器。保留 v1/v2 解析和限制。
- **物理端口不是公开模型 I/O**：内部 2→6 可以继续被 GPU 消费。现有 `build_vm` 要求公开输入等长、返回总量 ≤64 MiB，还有限制寄存器数；`_native_runtime.py` 按公共 `ncomp_in` 切分多卡输入。例如 N=65536、Q31、C2、u64 下 3 个结果共 93 MiB，不能直接用现有公开返回接口验收。先在图内消费或用小参数测；若要完整公开大批异形输入输出，另改 HIM1、输出预算和 runner，不让这个限制变成内部调用上限。

## 4. 除端口以外的工程工作

1. **明文参数读依赖**。`InputRule.exact` 或 `same_as` 约束待定型的 encode，不静默修复已有的输入。PT 可能在 arena，也可能在 ParamStore 的 slot/slab；不能把两者都当作 `root(0)`。实现对 slot 中的值调度 `rns.pt_unpack`，显式物化到 arena，等待对应版本加载并阻止提前覆盖。
2. **密钥接口**。在 RNS 之前分叉，原来靠 `rns.evk_ref` 提取的正常 rotate/relin/conj 需求也要从已选 FHE 图导出。区分逻辑需求与实际密钥材料。原生段沿用 Hefra EVK；Poseidon 段由外部服务提供专用密钥包和预处理资源，核对同一实际应用密钥、方向、Galois 元素、格式、Context、P 分组和摘要。混合模型可能要两套材料，不能直接 reinterpret Hefra EVK。`gpu_bootstrap_profile.h` 要求安装 `level_parameters`；`poseidon_gpu_api.cpp:1569` 的 profile 重载只转发 data 和 keys，不能假设它已代做 `adopt_level()`。离线密钥准备和服务端加载必须分离，服务端不依赖 SecretKey。
3. **物理表示与所有权**。`GpuCiphertextData` / `DeviceVector` 是拥有型对象，`rotate` 等路径会重新分配并 move 输出。首版在设备上显式导入/导出，按真实 stride 处理；不能把 Hefra arena 指针塞进拥有型对象。Poseidon `GpuWord` 是 u32。合并 [完整 u32 支持](u32-primes.md) 后，实测 `relu_precision_fixture.txt` 的 50 个 Q 和 25 个 P 均通过 Hefra `validate_basis(65536, basis, 4)`，包括 51 个超过 30 位的素数。优先测试 u32 端口；这只验证字宽、素性与 NTT 模数条件，不代表通过安全预算、内部算术范围和表示兼容性检查。两边 NTT 选根也不同，须按素数转换并做往返测试。只在表示兼容且函数接受非拥有 view 时才声称零拷贝。
4. **Scale 和 Q 目录**。`level` 是 Hefra 目录索引，Poseidon 用 `q_count/parms_id`；用实际有序素数映射，不写死 `level+1`。例如以 Q2 为底逐素数扩展时 Q6/Q31 是 L4/L29。`rescale_x2` 和 fused relin 使用一次除以两素数乘积，而两次单素数 rescale 逐次舍入。以输入 scale `2^100`、末两素数 `1071513601,1070727169` 为例，顺次除得 `0x1.01412f385daa1p+40`，一次除得 `0x1.01412f385daa2p+40`。不能只凭层数匹配就融合。Q31/scale40 后普通平方再除一个约 30-bit 素数得到约 scale50，默认稳态带不一定接受；旁路不能替代模型的 scale 规划。
5. **执行边界与性能**。单卡 `GpuEvaluator` 为首个实现。某些 hoist 路径明确要求完整单卡分量；多卡必须显式支持布局或拒绝，不按 rank 重复调用。注册进程管理独立设备资源，按实际 CUcontext 运行，成功/异常均等自己提交的流完成再返回。不放宽嵌入 DSO 对 `libcudart`/私有依赖的限制。每个小算子都转两遍 NTT 表示并同步会放大开销；应支持同一站点执行多步，让内部临时值保持 Poseidon 格式。分别统计导入、执行、导出、同步和私有显存峰值。
6. **目标选择**。当前 `_native_hw.select_target` 在选择黑盒之前就对完整 Q/P 目录、字宽及 SM70/80 做校验。先在已有支持的设备上验收；以后若允许纯外调模型使用其他 SM 或表示，应独立声明 provider 能力，并确认仍在运行的初始化、编码、传输或原生算子都支持该目标，不可直接放宽全局校验。

## 5. 改造前阻断点与原始验收顺序

本地编译探针（无 Poseidon 执行）：用显式 `result_types` 和 Route B 注册，`4 CT→2 CT`（含重复输入）、`1 CT→12 CT`、`2 CT+1 PT→2 CT`（输出 Q3/Q2）均可生成 `.s1`、重载并通过 `module.operation.verify()`；`compile_stage2_cpu` 在调用 selector 前统一拒绝 `expected one ciphertext and one identical result type, no EVKs`。省掉 PT 的显式 level/scale 则在 Stage 1 报 `encode needs a fixed or consumer-constrained level and scale`。这些探针只证明结构，不证明精度或设备执行。

| 顺序 | 首个可验证交付 | 主要落点 |
|---|---|---|
| 1 | CPU 测试实现一次完成 4→2、1→K、2 CT+PT→异形双输出。查重复读、多消费者、未用输出、错误退出、旧 ABI | `_native_external.py`、`_sync_host.py`、`_native_stream.py`、`_native_hal.py`、`_native_vm.py`、Stream/HAL op、`ExtFunc.h`、standalone 头、`bundle.cpp`、`c_api.cpp`、`vm.cpp` |
| 2 | 同一 selector 对两个普通 rotate 分别外调和保留原生；只有原生片段展开 RNS KeySwitch。检查同一 symbol 不同 steps 不串配置、所需 key 清单 | `stage1/native.py`、工件/缓存验证、Flow op 与 verifier、FHE 分区与匹配、Stage 2 绑定 |
| 3 | CUDA 单卡真实 `GpuEvaluator`：先 `add_pair`，再共享 PT、六个普通 rotate 匹配为一个 2→6 的 `rotate_many_hoisted_batch`、`multiply→relinearize→rescale`。同一进程切换输入重跑，验证中间结果仍可被原生算子消费 | `_native_multigpu.py`、`_native_async_{schedule,stream,hal}.py`、`stage2/native.py`、参数槽依赖、独立 Poseidon adapter |
| 4 | 两卡异形和空分片、共享 PT 被预取覆盖负测；全 Boot 原生同态执行后接普通算子。对拍 Poseidon 直接调用，检查消息域、误差、分量、Q 和 scale bits | 布局和资源验证、Boot profile 准入、密钥离线置备、设备实测 |

先以两个不同 step 的普通 rotate 验证同一 selector 能为一个站点选择外调、另一个保留原生；先用显式 4→2 的 `add_pair` 验证实库对接，再把批旋转匹配和真实设备执行合起来。不要以“多输出模型能返回”“编译出一张 Flow 图”或“跑通一次 Boot”代替上述证据。
