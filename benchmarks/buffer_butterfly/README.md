# Buffer butterfly：一个目录交付 2 CT → 2 CT 黑盒

这是**正确性基线**，不测速度。`N=8`、CT2、NTT 域、三个有序 Q limb、scale 为 `2**40`；每份密文有 48 个余数。`test-only-ternary` 仅供小环测试。输入是构造的规范余数，不是一次加密/解密实验。Route B 的 `NumericWarning: Unknown` 是预期结果，不构成 CKKS 数值证明。

- [`run.py`](run.py) 的 `stage1` 用 `CustomContract`、两个保型 `OutputRule` 和 `CustomCall(contract, 'B')` 生成普通 RNS `.s1`。图中没有设备、路径、密钥切换或新内建算子。`compile_model` 只在 Stage 2 用 `(semantic_id, sha256)` 绑定；`select` 核对上下文、静态参数、相同端口和目标后，返回 `SyncHostFunction.ports(...)`。两个编译阶段都显式允许研究调用，检查 `module.operation.verify()`、计划中的两个 v3 站点和原生 dispatch。
- [`butterfly.c`](butterfly.c) 是独立 C11 DSO，唯一导出 `hefra_host_executable_query_v3`。每站点只进一次 `run`，从只读输入列表和预分配输出列表分别按 `(port, rank)` 查询。按各自字节步长搬运有效行，空 rank 不解引用；以 `limb_indices` 还原全局位置，按该位置的 `moduli` 算术，不拿 basis ID 当模数。u32 先扩宽，u64 用 `<2**60` 的素数；减法先加 q 再减。CUDA 版显式借用 `CUcontext`、核对设备 ordinal、通过 Driver API 在 CPU 中转计算，写回后同步并弹出上下文，失败路径也一样。没有隐式 gather、设备算术加速承诺或 `libcudart` 依赖。
- [`verify.py`](verify.py) 生成输入和 Python 整数 oracle。首站点返回 `s=x+y, d=x−y`，原生算子计算 `s−d`；次站点以同一个 `d` 填两个端口，只使用其和。模型按顺序交付 **`s, d, s−d, butterfly(d,d)[0], x+y, x−y`**，最后两项是原生参考。逐个分量、limb、系数核对 `(x+y, x−y, 2y, 2(x−y), x+y, x−y) mod q`，包含 `0, 1, q−1` 和 `q=4255252481`；交换两个输出会失败。

## CPU 与独立构建

以下在源码树根目录、已准备好原生 Hefra 的 Linux x86-64 / AArch64 环境运行，需要 `cc`、GNU Make 和 `readelf`。

```bash
b=benchmarks/buffer_butterfly
export HEFRA_JOBS=4
.venv/bin/python "$b/run.py"
.venv/bin/python "$b/run.py" --bits 64
```

默认先在临时目录执行 Make，再编译模型，执行前删除临时 DSO。也可明确分开构建与选择，传入预编译镜像：

```bash
make -C "$b" cpu BITS=32
.venv/bin/python "$b/run.py" --bits 32 --image "$b/build/cpu-32.so" --export "$b/build/pack-cpu"
```

`SDK_INCLUDE` 默认指向仓库的 `include/`，可改为含 `hefra/ExtFunc.h` 的 SDK include 目录。`.c` 不会被当成 MLIR 扩展；没有 CMake 修改或跨 Benchmark 依赖。DSO 只在作者构建步骤编译，不在导入、selector 或 Session 打开时编译。

## 离线 CUDA 导出

编译机需要有 `cuda.h`、Driver stub 和支持目标 SM 的离线工具链，不需要 GPU。原生减法等设备算子由 Hefra 编译；作者 DSO 是宿主 ELF，不是 CUBIN。所有 `--export` 路径必须不存在或为空。

```bash
b=benchmarks/buffer_butterfly
export CUDA_HOME=/opt/cuda  # 按本机修改；可用 CUDA_STUB 覆盖 libcuda.so stub 路径
export PATH="$CUDA_HOME/bin:$PATH" HEFRA_CUDA_KERNEL_DIR="$PWD/runtime/cuda" HEFRA_JOBS=4
make -C "$b" cuda BITS=32
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$b/run.py" --backend cuda --bits 32 \
  --image "$b/build/cuda-32.so" --target targets/1x_a800_pcie.toml --export "$b/build/pack-sm80"
```

也可省略 `--image` 让作者脚本先构建对应位宽的镜像。`targets/2x_v100_pcie_staged.toml` 可检查短 rank，`targets/4x_v100_pcie.toml` 可检查空 rank（需支持 SM70 的工具链；部署还须满足计划的 P2P 条件）。离线导出成功不等于 GPU 真机通过。部署端必须匹配模型 SM 和宿主架构，不能用 SM89 冒充 SM80。

## 独立 Runtime 验收

导出目录只有 `model.hefra`、`verify.py` 和发布端生成的 `approval.json`。**先审核并通过可信渠道分别交付验证脚本及批准记录**，不要把未经认证的模型旁的 JSON 直接当成批准。批准记录固定整包 SHA-256、目标、字宽、rank 和入口；允许列表写在验证器中，授权包括 `bench_buffer_butterfly_run`，不从模型提取。原生代码必须受信任，目录发现不是运行授权。

部署机只需要 Python 3.10+ 标准库和同版本的 `libhefra_runtime.so`（CUDA 还需启用 CUDA 的 Runtime、真实驱动及对应 GPU），不需要原始 DSO、Hefra Python 包、源树或编译器。令 `PACK` 指向含已审核 `verify.py` 与 `model.hefra` 的目录，`APPROVAL` 为独立批准的 JSON 路径，`RT` 为对应 Runtime 绝对路径：

```bash
# CPU 包
python3 -IS "$PACK/verify.py" --runtime-lib "$RT" --approval "$APPROVAL" --allow-research
# CUDA 包：每个逻辑 rank 按计划顺序给一个完整 UUID，可用 nvidia-smi -L 查看
python3 -IS "$PACK/verify.py" --runtime-lib "$RT" --approval "$APPROVAL" --allow-research \
  --cuda-uuid "$GPU_UUID"
```

作者回调单线程，基准串行执行，不改变 Runtime 的工作线程策略。CPU 快检跑一次正常输入和一次失败注入；独立验证器在同一个 Session 内更换输入跑两次，再做一次失败注入。仅在验证时用进程环境变量 `HEFRA_BUTTERFLY_TRACE` 记录实际回调参数、`HEFRA_BUTTERFLY_FAIL` 令首站点写完两个输出后报错；核对后继没有运行，独立验证器还检查所有公开结果槽仍为 NULL。不要在同进程并发运行这些探针。不报告构建、导入、IR 解析、Pass 或执行耗时。
