# Poseidon GPU：可选的注册式 v3 适配器

这是研究用的单卡 CKKS 桥接，不是 Hefra 的默认后端。`hefra_ext.py` 只声明
`hefra.api.poseidon.ops`，不把桥接代码编成 MLIR Pass，也不会在导入、编译模型或
打开 Session 时构建、加载或注册第三方库。见[作者契约](../../docs/black-box-author.md)
和[绑定说明](../../docs/external-kernels.md)。

## 签名与选择

| `ops` 对象 | 输入 → 输出 | Poseidon 实现 |
|---|---|---|
| `add_pair` | `(a,b,c,d) → (a+b,c+d)` | `GpuElementwiseHandler::add_or_sub_ciphertext_pair`，`subtract=false` |
| `multiply_plain_pair` | `(a,b,p) → (a·p,b·p)` | `GpuElementwiseHandler::multiply_plain_pair`，共用一份 PT |
| `rotate` | `C2 → C2`，`{"step":1}` | `GpuEvaluator::rotate` |
| `relin_x2` | `C3(Q) → C2(Q[:-2])` | `GpuEvaluator::relinearize_rescale_x2_hybrid` |
| `hoisted_batch` | `B` 个 C2 → `B·K` 个 C2，`{"steps":[1,-2,3]}` | `GpuEvaluator::rotate_many_hoisted_batch`，先按源、再按步长顺序 |

```python
from hefra.api.poseidon import ops
from hefra.stage2 import ckks, compile_stage2_cuda

# model.s1 来自 compile_stage1(..., preserve_fhe=True)。
compile_stage2_cuda('model.s1', 'model.hefra', hw_query='targets/1x_v100_pcie.toml',
                    kernel_bindings={ckks.rotate.key: ops.rotate.select},
                    residue_format='canonical_u32_le', allow_research=True)
```

`select(call, target)` 返回无镜像的 `SyncHostFunction.ports`。只替换一部分普通旋转时，
在自己的选择器中按站点返回上述绑定或 `hefra.stage2.NATIVE`。`supports(call, target)`
只检查站点签名和目标，不保证部署或密钥可用；选定后不静默回退。成对和批量操作用
显式 Route B `CustomContract`，不是自动把多个 `fhe.rotate` 合并。完整例子见
[`tests/export.py`](tests/export.py)。

- 只接受单个 CUDA primary context、`canonical_u32_le`、NTT 域、同一有序 Q、同一密钥集。
  每个分量内各 limb 连续；支持子跨度及带填充的分量步长。只读输入可重复，输出不得重叠。
  逐点运算用非拥有 View 直接读写，接受 C2/C3；加法每对同型，乘明文要求精确的乘积 scale。
- 旋转仅 C2，要求 `0 < abs(step) < N/2`，`1 ≤ B ≤ 8`，`B·K ≤ 256`。每个步长须有直接密钥。
  一次批量回调不表示只有一次 GPU launch；当前不支持跨卡 Poseidon 求值。
- 融合 `relin_x2` 是显式自定义站点。把原生 `x*y` 直接传给 `ct3` 输入，输出必须是同一 Q
  去掉最后两个素数的前缀。scale 必须等于 `scale_in / float(q[-1]*q[-2])`，不是连续除两次。
  另有严格限定的手工 Boot 样例，见下文；它不是原生 `fhe.bootstrap` 的绑定。
- `bridge/profile.h` 检查 `N` 为 4096 到 65536 之间的二次幂，Q 至多 64 个不同素数。
  旋转和融合重线性化使用 HYBRID，`2 ≤ |P| ≤ 32` 且 `|P| < |Q|`；每个 Engine 绑定精确的输入 Q。
  这些是准入条件，**不是**所有组合的正确性或安全性证明。部署还需核验具体 Poseidon 版本、
  参数和应用安全预算。研究图的数值状态仍为 `Unknown`。

逐点模运算不依赖 NTT 评价点的排列。涉及换基或密钥的运算不同：初始化时逐素数求奇数 `a`，使
`ψ_Poseidon = ψ_Hefra^a`，在设备上置换 bit-reversed 奇数指数。`coordinates.cu`
按真实步长把两个或三个分量导入拥有型 `GpuCiphertextData`，在求值后逆置换到预分配输出。
该路径有设备临时存储和拷贝，不把借来的指针交给拥有型对象。

## 显式构建与部署

### 一键安装（源码仓库，非必需）

在 Hefra 仓库根目录执行，无需 `sudo`：

```bash
make -C apis/poseidon install
source build/poseidon/env.sh
# 可选：在获准使用的 GPU 上，只用安装好的头文件、库和客户端跑密文对拍
CUDA_VISIBLE_DEVICES="${APPROVED_GPU_UUID:?set APPROVED_GPU_UUID first}" make -C apis/poseidon check-install
```

需要 Linux、Bash、GNU Make、`flock`、Git、CMake ≥ 3.26.4、支持 C++20 和 OpenMP 的
CUDA 兼容主机编译器、CUDA Toolkit、NVIDIA 驱动，以及 GMP（含 gmpxx）和 OpenSSL 开发包。
从 `PATH` 中的 `nvcc` 定位 Toolkit，从 `nvidia-smi` 探测架构。无卡编译或混合架构主机请显式
传 `SM=70`（V100）或 `SM=80`（A800），选择支持该架构的 Toolkit（V100 用 CUDA 12.x）。
安装不执行 GPU 测试；`check-install` 另需 Python 3.10+ 和一张可用 GPU。它直接调用桥接库，
通过并不表示 Hefra Runtime 支持该卡的 SM；整条链路请用下文的 `check-session` 验证。

首次安装从 [Poseidon](https://github.com/mingerfan/poseidon) 浅拉取固定提交
`b37549293ca443a357929326dabc733f738a05f7`，使用随源码提供的 fmt、spdlog 和 RMM 依赖，
构建 `poseidon_gpu`、`poseidon_shared` 及本适配器。无需 CKKS Runtime 子模块。重复执行会
校验托管检出并复用 `build/poseidon/.build/` 的源码和增量构建，不跟随上游分支更新。
只在显式 `install` 时获取源码；标准 Hefra Wheel、默认构建和其他 Benchmark 不依赖它。

- `lib/libposeidon_bridge.so`（`$POSEIDON_BRIDGE`）与 `lib/libposeidon_shared.so` 放在一起；
  `bin/poseidon-prepare` 是可信客户端，`include/` 有服务 C 头文件和 Hefra ABI 头。
- `env.sh` 只影响当前 Bash 及其子进程，设置 `PATH`、`LD_LIBRARY_PATH` 及下文构建/测试用的
  `POSEIDON_*`、`CUDA_HOME`、`SM`。新终端需重新 `source`。不生成密钥、不自动注册或授权。
  在源码环境中导入 Python 选择器仍需 `hefra --extra-ext apis/poseidon ...`。
- 可用 `PREFIX=/absolute/path` 改安装位置（相对路径以 `apis/poseidon/` 为基准，路径不要含空格），
  `JOBS=4` 控制并行度，`CMAKE=/path/to/cmake`、`CUDA_HOME=/path/to/cuda` 选择工具链。
  一个前缀同时只安装一套库，切换工具链或部署多套版本时建议用不同前缀。
- `POSEIDON_REPO` 可指向含固定提交的 Git 镜像。在未激活其他安装的终端指定 `POSEIDON_SRC` 则使用受信本地源码，
  跳过 Git 下载和版本校验；额外指定 `POSEIDON_BUILD` 会直接复用已构建的上游库和生成头，
  不改写该构建树。自备版本须自行确保 ABI、架构和依赖匹配。此处不是 ResNet20 Superopt 安装器。

```bash
# 离线：源码含完整 third_party/，仍由安装器构建上游库
make -C apis/poseidon install POSEIDON_SRC=/path/to/poseidon SM=80 JOBS=8
# 或使用已有的 ABI 匹配构建，非系统 spdlog/fmt 前缀可通过 POSEIDON_DEPS 指定
make -C apis/poseidon install POSEIDON_SRC=/path/to/poseidon \
  POSEIDON_BUILD=/path/to/poseidon-build POSEIDON_DEPS=/path/to/deps SM=70
```

### 仅编译桥接库（不安装）

已有兼容的 Poseidon GPU 源码、`libposeidon_gpu.a`、`libposeidon_shared.so`、生成头文件
和 spdlog/fmt 时，也可在未激活 `env.sh` 的终端沿用原命令，不触发下载或上游构建：

```bash
export POSEIDON_SRC=/path/to/poseidon POSEIDON_BUILD=/path/to/poseidon-build
export CUDA_HOME=/usr/local/cuda SM=70
make -C apis/poseidon -j2
```

可用 `CPPFLAGS`、`LDFLAGS`、`LOGGING_LIBS` 指定私有依赖。产物默认在
`build/poseidon-sm$SM/`；生产服务需自行配置可信动态库搜索路径，固定桥接库及其依赖的版本。
不要将此依赖 CUDA Runtime 和 Poseidon 的库作为嵌入式宿主镜像提交给 Hefra。

### 密钥准备与服务注册

1. 在 Stage 2 的 `evk_content_ids(requirements)` 回调中用
   `ops.engine_request(requirements, context)` 获取 `degree, q, p, steps, keyset, context_id`。
   该函数只收集上表的五种实现；没有选中时返回 `None`。旋转密钥去重，站点参数及输出次序不变。
   选中 `relin_x2` 时另返回 `relin_p`（可由调用者显式指定），独立生成并审批另一份密钥。
   `requirements['evks']` 里的原生密钥仍需另外置备，并返回其逻辑名称到内容 ID 的映射。
2. **可信客户端**用加密输入所用的同一个秘密多项式生成密钥；不能复用 Hefra EVK 字节，
   也不能只匹配 seed 或逻辑 `ks0`。`poseidon-prepare`（仅编译时为 `build/poseidon-sm$SM/prepare`）
   从标准输入读取按系数顺序的恰好 `N` 个
   有符号 int8（`-1,0,1`），在 Poseidon Q/P 上做 NTT，生成并保存 Galois 或重线性化密钥。例如：

   ```bash
   poseidon-prepare 4096 4255252481,4255645697,4258922497,4260364289 \
     4261675009,4264427521 1,-2,3 galois.pkg < secret.i8
   poseidon-prepare 4096 4255252481,4255645697,4258922497,4260364289 \
     4261675009,4264427521,4265476097 relin relin.pkg < secret.i8
   ```

   此例参数仅用于测试。秘密输入不交给服务端。包由带版本、度数、有序 Q/P 的文本头和
   Poseidon 原生未压缩序列化组成，不保证跨上游版本兼容。将包的 SHA-256 与受信模型、
   服务实现、设备、Context 和实际应用密钥身份一起审批。不要把随未知包传来的摘要当成授权。
3. **服务端**显式链接或加载 `libposeidon_bridge.so`，按 [`bridge/service.h`](bridge/service.h)
   调用 `ext_poseidon_create`，传 CUDA 可见设备序号、Q/P、包字节及独立批准的 32 字节摘要。
   纯逐点服务可传空 P 和 `NULL, 0, NULL`。每个包一个 Engine。服务先校验摘要、上下文及 key 布局，
   再一次性上传，旋转密钥转为 inverse-pre-rotated 格式；服务不持有秘密、不解密。v3 端口
   本身不能证明来件实际由哪个密钥加密。
4. 在**打开 Session 所用的同一个 Runtime** 中调用例如
   `hefra_register_buffer_fn_v3("ext_poseidon_rotate", ext_poseidon_rotate, HEFRA_DTYPE_U32, engine)`，
   检查返回值为 NULL。其他符号与回调同名。仍需 Session 的显式 allowlist、研究授权、
   模型摘要及匹配的 GPU UUID。注册是进程级的，重复注册不能切换 `user_data`；不同客户或
   密钥集请隔离进程。保持库、Engine 和上游 RMM resource 存活到所有调用和 Session 结束，
   只在服务最终退出时调用 `ext_poseidon_destroy`。注册和调用示例见 [`tests/check.cpp`](tests/check.cpp)。

Engine 持有 primary context 引用、参数表、密钥及工作区。调用使用互斥锁和独立的非阻塞流，
返回前（含异常路径）同步并恢复先前上下文。`ext_poseidon_peak_bytes` 统计本 Engine 经
Poseidon/RMM 请求的峰值存活字节，不包含 Hefra arena、预留池容量或 CUDA 上下文总开销。

## 复测

```bash
# 选择获准使用的一张空闲 GPU；检查程序使用可见序号 0。
export CUDA_VISIBLE_DEVICES="${APPROVED_GPU_UUID:?set APPROVED_GPU_UUID first}"
make -C apis/poseidon check

# 单独构建 Hefra CUDA Runtime。导出可在具备 aot-cuda 和离线 CUDA 工具链的另一台机器完成。
cmake -S runtime -B build/poseidon-runtime -DHEFRA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_BUILD_TYPE=Release
cmake --build build/poseidon-runtime -j4
HEFRA_PROFILE=aot-cuda uv run --locked hefra --extra-ext apis/poseidon \
  apis/poseidon/tests/export.py build/poseidon-export targets/1x_v100_pcie.toml
make -C apis/poseidon check-session RUNTIME_BUILD="$PWD/build/poseidon-runtime" \
  EXPORT="$PWD/build/poseidon-export"
```

导出到新目录。跨机只需传 `model.hefra` 和测试用 `approval.txt`。`check` 使用公开 v3 结构
和测试的 `get_shard`，验证带填充分量、重复读、共享 PT、错误摘要/上下文、缺失/零步和重叠输出。
`check-session` 使用真实注册、VM、调度、GPU 和原生加减法；两次调用合计 2 个 `add_pair`、
4 个单旋转和 2 个显式 2→6 批旋转。`mixed.py` 另覆盖共享 PT 的实际 ParamStore 加载。

两个测试都使用 Python 3.10+ 标准库生成不同的非平凡 RLWE 样本，逐余数核对加减法；
仅测试客户端对旋转及后续减法解密，按每个 Q limb 恢复有符号误差，验证一致性并以
`||e||₁ / scale < 1e-7` 界定所有复数槽误差。测试使用固定公开秘密、非密码学 RNG、
`test-only-ternary` 和 `sec_level_type::none`；它们不是生产密钥管理或数值认证。
已测环境为 V100/SM70、CUDA 12.2、N=4096、4 个 32 位 Q 和 2 个 32 位 P、C2。

### 双向密钥互操作与共享 PT

```bash
PYTHONPATH="$PWD/tests:$PWD" HEFRA_PROFILE=aot-cuda uv run --locked hefra --extra-ext apis/poseidon \
  apis/poseidon/tests/mixed.py export build/mixed targets/1x_v100_pcie.toml
# 用可信导出端打印的 SHA-256。执行端需要 Hefra Python 模块和独立 Runtime；不需要编译器。
export LD_LIBRARY_PATH="$POSEIDON_BUILD:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
python apis/poseidon/tests/mixed.py check build/mixed "${POSEIDON_BRIDGE_BUILD:-build/poseidon-sm70}" \
  build/poseidon-runtime/libhefra_runtime.so "$APPROVED_GPU_UUID" "$APPROVED_SHA256"
```

跨机传 `model.hefra` 和 `store/`。两组真实密文分别走 Poseidon `+1` → Hefra `+2` →
Poseidon `+1`，仅 `ks0.rot.25` 挂入 Hefra。同一图中验证共享明文乘法、原生减法、
原生 C2×C2、外调 P3 融合重线性化降至 Q2 及原生取负。测试客户端分别按旋转多项式和
独立的负循环稀疏卷积对拍，逐 limb 检查解密误差相同并给出所有槽的上界。运行器中的
测试密钥和审批都由同一可信测试进程产生，不能照搬到不可信服务。

### 手工 Bootstrap：仅限可信研究进程

[图](tests/boot.py)声明 `poseidon.manual_real_sine@1`，并用 v3 参数绑定小端 Q50/P25
素数序列的 SHA-256。[桥](bridge/boot.h)仅接收匹配 ABI 的已上传 `GpuBootstrapProfile`，
逐层 `adopt_level` 后调用真实 `GpuEvaluator::bootstrap`。输入固定 N=65536、Q6、C2、
2⁴⁰，输出 Q31、C2、2⁴⁰。`project_real`、三段 DFT 和 EvalMod 决定实际映射，不是恒等函数。
没有解密再加密分支。测试端按 Poseidon 手工公式核对全部 32768 个槽，并用 CPU 评价点
匹配独立验证设备 NTT 置换。`tests/boot.cpp` 负责可信建钥、加密和解密；回调只收到
Profile、上下文和设备缓冲区。**当前还没有可移交给独立无私钥服务的 Boot 离线包。**

```bash
# FIXTURE 指向 Poseidon 的 Doc/analysis/resnet20_joint_chain_20260911/relu_precision_fixture.txt
PYTHONPATH="$PWD" HEFRA_PROFILE=aot-cuda uv run --locked hefra --extra-ext apis/poseidon \
  apis/poseidon/tests/boot.py build/boot targets/1x_v100_pcie.toml "$FIXTURE"
make -C apis/poseidon boot-checker RUNTIME_BUILD="$PWD/build/poseidon-runtime"
export LD_LIBRARY_PATH="$PWD/build/poseidon-runtime:$POSEIDON_BUILD:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
# 仅测试。将可信导出端的 Approved test arguments 按顺序放进 Bash 数组 approved。
python3 apis/poseidon/tests/boot.py --public-test-key | "${POSEIDON_BRIDGE_BUILD:-build/poseidon-sm70}/boot_check" \
  "$FIXTURE" build/boot/model.hefra "${approved[@]}"
```

使用全新导出目录。只在导出测试时复用 `benchmarks/_ckks_client.py` 生成原生 EVK；
`ops.py`、桥和运行时不依赖任何 Benchmark。输入 Q7 经原生乘明文和 rescale 到 Q6，
第一次 Boot 后原生 mod-drop、rotate、乘明文和 rescale，再次 Boot。两次调用共享一个
Session，分别验证第一次与第二次结果。`Performance` 配置不是安全配置：最高密钥模数约
2344 bits，超过 N=65536 的 1770-bit 预算。不得将这个研究结果当作生产安全或精度认证。
