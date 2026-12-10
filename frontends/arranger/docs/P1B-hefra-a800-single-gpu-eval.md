# P1B: `arranger` → `hefra` 单卡 A800 真密文端到端验证方案（Tier 1B CUDA）

- **阶段**：`P1B`（在 `R28a` 完成 Poseidon 侧 `pt_agent` → `arranger` 更名后执行）
- **前置基线**：
  - 本地桥接项目：`/Users/lhohy/Projects/hefra-arranger-bridge`（Tier 0 7/7 通过；Tier 1 CPU ELF 4 组 8 函数 8/8 通过）
  - 远端已构建 `hefra`：`lihaoyu26@dzeshell.hpccube.com:65032`（`$HOME/hefra-tier1/hefra`，已完成 `HEFRA_PROFILE=aot-cuda`、`HEFRA_CUDA_ARCH=80` 编译）
- **用户已批准范围**：
  - 在 `dzeshell` 集群上申请单卡 A800 进行短时自动退出测试（`dzagexclu12` 分区 `gpu9`，`--gres=gpu:1`，脚本结束后自动释放）。
- **明确边界**：
  - 禁止改动 `/Users/lhohy/Projects/Poseidon`（本方案只改 `/Users/lhohy/Projects/hefra-arranger-bridge` 与远端 `$HOME/hefra-tier1/` 仓库外构建目录）。
  - 禁止改动上游 `hefra` 源码（`/Users/lhohy/Projects/hefra` 及远端 `$HOME/hefra-tier1/hefra`）。
  - 禁止触碰 `qdeshell` 上的历史作业 `5475094`。
  - 禁止打印、提交或传输 SSH 私钥内容（私钥路径：`~/.ssh/lihaoyu26_dzeshell.hpccube.com_RsaKeyExpireTime_2027-03-10_16-37-46.txt`，连接选项 `-p 65032 -o PubkeyAcceptedAlgorithms=+ssh-rsa -o BatchMode=yes`）。
  - 禁止放宽原逐槽 CKKS 容差（`1e-5 + 1e-4|ref|`）或数学容差（`1e-12 + 1e-12|ref|`）；禁止 `git commit` / `git push` / 建 PR。

---

## 1. 目标

验证 `arranger` 导出的 `@fhe_func` Python 程序经真实 `hefra` **Stage 1（MLIR）→ Stage 2 CUDA（`1x_a800_pcie.toml`，`sm_80`）→ 独立 CUDA 版 `libhefra_runtime.so`（`run_cuda_bundle`）** 在单卡 A800 80GB 上完成真密文加密、执行与解密闭环，覆盖：
1. **Arm 1–2（与 Tier 1 CPU 同包直比 GPU 加速）**：已通过 CPU ELF 验证的两组 `128-bit-ternary` 导出包（`N=16384` Transformer 线性层、`N=32768` ResNet 卷积+激活块），并验证 CUDA 路径下 `encode_route="auto"` 对对称 ReLU 极小奇次系数的原生兼容（`_merge_plain=True`）。
2. **Arm 3–4（真实全尺寸 BERT-base Layer 0，0-Boot，`128-bit-ternary`）**：`T=128, D=768`、`multi_feature`（`gap=128`）、`slots=32768`（`N=65536`）的真实尺寸 `Linear768` 与 `Res+LN2`（15 阶 Remez `rsqrt`），全部 6 份输出分片在单卡 A800 上完成真密文执行与整张量重构对拍，并与 Poseidon R27a 同尺寸实测做同口径横向对照。

---

## 2. 详细实现步骤

### 2.1 在 `hefra_arranger_bridge/runner.py` 新增 `--mode cuda` 与夹具输入支持

修改 `/Users/lhohy/Projects/hefra-arranger-bridge/src/hefra_arranger_bridge/runner.py`：

1. **输入夹具加载**：
   - 新增辅助函数 `_load_inputs(export_dir, slots, total_inputs, seed)`：若 `export_dir / "inputs.npz"` 存在，按 `x0, x1, ...` 读取 `float64` 槽向量（长度断言等于 `slots`，数量等于 `total_inputs`）；否则保持既有 `rng.uniform(-0.5, 0.5, size=(slots,))` 回退，确保既有 Tier 1 CPU 行为完全不变。
2. **新增 `run_exported_stage2_cuda(...)`**：
   - 签名：
     ```python
     def run_exported_stage2_cuda(
         export_dir: str | Path,
         artifact_root: str | Path,
         *,
         target_toml: str | Path,
         runtime_lib: str | Path | None = None,
         catalog: str = "single",
         security_profile: str = "128-bit-ternary",
         extra_depth: int = 1,
         seed: int = 0,
         encode_route: str = "auto",
         warmup: int = 1,
         runs: int = 3,
     ) -> dict:
     ```
   - 核心流程：
     1. 检查 `sys.platform == "linux"`、`warmup >= 0`、`runs >= 1`。
     2. 通过 `hefra.hw.load_query(Path(target_toml))` 加载 `1x_a800_pcie.toml`。
     3. 先用 `sim_hefra.evaluate_exported_module(root, inputs)` 计算明文槽级参考 `ref_outputs`。
     4. 对 `manifest["functions"]` 中的每个单输出 `@fhe_func`：
        - `depth = max(1, int(fn_rec["max_depth"]) + int(extra_depth))`
        - `ctx, profile = make_benchmark_context(N, depth, catalog=catalog, security_profile=security_profile)`
        - `compile_stage1(fn_obj, s1_dir, context=ctx, profile=profile)` 计时 `stage1_s`。
        - `CkksClient(context_spec_dict(artifact.context), fmt, seed=seed)` 生成 EVK（多函数共享同一 `out_root / "evk_cache"`，避免 6 分片重复生成相同 EVK！）。
        - `compile_stage2(s1_dir, bundle_path, backend="cuda", hw_query=query, residue_format=fmt, encode_route=encode_route, evk_content_ids=evk_ids, param_store_dir=store_dir)` 计时 `stage2_s`。
        - 加密全部 `fn_rec["input_indices"]` 对应的输入槽向量（`nonce=i`）。
        - 计算 `out_words = N * out_port["ncomp"] * len(out_port["basis"])` 与 `pin = sha256(bundle_path.read_bytes()).digest()`。
        - 执行 `warmup` 次预热 + `runs` 次正式调用：
          ```python
          words, info = run_cuda_bundle(
              bundle_path,
              *ct_inputs,
              runtime_lib=runtime_lib,
              bundle_sha256=pin,
              residue_format=fmt,
              allowlist=CUDA_ASYNC_BUILTINS,
              mounts=mounts,
              output_words=out_words,
              param_store_dir=store_dir,
              ncomp_in=in_ports[0]["ncomp"],
              ncomp_out=out_port["ncomp"],
              poly_degree=N,
          )
          ```
        - 每次调用后严格断言 `info.live_allocations == 0` 且 `info.validation_bytes_read == 0`。
        - 解密最后一次输出的 `words` 为 `decoded_complex`（`ncomp=out_port["ncomp"]`），比对 `decoded = decoded_complex.real` 与 `ref = ref_outputs[fn_rec["output_indices"][0]]`，记录：
          - `depth`, `stage1_s`, `stage2_s`, `exec_ms_runs`, `exec_ms_median`
          - `reserved_vram_bytes`, `h2d_bytes`, `d2h_bytes`
          - `max_abs_err`, `max_imag`, `rel_l2_err`, `original_ckks_tol_pass`（`np.all(abs_err <= 1e-5 + 1e-4 * np.abs(ref))`）
          - `evk_count`, `live_allocations`, `validation_bytes_read`
     5. 若 `export_dir / "reference_tensor.npz"` 存在，直接用该文件内随包保存的纯 NumPy 解包索引（`slot_indices` 形状 `(num_blocks, L_blk, D_blk)`、`token_starts`、`feature_starts`、`tensor_shape`）将全部输出分片的解密实部还原为整张量（不导入 `arranger`，也不对 CKKS 含噪填充槽做精确零值断言），与 `y_exact` 及可选的 `y_approx` 计算 `tensor_max_abs_err_vs_approx`、`tensor_rel_l2_vs_exact`、`tensor_original_ckks_tol_pass_vs_approx` 并写入顶层 `summary["tensor_check"]`。
     6. 顶层汇总增加 `total_exec_ms_median`（所有分片 `exec_ms_median` 之和）、`max_reserved_vram_bytes`、`all_original_ckks_tol_pass`、`formal_security`（`security_profile == "128-bit-ternary"` 时记录 `"128-bit-ternary"`，否则 `"NOT_MET (test-only)"`）。
3. **CLI 扩展**：
   - `--mode choices=("stage1", "cpu", "cuda")`
   - `--target-toml`（默认 None，CUDA 模式必填或从 `hefra` 根目录解析 `targets/1x_a800_pcie.toml`）
   - `--runtime-lib`（默认读取 `HEFRA_RUNTIME_LIB`）
   - `--warmup`（默认 `1`）、`--runs`（默认 `3`）

### 2.2 在 Mac 本地导出两组真实全尺寸 BERT-base L0（`N=65536`, `128-bit-ternary`）导出包

新增导出脚本 `/Users/lhohy/Projects/hefra-arranger-bridge/scripts/export_p1b_bert_base_l0.py`，从 `arranger`（依赖 `R28a` 完成后的 `DSL/DSL_agent/scripts/arranger`）导出以下两个包，并执行 Tier 0 明文对拍：

1. **`examples/bert_base_l0_linear768_128bit/`**：
   - PT-DSL 程序：`slots=32768`（`N=65536`），`x: Cipher[1, 128, 768]`，`v0 = pack(x, layout="multi_feature", gap=128)`，`v1 = linear(v0, w=W["q.w"], b=W["q.b"])`，`single_output_split=True`（6 份单输出 `@fhe_func`，每份 1,633 ops、769 常量、22 个旋转键、`max_depth=1`、`hvm1_checks` 3/3 通过）。
   - 确定性权重与输入：权重 `q.w ~ N(0, 0.02^2)`、`q.b ~ N(0, 0.01^2)`（`seed=2701`）；明文输入 `x_tok ~ U(-0.5, 0.5)`（形状 `(128, 768)`），打包为 6 份槽向量写入 `inputs.npz`（`x0..x5`），`input_bounds` 统一设为 `1.0`。
   - 整张量精确参考 `y_exact = x_tok @ W.T + b`、`y_approx = y_exact` 及纯 NumPy 解包元数据（`slot_indices`、`token_starts`、`feature_starts`、`tensor_shape`）写入 `reference_tensor.npz`。
   - Tier 0 验收：`sim_hefra` 与 `arranger.backends.mock.MockBackend` 逐槽最大差 `<= 1e-12`，解包后与 `y_exact` 最大差 `<= 1e-12`。

2. **`examples/bert_base_l0_res_ln2_128bit/`**：
   - PT-DSL 程序：`slots=32768`（`N=65536`），`a, b: Cipher[1, 128, 768]`，`pack(..., layout="multi_feature", gap=128)`，`v2 = add(v0, v1)`，`v3 = layernorm(v2, w=W["ln.w"], b=W["ln.b"], eps=1e-12, rsqrt_method="remez", rsqrt_deg=15, rsqrt_domain=(0.2, 4.0))`，`single_output_split=True`（6 份单输出 `@fhe_func`，每份 102 ops、22 常量、7 个旋转键、`max_depth=8`、`hvm1_checks` 3/3 通过）。
   - 确定性权重与输入（`seed=2702`）：`ln.w ~ 1.0 + 0.1 * N(0, 1)`、`ln.b ~ 0.05 * N(0, 1)`；输入 `a, b` 由 `rng.uniform(-1.2, 1.2, size=(128, 768))` 生成（逐令牌 `Var(a + b)` 均严格落在 `[0.7, 1.3] ⊂ [0.2, 4.0]`，且所有槽值满足 `|x| <= 1.2`），打包为 12 份槽向量写入 `inputs.npz`（`x0..x11`），`input_bounds` 统一设为 `2.0`。
   - 精确 LayerNorm 参考 `y_exact`、`MockBackend` 近似参考 `y_approx` 及纯 NumPy 解包元数据（`slot_indices`、`token_starts`、`feature_starts`、`tensor_shape`）写入 `reference_tensor.npz`。
   - Tier 0 验收：`sim_hefra` 与 `MockBackend` 逐槽最大差 `<= 1e-12`，且所有 128 个令牌的 `Var(a + b)` 均严格位于 `[0.2, 4.0]` 内（零域外点）。

### 2.3 本地新增单元测试（`tests/test_p1b_cuda_driver_and_exports.py`）

新增 3 项本地单元测试（T1–T3，Mac 无 GPU 可直接运行）：
- **T1**：验证 `_load_inputs` 在有/无 `inputs.npz` 时的行为与形状/数量校验。
- **T2**：验证 `run_exported_stage2_cuda` 在非 Linux 平台明确 fail-closed 报错，且 CLI 解析 `--mode cuda --target-toml ... --runtime-lib ... --warmup 1 --runs 3`。
- **T3**：验证 `examples/bert_base_l0_linear768_128bit` 与 `examples/bert_base_l0_res_ln2_128bit` 的 `layout_manifest.json` 满足 HVM1 3/3 约束（`single_output`, `args_within_64`, `ops_within_8192`），`sim_hefra` 与 `reference_tensor.npz` 误差符合预期且零域外点。

### 2.4 在 `dzeshell` 独立构建零 LLVM 的 CUDA 版 `libhefra_runtime.so` 并执行单卡 A800 四臂实测

1. 将更新后的 `/Users/lhohy/Projects/hefra-arranger-bridge`（不含 `__pycache__` 和 `._*`）同步到 `dzeshell:$HOME/hefra-tier1/hefra-arranger-bridge/`。
2. 在 `dzeshell` 上通过**单次自动退出** `srun` 作业申请单卡 A800（该 8 卡 64 核节点按每卡 8 核配比调度）：
   ```bash
   srun -p dzagexclu12 -N 1 -n 1 -c 8 --gres=gpu:1 -t 00:30:00 --job-name=hefra-p1b-a800 bash -s
   ```
3. 在作业内依次执行：
   - **步骤 A（约 5 秒）**：在独立目录 `$HOME/hefra-tier1/runtime-cuda-build` 构建独立 CUDA 版 `libhefra_runtime.so`（不修改 `hefra` 源码，不污染 Python wheel 的 CPU 版运行时）：
     ```bash
     module load anaconda3/2023.09 compiler/gcc/13.3.0 nvidia/cuda/12.3
     GCC12_CC=$(bash -lc 'module load compiler/gcc/12.3.0 >/dev/null 2>&1 && which gcc')
     GCC12_CXX=$(bash -lc 'module load compiler/gcc/12.3.0 >/dev/null 2>&1 && which g++')
     export PATH="$HOME/hefra-tier1/bin:$HOME/hefra-tier1/py312/bin:$PATH"
     export LD_LIBRARY_PATH="/public/software/compiler/gcc-13.3.0/lib64:${LD_LIBRARY_PATH:-}"

     cmake -S "$HOME/hefra-tier1/hefra/runtime" \
           -B "$HOME/hefra-tier1/runtime-cuda-build" \
           -G Ninja \
           -DCMAKE_BUILD_TYPE=Release \
           -DHEFRA_ENABLE_CUDA=ON \
           -DCMAKE_CUDA_ARCHITECTURES=80-real \
           -DCMAKE_C_COMPILER="$GCC12_CC" \
           -DCMAKE_CXX_COMPILER="$GCC12_CXX" \
           -DCMAKE_CUDA_HOST_COMPILER="$GCC12_CXX" \
           -DCMAKE_CXX_FLAGS="-include $HOME/hefra-tier1/glibc217_compat.h" \
           -DCMAKE_CUDA_FLAGS="-DEM_CUDA=190 -DSHF_COMPRESSED=0x800" \
           -DBUILD_TESTING=OFF
     cmake --build "$HOME/hefra-tier1/runtime-cuda-build" -j 8
     ```
     验证 `nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader` 与 `ldd "$HOME/hefra-tier1/runtime-cuda-build/libhefra_runtime.so" | grep cuda`。
   - **步骤 B（四臂单卡 A800 实测，全部 `--security-profile 128-bit-ternary --catalog single --warmup 1 --runs 3`）**：
     设置 `export HEFRA_RUNTIME_LIB="$HOME/hefra-tier1/runtime-cuda-build/libhefra_runtime.so"`、`export HEFRA_PROFILE=aot-cuda`、`export HEFRA_CUDA_ARCH=80`、`export PYTHONPATH="$HOME/hefra-tier1/hefra:$HOME/hefra-tier1/hefra-arranger-bridge/src"`，目标配置 `$HOME/hefra-tier1/hefra/targets/1x_a800_pcie.toml`，依次运行：
     - **Arm 1**：`examples/transformer_linear_128bit_demo`（`--encode-route auto`）→ `$HOME/hefra-tier1/results_cuda/arm1_transformer_linear_128bit.json`
     - **Arm 2**：`examples/resnet_stage1_128bit_demo`（`--encode-route auto`，验证 CUDA `_merge_plain=True`）→ `$HOME/hefra-tier1/results_cuda/arm2_resnet_stage1_128bit.json`
     - **Arm 3**：`examples/bert_base_l0_linear768_128bit`（`--encode-route auto`）→ `$HOME/hefra-tier1/results_cuda/arm3_bert_base_l0_linear768.json`
     - **Arm 4**：`examples/bert_base_l0_res_ln2_128bit`（`--encode-route auto`）→ `$HOME/hefra-tier1/results_cuda/arm4_bert_base_l0_res_ln2.json`
4. 将 4 份 JSON 证据回传到本地 `/Users/lhohy/Projects/hefra-arranger-bridge/results/tier1b_dzeshell_a800/`，并确认 `squeue -u lihaoyu26` 为空（无残留作业）。

---

## 3. 验收标准

| 项目 | 验收条件 |
| --- | --- |
| 本地测试（Mac） | `test_p1_*.py` + `test_p1b_*.py` 全部通过（**10/10**，0 失败、0 跳过），`grep -rn --exclude-dir=__pycache__ --exclude='*.pyc' "pt_agent" src/ tests/` 为空 |
| 独立 CUDA 运行时 | `$HOME/hefra-tier1/runtime-cuda-build/libhefra_runtime.so` 编译通过且仅用仓库外配置，上游 `hefra` 零改动 |
| Arm 1–4 正确性 | 全部 **16/16** `@fhe_func`（3 + 1 + 6 + 6）在单卡 A800 上通过 `compile_stage1` + `compile_stage2(backend="cuda")` + `run_cuda_bundle`，每次调用满足 `live_allocations == 0`、`validation_bytes_read == 0` |
| 原逐槽 CKKS 容差 | 全部 **16/16** 满足 `abs_err <= 1e-5 + 1e-4|ref|`；Arm 3 整张量重构对精确 `x @ W.T + b` 满足原逐槽容差；Arm 4 整张量重构对 `MockBackend` 近似参考满足原逐槽容差并报告相对精确 PyTorch/NumPy LayerNorm 的 `rel_l2` |
| 安全准入 | 全部 4 臂均运行在正式 **`128-bit-ternary`** 配置下（无 `test-only-ternary` 回退） |
| 性能对比记录 | 输出两张对照表：(1) Arm 1–2 的 A800 CUDA vs Tier 1 CPU ELF 加速比；(2) Arm 3–4 的 `hefra` A800（6 分片合计中位耗时、显存、128-bit、原逐槽容差）vs Poseidon R27a（同尺寸 `Linear768`、`Res+LN2`） |

---

## 4. 失败处理与停机规则

- 若某臂在 `compile_stage2(backend="cuda")` 或 `run_cuda_bundle` 报错，保存完整 traceback 与已通过臂的 JSON 结果，记录失败根因（如共享内存/VRAM/描述符/HDS1 约束），不修改 `hefra` 源码，不放宽容差，停机汇报。
- 完成后确认 `squeue -u lihaoyu26` 无残留作业，不执行 `git commit` / `git push`。
