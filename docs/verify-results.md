# Hefra 极简结果核对工具 (`verify_results.py`)

## 定位与限制
- **独立可选**：仅只读比对已有结果文件，不参与编译、运行或批准流程，算法正确性仍由研究者负责。
- **零外部依赖**：仅使用 Python 3.12 标准库，不依赖 Hefra 包、benchmark、私钥或 CUDA。
- **边界说明**：直接通过 `read_bytes()` 读入常规结果文件；不解析日志，不输出 JSON/CSV 报表，也不能仅凭输出文件自动证明两侧来自同一输入（需显式传入 `--ref-id` / `--got-id`）。

## 退出码
- `0`（`MATCH`）：输入有效且在规则下相等。
- `1`（`FAIL`）：输入有效且可比，但数值或字内容存在差异。
- `2`（`INCOMPARABLE`）：参数错误、文件不可读、尺寸/形状/类型/长度非法、非有限值、摘要或身份校验失败。

## 命令行用法

1. `raw` 模式（无头 canonical 小端 `[component][limb][j]`，优先校验完整非空字节尺寸，再逐字比较并输出首差坐标与双值）：

    python3 scripts/verify_results.py raw REF GOT --bits 64 --n 1024 --limbs 2 --components 2 [--ref-id ID --got-id ID] [--ref-sha256 HEX] [--got-sha256 HEX]

2. `numeric` 模式（一维非空 JSON 数组，元素为有限实数或 `[real, imag]`，允许复数实际结果与实数参考按复数模误差比较；输出最大误差与位置）：

    python3 scripts/verify_results.py numeric REF GOT --atol 1e-4 [--count N] [--ref-id ID --got-id ID] [--ref-sha256 HEX] [--got-sha256 HEX]

- `--count N`（可选）：校验双方长度均精确等于 `N`，用于发现两侧同时被截断。
- 拒绝非有限值（`NaN`/`Infinity`/溢出）、布尔值、非一维数组或非法复数对、不同长度、负或非有限 `--atol`。

## 身份与摘要校验
- `--ref-id` / `--got-id`：传入已有记录中的输入密文摘要或明文样本标识；单侧传入、空白或不一致均返回 `2`，两侧都省略时仅比较文件并打印 `identity unverified`。
- `--ref-sha256` / `--got-sha256`：各自独立可选，按 64 位十六进制校验对应输出文件的实际 SHA-256 摘要。

## 运行测试

    python3 -m unittest discover -s tests -p 'test_verify_results.py'
