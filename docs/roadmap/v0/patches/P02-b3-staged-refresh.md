# P02. B3 分段刷新 ResNet-20 的测试夹具边界

## 动机

完整 CIFAR-10 ResNet-20 的乘法深度远超 v0 单条 Leveled 链可承载的深度，而 `fhe.bootstrap` 在 v0 仅为预留 Op（01-spec §2.2，Gate 1A 拒编未验证分解）。B3 的目标是在 bootstrap 落地前，用完整 20 层权重、真实旋转集合与多卡执行压测整条链路。

## 修订内容

- B3 把 ResNet-20 切成若干段，每段是一个独立、合法的 Leveled `@dsl.fhe_func`（独立 `model.s1/`），段间由**测试驱动脚本**完成“解密 → 明文重编码 → 重加密”刷新。
- 刷新只存在于 `benchmarks/resnet20_staged/` 的驱动脚本中：
  - 不进入任何 `fhe`/`rns` IR，不新增 Op，不以 `fhe.custom_call` 包装，不进入 Stage 1/2 工件；
  - 驱动脚本持有私钥，因此 B3 明确标注为**系统压测，不是非交互 FHE 推理**。
- 激活函数使用 `fhe.nonlinear` 注册的多项式近似配方（低次近似 ReLU），精度以明文同近似网络为参考对拍，另报告与原始 ReLU 网络的 top-1 一致率。
- B4 用 `fhe.bootstrap` 替换段间刷新，模型代码保持不变。

## 影响条款

- 无原文条款变更；本 patch 仅界定 B3 的边界，防止测试夹具渗入密码学契约。
