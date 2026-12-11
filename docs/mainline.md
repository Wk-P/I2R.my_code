# 主线定义（2026-12-11 定）

论文最后报告的只有主线。其余都是支线：可以跑、可以放面板，但不进主表，也不和主线混着报。

## 主线（用户 12-11 定）

1. **AR-only**：已完成
2. **Latency-only**：曼哈顿距离 × 4 种策略 × 1 个种子 × LT / EQ / GT，20M 步（12 个 run）
3. **Joint J**：同上，4 种策略 × 1 个种子 × LT / EQ / GT，20M 步（12 个 run），**只用一组权重**

其余的（多组权重的 joint 等）都是测试，用来选 joint 的那一组权重。

| 项 | 取值 |
|---|---|
| 问题版本 | v8.1（configs/v8.1/problem.yaml）：Manhattan 距离，latency 只算传播 L = D/v |
| Joint | J = w·AR + (1−w)(1−D/40)，w 由选权重测试决定 |
| 方法 | PPO（无约束）、Masking PPO（**普通 MaskablePPO**）、Lagrangian PPO、Repair PPO |
| 超参 | 统一 big_batch：n_steps 2048、batch 1024、lr 3e-4 |
| 种子 / 步数 | seed 1，20M |
| 评估 | test 集，greedy 单次；gap 只算完成的实例，完成率单列 |
| 达标线 | 三场景均值 ≤ 5% |

## 主线批次与状态

| 项 | 批次 | 状态 |
|---|---|---|
| AR-only | v81_ar_ppo_20m（Masking PPO 由 v81_ar_mask_plain_20m 合并） | 完成 |
| Latency-only | v81_lat_ppo_20m（流水线 v81_main） | 待启动，6 并行 |
| Joint J | w_ar = 0.3（5M 选权重测试定：calib 前沿弧长中点）；v81_joint_w_20m 里 w0.3 的 12 个 run（流水线 v81_main） | 待启动，5 并行 |

## 支线（不进主表）

- 选权重测试：v81_joint_w_20m 里其余 4 组权重、v81_joint_w_ppo_5m、v81_joint_w_cons_5m

- branch-k Masking PPO（--branch）：所有 5M 批次里的 Masking PPO、v81_ar_ppo_20m 里原先的 branch-k 结果
- 5M 批次：v81_ar_ppo_5m、v81_ar_mask_plain_5m、v8_lat_ppo_5m（只作步数对照）
- v6 超参复现：v81_mask_v6hp（v6 默认超参、种子 1–3），用来对照历史 v6.0.5 PPO-M 的 4.38%
- 历史结果：v6.0.5（4.38%，v6 问题版本）、v7 50M，只作参考，不和 v8.1 并列
