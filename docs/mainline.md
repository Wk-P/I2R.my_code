# 主线定义（2026-12-11 定）

论文最后报告的只有主线。其余都是支线：可以跑、可以放面板，但不进主表，也不和主线混着报。

## 主线

| 项 | 取值 |
|---|---|
| 问题版本 | v8.1（configs/v8.1/problem.yaml）：Manhattan 距离，latency 只算传播 L = D/v |
| 目标 | AR-only、Latency-only、Joint（J = w·AR + (1−w)(1−D/40)，w ∈ {0.05, 0.15, 0.3, 0.5, 0.7}） |
| 方法 | 四种 PPO：PPO（无约束）、Masking PPO（**普通 MaskablePPO**）、Lagrangian PPO、Repair PPO |
| 超参 | 四种方法、三个目标统一 big_batch：n_steps 2048、batch 1024、lr 3e-4 |
| 训练步数 | 20M 环境步（不加到 50M） |
| 种子 | seed 1 |
| 场景 | LT / EQ / GT |
| 评估 | test 集，greedy 单次（不做 best-of-K）；gap 只算完成的实例，完成率单列 |
| 指标 | AR：AR gap；Latency：(L−L*)/L*；Joint：J gap (J*−J)/J* |
| 训练方式 | 纯 RL，无 BC / ILP 标签预训练 |
| 达标线 | 三场景均值 ≤ 5% |

## 主线批次与状态

| 目标 | 批次 | 状态 |
|---|---|---|
| AR-only | v81_ar_ppo_20m（Masking PPO 由 v81_ar_mask_plain_20m 合并进来） | 完成 |
| Joint | v81_joint_w_20m（流水线 v81_20m_plain） | 训练中，test 评估预计 12-13 |
| Latency-only | 缺：现有只有 v8_lat_ppo_5m（5M，Masking 为 branch-k），不算主线 | 待跑 20M |

## 支线（不进主表）

- branch-k Masking PPO（--branch）：所有 5M 批次里的 Masking PPO、v81_ar_ppo_20m 里原先的 branch-k 结果
- 5M 批次：v81_ar_ppo_5m、v81_ar_mask_plain_5m、v81_joint_w_ppo_5m、v81_joint_w_cons_5m、v8_lat_ppo_5m（只作步数对照）
- v6 超参复现：v81_mask_v6hp（v6 默认超参、种子 1–3），用来对照历史 v6.0.5 PPO-M 的 4.38%
- 历史结果：v6.0.5（4.38%，v6 问题版本）、v7 50M，只作参考，不和 v8.1 并列
