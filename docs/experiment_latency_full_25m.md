# 实验说明：时延研究全矩阵（25M，批次 latency_full_25m）

> 状态：运行中（2026-12-07 启动）。分支 `latency-full-matrix`，代码版本见 §8。
> 本文档描述的是**当前正在跑的这一批**；旧的 15M 矩阵和 Mask PPO 35M/50M 延长训练只在 §9 作为背景提及。

## 1. 目的

论文答辩后两位教授（김원석、탁성우）指出：贡献不清楚，实验没有体现边缘场景特有的效应。
本实验回应这一点：在**同一组测试实例、同一时延模型、同一报告规则**下，系统比较

- 3 种学习器 × 4 种约束处理机制（共 12 种方法），
- 在 3 个优化目标、3 个场景下的表现，

并回答两个问题：

1. 三个目标（只看利用率 / 只看时延 / 两者联合）分别使部署做出了什么取舍；
2. 哪种 Safe RL 方法真正学到了这些取舍，与精确最优解差多少。

## 2. 实验矩阵

| 维度 | 取值 | 数量 |
|---|---|---|
| 学习器 | PPO、DQN、DDQN | 3 |
| 约束机制 | Unconstrained、Lagrangian、Masking、Repair | 4 |
| 目标 | `ar`（AR-only）、`lat`（Latency-only）、`joint`（Combined） | 3 |
| 场景 | LT、EQ、GT（分别训练） | 3 |
| 种子 | 1 | 1 |

共 **12 × 3 × 3 = 108** 个训练 run。算法名为 `{,mask_,lagrange_,repair_}{ppo,dqn,ddqn}`。

种子只跑 1 个：截止时间紧，用户选择把算力用在每个 run 的预算上而不是种子数上。
种子方差由已有的 10M Mask PPO 三种子结果（`latency_rl_probe10m`）说明。

## 3. 问题与数据

- **训练池**：`results/sup_diag/<scen>.json`，每个场景 50,000 个实例；输入按池内索引播种（set = train）。
- **测试集**：`data/testset_v6.0.4/<scen>.json` 的前 1000 个实例（文件共 5000 个），输入按 set = test 播种。
- **精确基准**：`results/latency_ar_study/test_<scen>.csv`，三种目标全部证明最优。
  - AR 并列时取 L 最小，L 并列时取 AR 最大；
  - J = AR_norm − L_norm，尺度来自校准集 `results/latency_ar_study/scales.json`。
- **时延模型**（`src/paper_rl/latency.py`）：ℓ_unm = d_un / v + S_m / B。
  - 只比较请求加权距离 D（km），也就是传播时延 D / v，其中 v = 2e5 km/s。
  - S_m、B 没有给出，完整上传时延标为"待定"。
- **成功奖励**（都在 [0, 1]）：AR、1 − D/D_CAP、J 的正向仿射映射。
- **失败奖励**：沿用 `ar_pen`，即 −(1 − valid/M)。

## 4. 训练设置

各方法共用：

```
--net graph --reward ar_pen --gamma 1.0 --full-episode
--train-pool results/sup_diag/<scen>.json --test-set data/testset_v6.0.4/<scen>.json
--steps 25000000 --seed 1 --device cuda --checkpoints 5000000,10000000,15000000,20000000
```

各方法特有的设置（沿用原 12 组实验 v5.0.3 / v5.3.x，**不重新调参**）：

| 项 | 设置 |
|---|---|
| PPO | `--n-epochs 6` |
| DQN / DDQN | ε 从 1.0 线性降到 0，用 2M 步（`--eps-steps 2000000`）；回放缓冲 100k；12 个并行环境 |
| Masking | 加 `--exit-action`（EXIT 动作只和 Masking 一起使用） |
| Lagrangian | λ_max：PPO 2 / DQN 1 / DDQN 5；λ 学习率 0.5，目标违规率 0.001；只在验证集上检查违规 |
| Repair | 不可行动作改成可行 ECU 中对当前目标边际价值最好的一个：ar 取容量 best-fit，lat 取 W 最小，joint 取部分 J 最大 |
| **Mask PPO** | **same-state branching**：`--branch-k 4 --budget env`（`src/paper_rl/branch_ppo.py`） |

### 4.1 Mask PPO 的预算口径（需在论文中说明）

Mask PPO 换成了 branch-k 方法：从同一状态展开 K = 4 条回报，用留一法（leave-one-out）计算优势，不用 critic，也不用 GAE。

它的 25M **按环境步计数**，分支展开的步数也算在内，所以和其他方法的环境交互量相同。
代价是：每个训练样本大约要 7.9 个环境步，所以 Mask PPO 实际只有约 3.2M 个训练样本，其他方法是 25M。
这是用户的决定（"按新方法，实际计算"），对比的是环境交互量相同时的效果。

## 5. 运行方式

```bash
setsid nohup .venv/bin/python src/scripts/latency_rl_runs.py \
  --algos ppo,mask_ppo,lagrange_ppo,repair_ppo,dqn,mask_dqn,lagrange_dqn,repair_dqn,ddqn,mask_ddqn,lagrange_ddqn,repair_ddqn \
  --steps 25000000 --seeds 1 --space latency_full_25m --parallel 6 \
  --checkpoints 5000000,10000000,15000000,20000000 --skip-done [--adopt PID:ALGO:SCEN:OBJ:EXP_ID,...] \
  > results/latency_full_25m.log 2>&1 &
```

- **并发 6**：GPU 是瓶颈（6 个 run 时 GPU 已经 100%）。并发低一些，单个 run 能更快出结果，便于边跑边看。
- **CUDA MPS**：管道目录 `logs/mps/pipe`，调度脚本会自动启动。
- **续跑选项**：`--skip-done` 跳过 `runs_*seed1.json` 里已经有模型的 run；`--exclude ALGO:SCEN:OBJ` 排除指定 run；`--adopt` 接管调度脚本重启前还在跑的进程。
- **速度**：PPO 大约每秒 2,600 步，单个 25M run 约 2.7 小时。

## 6. 运行记录

| 时间（2026-12-07） | 事件 |
|---|---|
| 启动 | 并发 12（attempt 1，日志 `results/latency_full_25m.attempt1.log`） |
| +11187 s | OOM。原因是 `PlacementEnv._static` 按实例缓存、从不清理（每条约 20 KB，训练池有 5 万个实例，40 个环境各存一份），plain PPO 的内存每小时约涨 4.5 GB；并发 12 让它更早撑爆 |
| 修复 | 提交 `29be5e1`：`_static` 改成每个环境最多 1024 条的 LRU，结果与改前一致。修复后单个 PPO 进程内存稳定在约 2.5 GB |
| 重启 | 并发降到 6（attempt 2 和 3）；旧代码的 3 个 lt ppo 被杀掉重跑，3 个 eq ppo 被接管（adopt）。现在所有进程都用 LRU 版本 |
| 当前 | 日志在 `results/latency_full_25m.log`；跳过 9 个 run（6 个已完成的 lt/eq Mask PPO，加上 3 个被接管的 eq ppo），还剩 99 个 |

## 7. 产出与评估

**训练产出**
- 每个 run 的目录：`results/latency_full_25m/<scen>/<algo>/<exp_id>/`（含 5/10/15/20M 检查点和最终模型）。
- 日志：`results/latency_full_25m/logs/<scen>_<algo>_<obj>_s1.log`。
- 模型索引：`runs_seed1.json` 只记录 mask_ppo；其他算法记录在 `runs_<algo>_seed1.json`。
- 面板：`logs/latency_full_25m/manifest.json`。

**评估**（每个算法分别跑）：

```bash
.venv/bin/python src/scripts/latency_rl_eval.py --runs results/latency_full_25m/runs_<algo>_seed1.json \
  --algo <algo> --n-test 1000 --out results/latency_full_25m/eval_<algo>
```

- 每个测试实例只跑一次确定性 episode：在 mask 下取 argmax，EXIT 只在走投无路时允许。
- **不使用 best-of-K**，只报告贪心的单次结果。
- 主表只用一个预算（25M 最终模型）；检查点只作备用。如果要按检查点选步数，只能用 `--set val`，不能用测试集。

**报告规则**（越低越好，都与同一目标的精确解比较）：
- AR gap = (exact − policy) / exact；Latency gap = (policy − exact) / exact。
- Combined **不报告 J 的相对差距**，因为 J 的零点是任意的，LT 场景下会出现超过 100% 的差距。改为分别报告它的 AR gap 和 Latency gap，都相对 Combined 的精确解。
- 在**全部**测试实例上报告完成率、违规率、EXIT 率；解的质量只在已完成的实例上统计，给出 95% 区间，并列出这些实例上的精确值。
- 达标线：每个主要差距在三个场景上的平均值 ≤ 5%。

## 8. 代码版本

| 提交 | 内容 |
|---|---|
| `28c402c` | `--branch-k`：same-state branching Mask PPO，以及 GPU 张量环境 |
| `29be5e1` | `PlacementEnv._static` 改成 LRU（每个环境 1024 条） |
| `7fd751d` | `--budget env`；调度脚本：Mask PPO 用 branch-k 4，新增 `--skip-done`、`--exclude`、`--adopt` |

## 9. 与之前实验的关系

- **15M 矩阵**（种子 1）：同一个矩阵，预算更低，用的是旧版 Mask PPO。本批次以 25M 取代它作为主表。
- **Mask PPO 延长训练**：35M（种子 1、2）和 50M（种子 1）。从 35M 到 50M，各处相对差距的提升都不到 1 个百分点，所以种子 2 停在了 35M。这部分只作为补充分析。
- **10M Mask PPO 三种子**（`latency_rl_probe10m`）：用来说明种子方差。
- **Combined 列重训**（`latency_joint_25m`，2026-12-10）：本批次的 joint 列按旧的场景统一尺度训练，已作废；按 2026-12-09 冻结的 J 规格（逐实例 ILP 端点）重训 36 个 run，设置与本批次完全相同，5000 个 test 实例评估。已用 manifest 的 `merge` 并入本批次主表（`docs/data_spec.md` §2.2）：主表 Combined 列显示重训结果，本批次原 joint run 标为「已替换」，只作历史记录。

## 10. 待办

- [ ] 全部 108 个 run 跑完（预计还要一天以上）。
- [ ] 对 12 个算法分别评估，汇总成 12 方法 × 3 目标 × 3 场景的总表。
- [ ] 写结论：各目标带来的部署取舍，以及哪些 Safe RL 方法学到了这些取舍。
- [ ] 在论文中说明 Mask PPO 的环境步预算口径（§4.1）。
