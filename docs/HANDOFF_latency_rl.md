# 交接：时延感知 Masking + PPO 三目标实验（新机器 alex66 上继续）

请永远用中文回答。工作区 ~/projects/my_code，分支 alex-4080（原 exp/latency-rl，已改名，远程旧分支已删除）。Python：.venv/bin/python。
机器：Ubuntu 24.04，i9-13900KF 32 线程，125 GB 内存，RTX 4080。用户 alex（sudo 免密）。
注意：本机无法直连 download-r2.pytorch.org（torch wheel 是从 Windows 机器拷来的，放在 ~/wheels）；
GitHub 密钥已配置：~/.ssh/id_ed25519_github（~/.ssh/config 指定给 github.com），origin = git@github.com:Wk-P/I2R.my_code.git，可直接 push。
本机 Tailscale：alex 自己的独立实例（systemd --user 服务 tailscaled-alex，节点 alex-4080，100.92.189.56），
操作时用 `tailscale --socket=$HOME/.tailscale/tailscaled.sock ...`；系统自带 tailscaled 是别人的，不要动。

**共享机器，不要影响其他用户**：只在 /home/alex 内读写，不用 sudo，不改系统配置和系统服务；
启动长任务前先看 `nvidia-smi`、`top` 有没有别人在用，长任务用 `nice -n 10` 运行，ILP 的 worker 数和并行训练数
按当时空闲资源定（别占满 32 线程和整张 GPU），跑之前告诉用户预计占用。

## 任务（用户的要求）
在现有代码上做三组实验：Utilization-only（ar）、Latency-only（lat）、Utilization + Latency（joint）。
每组都有精确优化基准和 Masking + PPO 策略；三组的问题定义、实例、约束、观测结构、训练预算都相同。
- 时延：ℓ_unm = d_un / v + S_m / B；L 按请求数加权 = D / v + T，T 与部署无关，所以只比较 D（请求加权距离，km）。
  S_m、B 未给出 → 完整上传时延标为"待定"，只报告传播时延 = D / v（v = 2e5 km/s，自选，1 km = 5 µs）。
- 精确目标：AR 并列取 L 最小，L 并列取 AR 最大，J = AR_norm − L_norm（尺度来自校准集，
  results/latency_ar_study/scales.json）；只有证明最优的解才标最优。
- 策略：观测加入服务–ECU 时延代价（三目标同一结构），复用 Mask 和 EXIT；成功奖励分别是 AR、1 − D/D_CAP、
  J 的正向仿射映射，都在 [0, 1]；失败沿用 ar_pen 的 −(1 − valid/M) < 0。训练实例、种子、超参、步数配对；
  测试实例与精确解相同（data/testset_v6.0.4 前 1000 个）。
- 输出：逐实例结果、汇总表、复现命令；三组都报告 AR %、加权距离 km、上传时延（传播部分 µs）、J、与同目标
  精确解的差距、完整部署率、违规率、EXIT 率、在线决策时间；说明解质量用了哪些实例，同时报告全部实例的完成率。
- 结论要回答：三个目标分别改变了什么部署取舍；Safe RL 是否学到了这些取舍。区分短训和正式配置。

## 代码（已提交）
- src/paper_rl/latency.py：输入合成（种子 = seed_base + set×1e8 + scen×1e7 + idx；set: test 0 / calib 1 / train 2）、
  latency_coeffs、score、success_reward、SIM 参数（area 20 km、U 10、Zipf 0.8 等，自选）。
- src/paper_rl/env.py / graph_net.py / graph_policy.py / train.py：`--objective {ar,lat,joint}`，lat 特征。
- src/scripts/latency_ar_study.py：精确解（已有结果在 results/latency_ar_study/，全部证明最优）。
- src/scripts/latency_rl_check.py：手算 + env 与精确解一致性 + 奖励范围 + 观测形状。
- src/scripts/latency_rl_runs.py：配对批量训练，写 results/<space>/runs_seed<s>.json（每个 run 结束即合并写入）；自动启用 MPS（--no-mps 关）并维护面板 logs/<batch>/manifest.json；--resume-from <space> 从该空间的 runs_seed<s>.json 续训（--steps 为新增步数，--checkpoints 为累计步数）。
- src/scripts/latency_rl_eval.py：`--runs ... --out ...`（汇总）、加 `--diagnostic`（诊断实例：只改请求分布）。
- src/scripts/recheck_ar_star.py：ar_star 复核（已完成，见下）。

## 已完成
1. ar_star 全量复核（results/ar_star_recheck/）：15000 个实例全部证明最优；数据集 alloc 全部可行；
   8 个实例旧值略低于最优（LT 4、EQ 4，最大差 0.0083 为 EQ 1526），均值只在第 6 位小数变化，5.3 节不用改；
   5.9 节"待验证"第 1 条可关闭。
2. 短训（200k 步，种子 1，Windows 4060 Ti，results/latency_rl_short/，评估在 eval/）：
   取舍方向正确（AR：ar > joint > lat；距离相反），违规全部 0；与精确解差距大（AR-only 差 13–16 pp，
   Combined 差 0.6–1.8 J），LT 的 EXIT 5–7%。诊断实例上 lat / joint 策略会随请求从 a 移到 b。
   决策时间（23–34 ms）是在 CPU 被占用时测的，作废。

## 下一步（按顺序）
1. 确认环境：`.venv/bin/python -c "import torch;print(torch.cuda.is_available())"`，
   然后 `.venv/bin/python src/scripts/latency_rl_check.py`，应全部 OK。
2. 基准：`.venv/bin/python src/scripts/latency_rl_runs.py --steps 200000 --seeds 1 --scen eq --space bench --parallel 3`，
   对比 Windows 上的 ~1177 steps/s；再试 --parallel 6 看总吞吐。
3. 学习曲线探测：每场景每目标 1 个种子，2–5M 步，带 `--checkpoints`（如 500000,1000000,2000000,...），
   用 latency_rl_eval 逐检查点评估，看与精确解的差距在哪个步数趋于平稳。
4. 用户决定正式步数和种子数（建议 3 个种子，共 27 个 run）后再跑正式配置；不要自行启动多天的运行。
   决策时间在机器空闲时统一测，用 --device cpu，并写明硬件。
5. 写结果说明（回答两个问题），附自选参数、待定项（S_m、B）和复现命令；可能更新 5.9 节或新增一节。
