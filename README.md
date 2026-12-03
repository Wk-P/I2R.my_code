# my_code：ILP 与安全强化学习的服务部署对比实验

把 M 个服务放到 N 个 ECU 上，要满足容量和隐私冲突约束，目标是最大化 AR（平均 ECU 利用率）。项目用 ILP 求出最优 AR 作为基准，比较 4 种约束处理策略（Maskable、Repair、Lagrangian、无约束）× 3 种学习器（PPO、DQN、DDQN）离最优还差多少、会不会违反约束。

场景：EQ（N=10，M=10）、GT（N=15，M=10）、LT（N=10，M=15）。问题定义和 ILP 解法见 [docs/ilp_principle.md](docs/ilp_principle.md)。

## 快速开始

开发和实验都在 Windows 上进行，命令以 PowerShell 为准；仓库里的工具脚本都是 Python 或 PowerShell。

需要：NVIDIA 显卡和驱动（只有 CPU 也能跑，但很慢），以及 [uv](https://docs.astral.sh/uv/)（推荐，`winget install astral-sh.uv`）或 Python 3.12。

```powershell
git clone https://github.com/Wk-P/I2R.my_code.git
cd I2R.my_code
.\setup.ps1
```

脚本会做三件事：

1. 建 `.venv`（Python 3.12）；
2. 按 `requirements.txt` 装依赖（torch 2.10.0+cu128），并把 `src/` 装成可编辑模式；
3. 运行自检 [src/scripts/selfcheck.py](src/scripts/selfcheck.py)。

第一次需要下载约 3 GB，之后重复运行只会补装缺的包。常用参数：

- `-NoTrain`：跳过自检里最后那次 4096 步的小训练；
- `-Recreate`：删掉 `.venv` 从头装。

看到 `9 ok, 0 warning(s), 0 failure(s)` 就可以开始了。之后想单独确认环境，运行：

```powershell
.venv\Scripts\python.exe src\scripts\selfcheck.py --train
```

## 训练一个模型

```powershell
.venv\Scripts\python.exe -m paper_rl.train --scen eq --algo mask_ppo --net graph --reward ar_pen --gamma 1.0 `
    --full-episode --exit-action --steps 1000000 --seed 1 --device cuda --test-set "data/testset_v6.0.4/{scen}.json"
```

- `--algo`：写成 `<策略>_<学习器>`，例如 `mask_ppo`、`repair_dqn`、`lagrange_ddqn`；只写学习器（`ppo`、`dqn`、`ddqn`）表示不处理约束。
- 输出在 `results/<RESULTS_SPACE>/<场景>/<算法>/<exp_id>/`，包括模型 zip、`results.json`、`run.json`、训练曲线等。各文件的格式见 [docs/data_spec.md](docs/data_spec.md)。
- 数据版本由环境变量 `DATA_VERSION` 选择，默认 `v4.3.1.4`（对应 `data/` 下的目录）。
- 正式实验用 `--train-pool "results/sup_diag/{scen}.json"`，这是 5 万个 ILP 验证过的训练实例，约 48 MB。它不在 git 里，要从实验机拷过来；不加这个参数时，从 `data/` 的实例中切分训练集。

## 跑一批实验

一次战役由战役驱动 [run_campaign.py](src/scripts/run_campaign.py) 负责：按组启动多个训练，监控 GPU、内存和是否卡死，跑完后检查结果，失败的自动重跑，并发邮件通知。参数说明在文件开头的注释和 `--help` 里。

先跑一遍端到端的 smoke 测试。它会走完整流程，并故意杀掉一个 run、冻结另一个，确认驱动能处理这两种故障：

```powershell
.venv\Scripts\python.exe src\scripts\run_campaign.py --smoke --batch my_smoke --groups S1,S2 --gpus 1 --per-gpu 4 `
    --no-mps --device-by dqn:cpu,ddqn:cpu --cpu-slots 10 --fill --test-set "data/testset_v6.0.4/{scen}.json"
```

| 工具 | 作用 |
|---|---|
| [src/scripts/queue_runner.py](src/scripts/queue_runner.py) | 串行任务队列：`add` / `list` / `resume` / `pause`，队列存放在 `logs/queue.json` |
| [src/scripts/rerun_campaign.py](src/scripts/rerun_campaign.py) | 重跑一批里失败的 run |
| [src/scripts/campaign_log.py](src/scripts/campaign_log.py) | 战役日志与事件记录 |

**监控面板**是独立仓库 `my-code-panel`（本机在 `D:\projects\github\my-code-panel`，Linux 服务器在 `~/my-code-panel`），安装和部署见它的 README。

- 本机：面板以计划任务 `my-code-panel-agent` 的形式在登录后自动启动，地址 http://127.0.0.1:8081/ 。
- 公网：Linux 服务器上的面板 https://my-code.knettf.com 每天 04:00 从本机拉取 `results/`、`logs/` 的新文件，不包括模型 zip；实时状态按需向本机查询。所以这台机器要保持开机、已登录、不睡眠。

**邮件通知**：在仓库根目录建 `.env.email`（已被 git 忽略），格式见 [src/shared/notify.py](src/shared/notify.py) 开头的注释。没有这个文件就不发邮件。临时不想发邮件时，可以在命令前设 `NOTIFY_EMAIL_TO=`（Bash），或者 `$env:NOTIFY_EMAIL_TO=""`（PowerShell）。

## 目录

| 路径 | 内容 |
|---|---|
| `src/paper_rl/` | 环境（`env.py`）、网络（`graph_net.py`、`graph_policy.py`）、训练入口（`train.py`）、配置（`config.py`） |
| `src/shared/` | 公用模块：ILP 求解（`ilp_utils.py`）、跨平台进程管理（`proc.py`）、路径、版本、邮件通知 |
| `src/scripts/` | 战役驱动、队列、评估与诊断脚本；`selfcheck.py` 是环境自检 |
| `data/` | 场景数据（`v4.3.1.4/` 等）、固定测试集 `testset_v6.0.4/`、验证集 `valset_v6.1.0/` |
| `scenarios/` | 早期按场景和算法拆分的环境，供旧版本复现用 |
| `deploy/` | Linux + Docker 的实验室部署（[deploy/README.md](deploy/README.md)） |
| `docs/` | 设计和说明文档（中英两版）；`docs/versions/` 各版本变更说明；`docs/notes/` 研究笔记；`docs/HANDOFF_latency_rl.md` 时延实验交接 |
| `results/`、`logs/` | 实验输出，不在 git 里 |

## Windows 注意事项

- **不要强杀正在训练的进程**，包括用任务管理器结束任务或用 `taskkill /F`。在 WDDM 驱动下强杀 CUDA 进程，可能把同一块 GPU 上的其他 run 一起弄挂。
  - 要停一个 run，交给战役驱动：它会先发 CTRL_BREAK 让 run 自己退出，20 秒后还没退出才强杀。
  - 要停整个驱动，在它的窗口里按 Ctrl+Break。
- Windows 下没有 CUDA MPS，`run_campaign.py` 会自动不用它（加不加 `--no-mps` 都一样）。
- 结束训练进程会让 GPU 驱动在系统日志里记录 nvlddmkm 事件。事件 13 在 4 路并发时偶尔出现，没有影响；如果出现事件 153（GPU 恢复），说明有进程被强杀了。
- `deploy/` 下的 `.sh` 只在 Linux 的 Docker 镜像里用，Windows 开发用不到。原 Linux 机的迁移和部署资料见 [docs/migration.md](docs/migration.md)、[deploy/README.md](deploy/README.md)；换到这台主机的讨论见 [docs/transform_to_windows.md](docs/transform_to_windows.md)。

## 文档

- [docs/ilp_principle.md](docs/ilp_principle.md)：ILP AR 的定义与求解（Dinkelbach 迭代）
- [docs/ilp_vs_saferl.md](docs/ilp_vs_saferl.md)：ILP 与 Safe RL 的网络结构、设计量与复杂度
- [docs/data_spec.md](docs/data_spec.md)：实验输出的数据规范
- [docs/related_work_dead_end.md](docs/related_work_dead_end.md)：相关文献，关于屏蔽后的死局与可行性预测
- [docs/migration.md](docs/migration.md)、[docs/transform_to_windows.md](docs/transform_to_windows.md)：环境迁移
