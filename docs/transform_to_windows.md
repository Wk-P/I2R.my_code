# 迁移到 Windows（i5-13500 + RTX 4060Ti）主机：讨论总结

> 日期：2026-12-02。本文汇总"为加快训练而更换运行环境"的讨论结论与操作步骤。
> 性能倍数均为按公开跑分的**估计**，尚未在新机实测；实测后以实测为准。
> 原机安装细节另见 [migration.md](migration.md)（未实测，作参考）。

## 1. 结论

- **不换卡**（本机 1080Ti → 4060Ti）：训练瓶颈不在 GPU，换卡几乎没有收益。
- **迁移到 4060Ti 的 Windows 主机，用 WSL2 + Ubuntu 24.04**：收益主要来自 i5-13500 的单核性能，单个 run 预计约快 2 倍。
- 本机 Linux 今后不再使用。

## 2. 为什么瓶颈在 CPU

| 证据 | 位置 |
|---|---|
| 结构感知网络每次前向约 150 个小算子，GPU 时间花在 Python 逐个下发上，而不是计算本身（v5.0.0 因此引入 CUDA Graphs） | [src/paper_rl/graph_net.py](../src/paper_rl/graph_net.py) 第 34–40 行 |
| 向量环境是单进程的 `FastDummyVecEnv`（基于 `DummyVecEnv`），40 个环境在一个进程里轮流走，**一个 run 基本只占一个 CPU 核** | [src/paper_rl/vec_env.py](../src/paper_rl/vec_env.py) |
| 训练默认 `--device cpu`；评估、诊断脚本基本都是 `device="cpu"` | [src/paper_rl/train.py](../src/paper_rl/train.py) |
| 查看时本机 3 张 1080Ti 利用率均为 0% | `nvidia-smi` |

## 3. 硬件对比

| | 本机：双路 Xeon E5-2660 v4 + 3×GTX 1080Ti | 新机：i5-13500 + 1×RTX 4060Ti |
|---|---|---|
| 核心 / 线程 | 28 核 / 56 线程 | 14 核（6 个性能核 + 8 个能效核）/ 20 线程 |
| 频率 | 基础 2.0GHz，睿频 3.2GHz（全核约 2.6GHz） | 性能核最高 4.8GHz，能效核最高 3.5GHz |
| 单核性能（估计） | 1× | 约 2.2–2.5× |
| 多核总量（估计） | 1× | 约 1.2–1.3× |
| GPU | 3 张，驱动 535，最高 CUDA 12.2 | 1 张，CUDA 版本跟随 Windows 驱动，可用新版 |
| 内存 | 125G（训练时约用 45G） | 待确认 |

对训练的影响：

- **单个 run**：预计约快 2 倍，前提是进程跑在 6 个性能核上。
- **并行**：一个 run 约占一核，6 个性能核上能同时跑约 6 个快 run，能效核上的 run 会明显慢。
- **大批量实验**（如 v5.0.4 的 63 个 run）：总吞吐和本机差不多，不会更快。
- 新机适合调参、试新想法、少量 run 快速出结果。

## 4. 本机 CUDA 的情况（已不再使用，仅记录）

- 驱动 535，最高 CUDA 12.2。
- `.venv-gpu`：torch 2.5.1+cu121；`.venv`：torch 2.10.0 CPU 版。
- 1080Ti 是 Pascal 架构，新版 PyTorch 正逐步去掉对它的支持。

## 5. WSL2 与原生 Windows Python 对比

**CUDA**

- WSL2 的 CUDA 驱动来自 Windows：只在 Windows 上装最新 NVIDIA 驱动，**WSL 里不要装 Linux 驱动**。WSL 里可直接 `pip install` 新版 torch（cu126 / cu128）。
- WSL2 和原生 Windows 的 GPU 调用都要经过 Windows 驱动，每个算子的下发比原生 Linux 慢一点；CUDA Graphs 能抵消大部分损失。两者 GPU 速度差不多。

**项目兼容性**

| 部分 | 原生 Windows | WSL2 |
|---|---|---|
| 单独跑 `train.py` 训练 | 应该能跑（待实测） | 能跑 |
| 队列 `src/scripts/queue_runner.py`（用了 `fcntl`） | 不能跑 | 能跑 |
| 批量启动器 `src/scripts/run_campaign.py`（用了 `os.killpg`、`SIGSTOP`、`SIGHUP`） | 不能跑 | 能跑 |
| 33 个 `.sh` 脚本、面板、邮件 | 要改写或放弃 | 基本可直接用 |

**选择**：要保留队列、批量实验、面板这一整套流程，用 WSL2。

## 6. 文件位置：不要在 `/mnt/c`、`/mnt/d` 上跑项目

- WSL 访问 `/mnt/*` 时，每读写一个文件都要经过 Windows 转一手，大量小文件会慢几倍到几十倍：git、venv 里的 import、训练日志和 checkpoint、面板扫描 results 都受影响。
- 项目放在 WSL 自己的文件系统里：`~/github/my_code`。
- `/mnt/*` 只用于一次性中转文件（`cp` 进 `~`）。
- 在 Windows 资源管理器里可以通过 `\\wsl$\Ubuntu-24.04\home\<用户名>` 访问 WSL 里的文件。

## 7. 要搬什么

本机项目共 83G：

| 内容 | 大小 | 处理 |
|---|---|---|
| `src` `data` `scenarios` `app` `.git` | 约 0.4G | 搬（git clone，再拷 data、scenarios） |
| `.venv` / `.venv-gpu` | 6.6G | 不搬，新机重建 |
| `results` | 76G | 不搬；需要对照时再挑单个 run 拷 |
| `logs` `archive` `paper_contents` | 约 0.3G | 按需 |

- C 盘预留 30–50G。
- WSL 的文件系统默认存在 C 盘；C 盘紧张时，可把整个 WSL 挪到 D 盘（仍然在 `~` 下工作，速度不受影响）：

```powershell
wsl --shutdown
wsl --manage Ubuntu-24.04 --move D:\WSL\Ubuntu
```

## 8. 当前进度与步骤

**已完成**

- [x] Windows 已启用 WSL2。目前只有 Docker Desktop 自带的 `docker-desktop` 发行版：它是 Docker 内部用的，不能用来跑项目，也不要往里装东西。

**待做**

1. 安装 Ubuntu 24.04 并设为默认（PowerShell）。安装报错时先运行 `wsl --update` 再重试：
   ```powershell
   wsl --install -d Ubuntu-24.04
   wsl --set-default Ubuntu-24.04
   wsl -l -v
   ```
2. 在 Ubuntu 里检查环境：
   ```bash
   cat /etc/os-release | head -2   # 应为 Ubuntu 24.04
   nvidia-smi                      # 应能看到 4060Ti
   nproc                           # 应为 20
   free -g                         # WSL 可用内存，默认为 Windows 内存的一半
   ```
3. 内存不够时，在 Windows 用户目录的 `.wslconfig` 中调大 `memory=`，然后运行 `wsl --shutdown` 使其生效。
4. 装 Python 3.12，clone 项目到 `~/github/my_code`，拷 `data` 与 `scenarios`，重建 venv（editable 安装）。
5. 测速：用同一个短 PPO-M run 分别测 **CPU / GPU / GPU 加 CUDA Graphs** 三组的 steps/s，再决定默认用哪个 device。单核到 4.8GHz 时，CPU 训练可能已经够快。
6. 在新机上重跑一次定稿配置（PPO-M）作为基准，确认 gap 与原机结果一致后，再拿新机结果和论文数字比较。不同机器、不同 torch/CUDA 版本，同一种子的结果不一定完全相同。

## 9. 待确认

- 新机内存大小。
- 4060Ti 是 8G 还是 16G 版本（1080Ti 为 11G）。
- C 盘剩余空间。
