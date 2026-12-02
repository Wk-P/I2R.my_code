# Moving to the Windows host (i5-13500 + RTX 4060Ti): discussion summary

> Date: 2026-12-02. This file collects the conclusions and steps from the discussion on changing the training machine to speed up training.
> All speed-up factors are **estimates** from public benchmarks and have not been measured on the new machine yet; measured numbers take precedence.
> Install details for the old machine are in [migration.en.md](migration.en.md) (not tested; reference only).

## 1. Conclusions

- **No GPU swap** (1080Ti → 4060Ti in the current machine): training is not GPU-bound, so a new card would barely help.
- **Move to the 4060Ti Windows host and use WSL2 + Ubuntu 24.04**: the gain comes mainly from the i5-13500's single-core speed. A single run should be about 2× faster.
- The current Linux machine will no longer be used.

## 2. Why the bottleneck is the CPU

| Evidence | Where |
|---|---|
| One forward pass of the structure-aware network is about 150 small ops; on GPU the time goes into launching them from Python, not into compute (which is why v5.0.0 added CUDA Graphs) | [src/paper_rl/graph_net.py](../src/paper_rl/graph_net.py), lines 34–40 |
| The vector env is the single-process `FastDummyVecEnv` (based on `DummyVecEnv`): the 40 envs step in turn inside one process, so **one run uses about one CPU core** | [src/paper_rl/vec_env.py](../src/paper_rl/vec_env.py) |
| Training defaults to `--device cpu`; evaluation and diagnostic scripts almost all use `device="cpu"` | [src/paper_rl/train.py](../src/paper_rl/train.py) |
| All three 1080Ti cards were at 0% utilisation when checked | `nvidia-smi` |

## 3. Hardware comparison

| | Current: 2× Xeon E5-2660 v4 + 3× GTX 1080Ti | New: i5-13500 + 1× RTX 4060Ti |
|---|---|---|
| Cores / threads | 28 cores / 56 threads | 14 cores (6 performance + 8 efficiency) / 20 threads |
| Clock | 2.0GHz base, 3.2GHz turbo (about 2.6GHz all-core) | up to 4.8GHz (P-cores), up to 3.5GHz (E-cores) |
| Single-core speed (est.) | 1× | about 2.2–2.5× |
| Total multi-core (est.) | 1× | about 1.2–1.3× |
| GPU | 3 cards, driver 535, CUDA 12.2 at most | 1 card; CUDA version follows the Windows driver, so recent versions work |
| Memory | 125G (about 45G used during training) | to be confirmed |

What this means for training:

- **Single run**: about 2× faster, provided it runs on one of the 6 P-cores.
- **Parallel runs**: each run uses about one core, so about 6 fast runs fit on the P-cores at once; runs on E-cores are clearly slower.
- **Large campaigns** (such as the 63 runs of v5.0.4): total throughput is about the same as the current machine, not faster.
- The new machine suits tuning, trying new ideas, and getting a few runs done quickly.

## 4. CUDA on the current machine (no longer used; for the record)

- Driver 535; CUDA 12.2 at most.
- `.venv-gpu`: torch 2.5.1+cu121. `.venv`: torch 2.10.0 CPU build.
- The 1080Ti is a Pascal card, and newer PyTorch releases are dropping support for it.

## 5. WSL2 vs native Windows Python

**CUDA**

- WSL2 gets its CUDA driver from Windows: install the latest NVIDIA driver on Windows only and **do not install a Linux driver inside WSL**. Inside WSL, a recent torch (cu126 / cu128) installs directly with `pip install`.
- On both WSL2 and native Windows, GPU calls go through the Windows driver, so each op launch costs a little more than on native Linux. CUDA Graphs cancel out most of that cost. GPU speed is about the same on both.

**Project compatibility**

| Part | Native Windows | WSL2 |
|---|---|---|
| Running `train.py` on its own | should work (to be tested) | works |
| Queue `src/scripts/queue_runner.py` (uses `fcntl`) | does not work | works |
| Campaign launcher `src/scripts/run_campaign.py` (uses `os.killpg`, `SIGSTOP`, `SIGHUP`) | does not work | works |
| 33 `.sh` scripts, dashboard, mail | must be rewritten or dropped | mostly work as-is |

**Choice**: use WSL2 to keep the whole queue / campaign / dashboard workflow.

## 6. File location: do not run the project from `/mnt/c` or `/mnt/d`

- When WSL accesses `/mnt/*`, every file read or write is relayed through Windows. Many small files become several to tens of times slower, which hits git, imports from the venv, training logs and checkpoints, and the dashboard's scan of results.
- Keep the project in WSL's own file system: `~/github/my_code`.
- Use `/mnt/*` only for one-off transfers (`cp` into `~`).
- From Windows Explorer, WSL files are at `\\wsl$\Ubuntu-24.04\home\<user>`.

## 7. What to move

The project is 83G on the current machine:

| Content | Size | Action |
|---|---|---|
| `src` `data` `scenarios` `app` `.git` | about 0.4G | move (git clone, then copy data and scenarios) |
| `.venv` / `.venv-gpu` | 6.6G | do not move; rebuild on the new machine |
| `results` | 76G | do not move; copy single runs later if a comparison needs them |
| `logs` `archive` `paper_contents` | about 0.3G | as needed |

- Keep 30–50G free on C:.
- WSL's file system is stored on C: by default. If C: is short of space, move the whole WSL to D: (you still work under `~`, and speed is unaffected):

```powershell
wsl --shutdown
wsl --manage Ubuntu-24.04 --move D:\WSL\Ubuntu
```

## 8. Progress and steps

**Done**

- [x] WSL2 is enabled on Windows. The only distro so far is Docker Desktop's own `docker-desktop`: Docker uses it internally, so do not run the project in it or install anything into it.

**To do**

1. Install Ubuntu 24.04 and make it the default (PowerShell). If the install fails, run `wsl --update` first and try again:
   ```powershell
   wsl --install -d Ubuntu-24.04
   wsl --set-default Ubuntu-24.04
   wsl -l -v
   ```
2. Check the environment inside Ubuntu:
   ```bash
   cat /etc/os-release | head -2   # should be Ubuntu 24.04
   nvidia-smi                      # should show the 4060Ti
   nproc                           # should be 20
   free -g                         # memory available to WSL (half of Windows memory by default)
   ```
3. If memory is short, raise `memory=` in `.wslconfig` in the Windows user folder, then run `wsl --shutdown` to apply it.
4. Install Python 3.12, clone the project into `~/github/my_code`, copy `data` and `scenarios`, and rebuild the venv (editable install).
5. Benchmark: run the same short PPO-M run three ways (**CPU / GPU / GPU with CUDA Graphs**), compare steps/s, then choose the default device. With a 4.8GHz single core, CPU training may already be fast enough.
6. Re-run the final configuration (PPO-M) on the new machine as a baseline. Once its gap matches the old machine's results, compare new-machine results with the paper's numbers. Different machines and torch/CUDA versions do not always give identical results for the same seed.

## 9. Still to confirm

- Memory size of the new machine.
- Whether the 4060Ti is the 8G or the 16G model (the 1080Ti has 11G).
- Free space on C:.
