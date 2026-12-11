# 实验数据规范（schema 3）

> 2026-10-13 起（v5.0.4 及以后的批次）。字段名由用户规定：**RL_algorithm、strategies、seeds**，其余一律放进 **params**。
> v5.0.3（schema 2，字段名 learner / mechanism）由新看板后端换算成本规范显示；更早的批次只在旧看板（/classic/）。

## 0. 系列与目录（2026-12-10 起）

当前系列 **v8**（问题版本 `v8.0.0`，`paper_rl.latency.PROBLEM_VERSION`）：AR 不变；客户端到 ECU 的距离为曼哈顿距离
`d_un = |x_u − x_n| + |y_u − y_n|`（20 km × 20 km 区域按网格理解）；时延只看距离、与请求次数无关：
`D = (1/(U·M)) Σ_m Σ_u d_{u,n(m)}`（每个 service 的所有 client 距离之和，再按 client × service 取平均；最小化 D 等价于最小化距离之和），`L = D / v`。

| 内容 | 位置 |
|---|---|
| v8 精确解（AR-only / Latency-only 端点、各权重 Combined、`weights_auto.json`） | `results/v8/exact/` |
| v8 训练批次结果 | `results/v8/<批次>/<scenario>/<dir>/<exp_id>/`（manifest 的 `results_space` = `v8/<批次>`） |
| v8 批次 manifest | `logs/v8_<批次>/manifest.json`，`version` = `8.0.0-<批次名>`，`params.problem` = `v8.0.0` |
| 训练池（各系列共用） | `results/sup_diag/` |
| v7 及更早的结果（欧氏距离 / 按请求数加权时延） | `results/archive/v7/`（只移动，未删除）；散落的日志与脚本在 `results/archive/v7/_loose/` |
| v7 批次 manifest | 仍在 `logs/<批次>/`，`results_space` 已改为 `archive/v7/<space>`，并以 `.panel.json` 标为「已归档」 |

每个 run 的 `run.json` 记 `params.problem`；评估脚本遇到与当前代码不同的问题版本直接报错，不同口径的结果不会混在一起。

## 1. 字段

| 字段 | 取值 | 说明 |
|---|---|---|
| `RL_algorithm` | `PPO`、`DQN`、`DDQN` | 强化学习算法。批次里是列表，run 里是单个值 |
| `strategies` / `strategy` | `unconstraint`、`lagrangian`、`maskable`、`repair` | 约束处理策略。批次里是列表 `strategies`，run 里是单个值 `strategy` |
| `seeds` / `seed` | 整数 | 批次里是列表 `seeds`，run 里是单个值 `seed` |
| `scenarios` / `scenario` | `lt`、`eq`、`gt` | 场景 |
| `params` | 对象 | 其余所有参数。批次的 `params` 是全部 run 共用的；run 的 `params` 只放这个 run 与批次不同的参数 |

结果目录名（如 `lagrange_dqn`）只是存储路径：`results/<results_space>/<scenario>/<dir>/<exp_id>/`，`dir` 由 RL_algorithm 与 strategy 决定：

| strategy | dir |
|---|---|
| unconstraint | `ppo` / `dqn` / `ddqn` |
| lagrangian | `lagrange_<小写算法>` |
| maskable | `mask_<小写算法>` |
| repair | `repair_<小写算法>` |

## 2. 批次 manifest（`logs/<批次名>/manifest.json`）

驱动脚本**开跑前**写出完整计划，启动一个 run 时只填入它的 `exp_id`。

**写入方式（v7.0.0 起）**：训练批次一律通过 `src/shared/batch_manifest.py` 的 `TrainingBatch` 写（`start` 写批次字段，`put_run` 增加或替换 run，`update_run` 改状态与 run 的 `params`）。每次写入都会先用 `validate` 检查本规范，违反时抛出 `ValueError`，不写文件，这样问题在冒烟运行时就会暴露，而不是等到看板上才发现。现在 `latency_rl_runs.py` 和 `tune_latency.py` 都用它写入。新的驱动脚本不要自己拼 manifest。

驱动跑完冒烟运行后，在看板仓库检查看板的显示与文件是否一致，有 ERROR 就不算能用：

```bash
cd ~/projects/my-code-panel && .venv/bin/python -m backend.v2.check <批次名>    # 或 --running / --all
```

```json
{
  "schema": 3,
  "batch": "v5.0.4",
  "version": "5.0.4",
  "purpose": "main",
  "commit": "a3b2109",
  "results_space": "unified",
  "driver_pid": 12345,
  "created_at": "2026-10-14T09:00:00",
  "title": {"zh": "...", "en": "..."},
  "description": {"zh": "...", "en": "..."},

  "RL_algorithm": ["PPO", "DQN", "DDQN"],
  "strategies": ["unconstraint", "lagrangian", "maskable", "repair"],
  "seeds": [1],
  "scenarios": ["lt", "eq", "gt"],
  "params": {
    "steps": 20000000,
    "checkpoints": [1000000, 3000000, 5000000, 7500000, 10000000, 15000000],
    "net": "graph",
    "reward": "ar_pen",
    "gamma": 1.0,
    "full_episode": true,
    "train_pool": "results/sup_diag/{scen}.json",
    "data": "v4.3.1.4",
    "lambda_max": {"PPO": 2, "DQN": 1, "DDQN": 5},
    "lambda_max_from": "v5.0.3"
  },

  "runs": [
    {"key": "dqn_lagrangian", "role": "main", "group": null, "depends_on": [],
     "RL_algorithm": "DQN", "strategy": "lagrangian", "seed": 1, "scenario": "lt",
     "params": {"lambda_max": 1}, "dir": "lagrange_dqn", "exp_id": "3cf63e77"}
  ],
  "references": []
}
```

λ_max 扫描批次（v5.0.3 这类）：`strategies` 只有 `["lagrangian"]`，扫描设置放在 `params.lambda_max_sweep`：

```json
"params": {"steps": 3000000, "checkpoints": [1000000],
           "lambda_max_sweep": {"values": [1, 2, 5], "select": "三场景平均有效 gap 最小"},
           "lambda_max": {"PPO": 2, "DQN": 1, "DDQN": 5}}
```

扫描 run 的 `role` 为 `sweep`，`group` 为 `lambda_max_sweep_<RL_algorithm>`，`params.lambda_max` 为该 run 的取值；扫描结束后驱动把选定值写进批次 `params.lambda_max`（键为 RL_algorithm）。

规则：

1. 计划总数 = `len(runs)`；tune 批次的 run 逐个出现，计划总数取 `params.trials`（看板取两者中较大的）。
2. run 的 `params` 中值为 `null` 表示尚未确定（例如等待同批次扫描的 `lambda_max`），确定后驱动回填。
3. `depends_on` 列出要等待的组名；组内 run 全部结束之前，依赖它的 run 显示为「等待」。
4. `driver_pid`：驱动还活着、run 尚未全部完成时，批次显示为「运行中」。
5. `purpose` 取值：`main` 正式 / `smoke` 冒烟 / `sweep` 扫描 / `tune` 调参（Optuna 等），以及 §6 的不训练批次 `eval` / `diag` / `data`。**`tune` 批次有 run，算训练批次**（看板按 run 和驱动判断状态）；驱动结束后即视为「已完成」，被剪枝的 trial 不算中断。tune 批次的 `params` 还需要：`trials`（计划 trial 数）、`eval_every`、`target`（`{"gap"}`：g 达到即算「命中」，默认 0.05）、`value`（目标函数的写法）、`gap`（用的 gap 字段）。tune 批次另有 `study.json`，见 §2.3。
6. 驱动用 `driver_script`（相对仓库根的路径）配合 `driver_pid`，看板凭这两项判断驱动是否还在运行；只写 `driver_pid` 是错误。
7. smoke 批次：`purpose: "smoke"`，批次名以 `_smoke` 结尾；数据写 `results/smoke/`，报告写 `logs/<批次名>/report/`。
8. 报告目录（正式批次 `paper_contents/v<版本>/`）除 `report.md` / `report.en.md` 外，还有给看板画图的 `report_data.json`（学习曲线、计时）和 `lam_sweep_<算法>.json`（λ_max 扫描）。
9. `description`（中英文）：批次的详细说明——目的、设置、变体、对照、结论，可在训练后补写或更新；结果页点进批次时显示在矩阵上方。`TrainingBatch` 写 manifest 时保留磁盘上已有的 `description`。

### 2.1 评估阶段（批次 = 训练 + 评估）

一个批次由**训练**和**评估**两段组成，看板的批次列表与批次页都固定显示这两段；某段没有时显示「—」，但不隐藏。

- **计划**：训练驱动在 manifest 顶层写 `evaluation`（`TrainingBatch.start(..., evaluation=[...])`），每项至少有 `stage` 与 `set`：
  ```json
  "evaluation": [
    {"stage": "val",  "set": "val",  "n": 200,  "when": "while training", "script": "src/scripts/latency_ckpt_eval.py"},
    {"stage": "test", "set": "test", "n": 5000, "when": "after training", "script": "src/scripts/latency_ckpt_eval.py"}
  ]
  ```
  `latency_rl_runs.py` 默认就带这两段（`--no-eval` 关闭）：训练时 val 评估跟着跑，最后一个 run 结束后跑 test 评估，**都由驱动自己启动**，不另开脚本。训练已完成、评估没完成的批次：用原参数加 `--skip-done` 重启驱动，不会再训练，只跑评估。
- **进度**：评估脚本自己写 `logs/<批次名>/eval/<stage>.json`（`batch_manifest.eval_stage`，不写 manifest，避免和驱动抢写）：`status`（`running` / `finished` / `failed`）、`pid`、`script`、`set`、`n`、`runs_total`（批次 run 数）、`runs_trained`、`runs_done`（最终模型已评估的 run）、`ckpts_total` / `ckpts_done`、`started_at` / `finished_at` / `updated_at`、`log`（`logs/<批次名>/eval_<stage>.log`）、`error`。
- **看板判断**：阶段文件 `running` 且 pid 还在 → 运行中；pid 不在 → 已中断；有计划无文件 → 待评估；既无计划也无文件 → 按各 run 目录里的 `ckpt_eval.json` / `ckpt_eval_test.json`（或 `test_eval.json`）计数（旧批次）。训练与评估分开显示：批次状态只反映训练，评估有自己的状态（评估在跑不会把批次改成「运行中」）。
- **只有评估的批次**（§6 的 `purpose: eval`）：训练段显示「—」，评估段显示脚本与状态。

### 2.2 合并（主表取用另一批次的 run）

一个批次的某些目标作废、在另一批次按新规格重训后，用 manifest 顶层的 `merge` 把重训结果并进原批次的主表，**不复制、不删除任何文件**：

```json
"merge": [{"batch": "latency_joint_25m", "objectives": ["joint"], "note": "...", "at": "2026-12-10 13:10:00"}]
```

- 可选 `algos`（run 目录名，如 `["mask_ppo"]`）：只替换这些算法在这些目标上的 run，其他算法照旧用原批次的。
  例：`"merge": [{"batch": "v81_ar_mask_plain_20m", "objectives": ["ar"], "algos": ["mask_ppo"], ...}]`——主表的 Masking PPO
  用普通 MaskablePPO，原批次的 branch-k Masking PPO 标为「已替换」。
- 写入：`batch_manifest.merge_into(<原批次>, <来源批次>, [目标...], note, algos=[...])`（会校验：来源批次存在、不是自身、algos 非空）。
- 看板：原批次的结果表 / 矩阵 / 结果页中，这些目标的格子显示来源批次的 run（run 链接指向来源批次的结果目录）；原批次自己这些目标的 run 标为「已替换」，只出现在「全部 run」里作历史记录。
- 原批次的**训练**段仍只统计它自己的 run；来源批次照常单独显示。

### 2.3 调参 study（`logs/<批次名>/study.json`，tune 批次）

`tune_latency.py` 在每个评估点和每个 trial 结束时重写这个文件（先写临时文件再替换），看板的「调参」页只读它。

```
{"schema": 1, "study", "space", "scenario", "objective", "algo", "steps", "eval_every", "n_val", "trials_planned",
 "target", "value", "gap", "direction": "minimize", "best": <最好 trial 的编号或 null>,
 "importance": {<参数>: <重要性>} | null,           # 至少 3 个 trial 完成后由 Optuna 计算
 "updated_at",
 "trials": [{"number", "state": "complete|pruned|running|fail|waiting", "exp_id", "params", "value",
             "parts": {"auc", "final"}, "pruned_at", "hit_step", "train_s", "start", "end",
             "curve": [{"step", "score", "auc", "completion", "j_gap_rel", "ar_gap", "lat_gap", "pass_rate", "wall_s"}]}]}
```

**打分（2026-12-10 定）**：调参用短步数（默认每个 trial 5M）快速筛参数，好参数 = 验证集相对 gap 降得快、降得多、最后低。
- `score` = g = `ckpt_eval` 的 `gap_all`：全部验证实例的相对 gap；完成的实例取 min(gap, 1)（joint 即 (J* − max(J, 0)) / J*，与奖励 max(J, 0) + ε 一致），失败的实例取 1 + 未放置比例，所以任何失败都排在任何完成之后。
- `auc` = 到该评估点为止 g 的平均（曲线下面积），每个评估点报给剪枝器。
- trial 的 `value` = 0.5 × 全部评估点 g 的平均 + 0.5 × 最终 g，越低越好。

### 2.4 主线清单（`logs/mainline.json`）

主线的定义见 docs/mainline.md，清单的源文件是 `configs/mainline.yaml`，由 `bin/exp start configs/ops/publish_mainline.yaml` 写成 `logs/mainline.json`（logs/ 会同步到面板镜像）。

| 字段 | 含义 |
|---|---|
| `pipelines` | 主线的流水线批次名 |
| `items[]` | 主线各项：`key`（ar / lat / joint）、`label`（{zh, en}）、`batch`、可选 `match` |
| `items[].match` | 只有字段全部相等的 run 算主线，如 `{variant: w0.3}`；没有 match 时整个批次的 run 都算 |

面板据此给每个训练批次标 `line`：`main`（在 items 或 pipelines 里）或 `side`（其余训练批次）；主线批次里不满足 match 的 run 标为支线。合并进来的 run（§2.2）随所在批次。

## 3. run.json（每个 run 一份，训练开始时写入结果目录）

```json
{
  "schema": 3,
  "exp_id": "3cf63e77",
  "batch": "v5.0.4",
  "key": "dqn_lagrangian",
  "role": "main",
  "group": null,
  "version": "5.0.4",
  "commit": "a3b2109",
  "RL_algorithm": "DQN",
  "strategy": "lagrangian",
  "seed": 1,
  "scenario": "lt",
  "params": {"steps": 20000000, "net": "graph", "lambda_max": 1},
  "dir": "lagrange_dqn",
  "started_at": "2026-10-14T09:00:00",
  "argv": ["--scen", "lt", "..."]
}
```

`batch` / `key` / `role` / `group` / `params` 由驱动通过环境变量 `RUN_BATCH`、`RUN_KEY`、`RUN_ROLE`、`RUN_GROUP`、`RUN_PARAMS` 传入。训练结束后的指标仍写在 `results.json`。

### 3.1 run 的状态（manifest 里的 `status`）

| status | 含义 | 看板的判断依据 |
|---|---|---|
| `queued` | 已计划，未启动 | 结果目录不存在 |
| `running` | 训练中 | 训练进程还在，或驱动还活着且 run 的日志最近有更新 |
| `done` | 训练完成 | 结果目录里有 `results.json` |
| `failed` | 进程异常退出 / 没有最终模型 | 看板显示为「已中断」 |
| `stopped` | 被停止。若 `params.pruned_at` = 步数，表示被调参剪枝（显示「已剪枝 @步数」） | 结果目录存在但没有 `results.json` |

看板以结果目录和进程为准，manifest 里的 `status` 是驱动写下的记录，两者应当一致。

### 3.2 中间结果（每个 run 的结果目录 `results/<results_space>/<scenario>/<dir>/<exp_id>/`）

| 文件 | 谁写 | 内容 |
|---|---|---|
| `run.json` | train.py，开始时 | §3 |
| `ckpt_<步数>_<exp_id>.zip` | train.py，到达 `--checkpoints` / `--eval-every` 时 | 中间模型；步数从本 run 开始算（`--resume` 续训的 run 也一样） |
| `ckpt_eval.json` | `latency_ckpt_eval.py` 的 `store()`（tune_latency.py 每到一个评估点调用；`latency_ckpt_eval.py --batch` 事后补评估） | `{"schema": 1, "set": "val", "objective", "algo", "scenario", "steps": [{"step", "completion", "ar_gap", "lat_gap", "j_gap", "j_gap_rel", "gap_all", "score", "wall_s", ...}]}`，按步数排序，最终模型也记为一步 |
| `test_eval.json` | `latency_test_sample.py` 的 `store()`（训练结束后对 run 补测试评估；`DIR@ckpt_<步数>` 评估检查点） | `{"schema": 1, "set": "testset_v6.0.4", "n": 1000, "objective", "scenario", "evals": {"final" \| "<步数>": {"completion", "ar_gap", "lat_gap", "j_gap", "ar_gap_best", "lat_gap_best", "ar_gap_le5", "model", "seconds", "evaluated_at"}}}`；测试集、贪心单次解码，gap 相对**同一目标**的精确解（joint 相对 Combined）。`best_of` 只是诊断，不作为结果 |
| `results.json` | train.py，结束时 | 最终指标；有它才算 `done` |

**结果的口径**：一个 run 的正式结果是 `test_eval.json` 里该目标的主指标——ar → `ar_gap`，lat → `lat_gap`，joint → J 相对 gap `j_gap_rel` = (J* − J) / J*（逐实例，J* = Combined 精确解，2026-12-10 定）；目标为三场景平均 ≤ 5%。`latency_ckpt_eval.py` 的 `ckpt_eval*.json` 里 joint 的 `gap` / `pass_rate` 自带 `"gap_kind": "rel"` 时按相对 gap 计；没有该字段的旧记录，joint 的 `gap` / `pass_rate` 是 J 点数（J* − J ≤ 0.05），看板对它们只显示 `j_gap_rel`，通过率标「旧口径」。看板结果表的大字显示它（有 `final` 用 `final`，否则用最后评估的检查点并标「@步数」）；没有 `test_eval.json` 的 run 才退回 `results.json` 的 AR 相对 gap。`ckpt_eval.json`（验证集）只用于训练过程中的曲线和选模型。

看板对**任何状态**的 run 都读 `ckpt_eval.json` 的最后一步（运行中、被剪枝、中断的 run 也显示「@步数」的中间评估）。tune 的 trial 另外把 `score`、`auc`、`score_step`、`completion`、`gap`、`hit_step`、`hit_s`、`pruned_at`、`train_s`、`value` 和超参写进 manifest 里该 run 的 `params`。

## 4. 看板

- 新看板（`/`，`app/web` + `app/backend/v2/`）只显示 v5.0.3 起的批次（schema 2 / 3）；旧批次只在旧看板 `/classic/`。两边代码互不调用。
- 页面上只用本规范的名字：RL_algorithm（PPO / DQN / DDQN）、strategy（unconstraint / lagrangian / maskable / repair）、seed、params。
- 批次详情的结果矩阵：每个场景一张，行 = RL_algorithm，列 = strategy；格内为相对 gap 与容量 / 隐私违约率，或运行状态。
- run 状态：`done` 已完成 / `running` 运行中 / `waiting` 等待 / `queued` 排队中 / `stopped` 已中断 / `skipped` 未运行。
- **EXIT 只属于 maskable**：结果矩阵、变体表、「全部 run」、run 页只在 strategy = maskable 时显示 EXIT（为 0 也显示），其他 strategy 一律不显示这一项。
- **λ 只属于 lagrangian**：λ 曲线、当前 λ / 末 λ、checkpoint 的 λ 只在 strategy = lagrangian 时显示；批次里没有 lagrangian 时 λ 列整列隐藏。
- **调参页**（导航「调参」，`/tunes`、`/tunes/<批次名>`）：列出 tune 批次；单个 study 显示各 trial 的 g 曲线（最好 trial 加粗、被剪枝的虚线）、分数随 trial 与目前最好、参数与分数散点、参数重要性、全部 trial 表（分数、曲线均值、最新 g、相对 gap、完成率、超参，链接到 run 页）。数据只来自 §2.3 的 `study.json`；tune 批次的批次页仍照常显示训练和评估，并链接到调参页。

## 5. schema 2 的换算（只有 v5.0.3 及其 smoke）

| schema 2 | schema 3 |
|---|---|
| `learner`: ppo / dqn / ddqn | `RL_algorithm`: PPO / DQN / DDQN |
| `mechanism`: none / lagrange / mask / repair | `strategy`: unconstraint / lagrangian / maskable / repair |
| `algo` | `dir` |
| `steps`（run 级） | `params.steps` |
| 顶层 `lam_sweep`、`lambda_max`（键为小写算法） | `params.lambda_max_sweep`、`params.lambda_max`（键为 RL_algorithm） |
| 组 `lam_sweep_<learner>` | `lambda_max_sweep_<RL_algorithm>` |

## 6. 不训练的批次（评估 / 诊断 / 数据）

不启动训练 run、只产出报告或数据的脚本（例如 v6.0.2 EXIT 归因、v6.0.3 checkpoint 评估、v6.0.3.1 PPO 更新诊断、v6.0.4-testset 生成测试集）同样必须写 `logs/<批次名>/manifest.json`，否则看板上看不到。用 `src/shared/batch_manifest.py` 的 `nontrain_batch(...)` 包住 `main()`：开始时写 `status: running` 与 `driver_pid`，结束时写 `finished`（异常时写 `failed` 与 `error`）。

| 字段 | 含义 |
|---|---|
| `schema` | 3 |
| `purpose` | `eval`（评估已有模型）/ `diag`（诊断）/ `data`（生成数据）/ `ops`（运维操作，如面板部署，`kind: ops`，见 §7）。`tune` 只有在没有 run 时才属于这一类，有 run 时按 §2 处理 |
| `script` | 脚本路径，例如 `src/scripts/eval_ckpt_v6.py`；看板用它和 `driver_pid` 判断是否仍在运行 |
| `depends_on` | 输入批次名列表（看板上链接过去），例如 `["v6.0.0", "v6.0.1"]` |
| `inputs` / `outputs` | 非批次的输入 / 产出文件（可用 `{scen}` 占位） |
| `report_dir` | 报告目录，例如 `paper_contents/v6.0.3`；没有报告为 `null` |
| `logs` | 可选；脚本日志路径（须在 `logs/` 下）。省略时取 `logs/<批次名>/*.log` |
| `status` / `created_at` / `finished_at` / `minutes` | 运行状态与时间 |
| `commit` / `script_uncommitted` | 运行时的 HEAD，以及脚本是否有未提交改动 |
| `runs` | 空列表 |

看板：批次列表默认显示这几类（带「评估 / 诊断 / 数据」标签，进度列改为脚本与输入批次）；详情页只有「报告 / 日志」与「配置」两个页签，日志按原文显示。

## 7. 统一接口：配置、启动、进度（2026-12-10 起，唯一允许的方式）

所有实验工作（训练、精确解、选权重、评估、归档、流水线）以及运维操作（面板部署）都只能这样启动：

```
bin/exp start configs/<系列>/<实验>.yaml [--dry-run]   # 校验配置 → 写 manifest → systemd 托管运行
bin/exp stop  <批次>                                   # 停止（含全部子进程）；面板上的「停止」按钮做同样的事
bin/exp status [<批次>]                                # 单元与各步骤进度
```

- **配置**（`configs/`，不写死在代码里）：`kind: train`（一个训练批次，`driver` 即 latency_rl_runs.py 的参数）或
  `kind: pipeline`（`steps`：`id`、`desc`、`run` = endpoints | weights | combined | train | script、`with`、`after` 依赖、
  `lane` 同一 lane 顺序执行、`foreach` 展开）或 `kind: ops`（同一调度器，不需要 problem，只允许 `run: script` 步骤，
  manifest `purpose: "ops"`；例如 `configs/ops/panel_deploy.yaml`）。`batch`、`label`、`title`、`desc` 必填；每一步必须有 `desc`。
  train / pipeline 的问题定义在 `configs/<系列>/problem.yaml`（paper_rl.latency 读取）。
- **面板部署**：`bin/exp start configs/ops/panel_deploy.yaml`。步骤 check → push → pull（镜像）→ build（镜像上构建前端）→
  restart_remote ∥ fetch_static（前端包拷回本机）→ restart_local → verify（两边同一提交、同一前端包），脚本
  `src/ops/panel_deploy.py`，设置在配置的 `deploy` 段。只部署已提交的代码；backend/ 有未提交改动时 check 失败。
- **manifest** 增加：`config`（完整配置）、`config_path`、`desc`、`unit`（systemd 单元 `exp-<批次>`）、`launched_by: "exp"`、
  子批次的 `parent`。`exp start` 在任何进程运行前就写好 manifest，面板从第一秒可见。
- **进度** `logs/<批次>/progress.json`（调度器每 5 秒写）：`status`、`pct`、`heartbeat`、`steps[]`（`id`、`desc`、`status` =
  pending | running | done | skipped | failed | stopped | cancelled、`done`/`total`、`eta_s`、`after`、`child`、`log`、`error`）。
  心跳超过 2 分钟视为失联，面板按「已中断」显示并提示。
- **失败**：任一步失败 → 其余运行中的步骤被停止、未开始的取消、批次 `failed` 并记 `error`；systemd 单元结束，不留孤儿进程。
- **约束**：`.claude/hooks/block_direct_launch.py` 拦截在 shell 里直接/后台启动实验脚本，以及手动部署面板
  （重启 mcpanel 单元、经 ssh 在镜像上 pull / 构建）；面板检查
  （`backend.v2.check`）对 2026-12-10 19:00 之后创建、却不是 `launched_by: "exp"` 的批次报错。
