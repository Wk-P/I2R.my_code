#!/usr/bin/env python3
"""exp: the ONE way to start, stop and inspect experiment work (docs/data_spec.md §7).

    bin/exp start configs/v8/pipeline.yaml [--dry-run] [--allow-dirty]
    bin/exp stop  <batch>
    bin/exp status [<batch>]

A config file (configs/<series>/*.yaml) says what runs, with a descriptive string for the batch and every step:
    kind: train      one training batch: src/scripts/latency_rl_runs.py with the config's `driver` arguments
    kind: pipeline   steps with dependencies (`after`) and lanes (steps of one lane run one after another), run by
                     the generic scheduler below; step kinds: endpoints | weights | combined | train | script
    kind: ops        operations that are no experiment (e.g. configs/ops/panel_deploy.yaml): the same scheduler, no
                     problem file, only script steps; manifest purpose "ops"
`exp start` validates the config, writes the batch manifest (config, descriptions, unit) BEFORE anything runs, and
hands the work to systemd (`systemd-run --user`, unit exp-<batch>): the work survives the session, every child process
is in the unit's cgroup (stopping or failing never leaves orphans), and `exp stop` / the panel's stop button end it.
The scheduler writes logs/<batch>/progress.json (every step: description, status, done/total, ETA, child batch) every
few seconds; the panel shows it from the first second. `exp run` (the unit's command) refuses to run outside systemd.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
from shared import batch_manifest as BM  # noqa: E402

PY = str(ROOT / ".venv" / "bin" / "python")
LOGS = ROOT / "logs"
KINDS = ("train", "pipeline", "ops")
STEPPED = ("pipeline", "ops")         # kinds run by the scheduler
STEP_KINDS = ("endpoints", "weights", "combined", "train", "script")
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
TICK = 5                                  # seconds between scheduler passes / progress.json writes
DRIVER = "src/scripts/latency_rl_runs.py"


# ── config ─────────────────────────────────────────────────────────────────────────────────────────────────────
def load(path: str | Path) -> dict:
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    c = yaml.safe_load(p.read_text(encoding="utf-8"))
    c["_path"] = str(p.relative_to(ROOT))
    return c


def _fmt(x, env: dict):
    if isinstance(x, str):
        return x.format(**env) if env else x
    if isinstance(x, list):
        return [_fmt(v, env) for v in x]
    if isinstance(x, dict):
        return {k: _fmt(v, env) for k, v in x.items()}
    return x


def expand(steps: list[dict]) -> list[dict]:
    """foreach: {var: [values]} -> one step per combination, {var} substituted in every string."""
    out = []
    for s in steps:
        fe = s.get("foreach") or {}
        keys = list(fe)
        for vals in itertools.product(*(fe[k] for k in keys)) if keys else [()]:
            env = dict(zip(keys, vals))
            out.append(_fmt({k: v for k, v in s.items() if k != "foreach"}, env))
    return out


def validate(c: dict) -> list[str]:
    bad = []
    if c.get("kind") not in KINDS:
        bad.append(f"kind {c.get('kind')!r} not in {KINDS}")
    if not NAME_RE.match(str(c.get("batch") or "")):
        bad.append(f"batch {c.get('batch')!r}: lower-case name required")
    for k in ("title", "desc", "label"):
        if not c.get(k):
            bad.append(f"{k} missing (descriptive strings are required)")
    if c.get("problem") and not (ROOT / c["problem"]).is_file():
        bad.append(f"problem file {c['problem']} missing")
    if c.get("kind") == "train":
        d = c.get("driver") or {}
        for k in ("space", "steps", "objectives", "algos"):
            if k not in d:
                bad.append(f"driver.{k} missing")
    if c.get("kind") in ("train", "pipeline") and not c.get("problem"):
        bad.append("problem missing")
    if c.get("kind") in STEPPED:
        steps = expand(c.get("steps") or [])
        ids = [s.get("id") for s in steps]
        if len(set(ids)) != len(ids):
            bad.append("step ids not unique")
        for s in steps:
            if c.get("kind") == "ops" and s.get("run") != "script":
                bad.append(f"step {s.get('id')}: an ops batch runs only script steps")
            if s.get("run") not in STEP_KINDS:
                bad.append(f"step {s.get('id')}: run {s.get('run')!r} not in {STEP_KINDS}")
            if not s.get("desc"):
                bad.append(f"step {s.get('id')}: desc missing")
            for a in s.get("after") or []:
                if a not in ids:
                    bad.append(f"step {s.get('id')}: after {a!r} is no step")
            if s.get("run") == "train":
                try:
                    t = load(s["with"]["config"])
                    if t.get("kind") != "train":
                        bad.append(f"step {s['id']}: {s['with']['config']} is not kind train")
                    bad += [f"{s['with']['config']}: {x}" for x in validate(t)]
                except Exception as e:  # noqa: BLE001
                    bad.append(f"step {s.get('id')}: train config: {e}")
            if s.get("run") == "script" and not (ROOT / (s.get("with") or {}).get("script", "")).is_file():
                bad.append(f"step {s.get('id')}: script missing")
        # one training batch = one driver at a time: its manifest, val watcher and test eval cover the whole batch,
        # so train steps writing the same batch must share a lane (run one after another), never run side by side
        lanes: dict[str, set] = {}
        for s in steps:
            if s.get("run") == "train":
                try:
                    tb = load(s["with"]["config"]).get("batch")
                except Exception:  # noqa: BLE001  (reported above)
                    continue
                lanes.setdefault(tb, set()).add(s.get("lane") or s.get("id"))
        for tb, ls in lanes.items():
            if len(ls) > 1:
                bad.append(f"train batch {tb} is written by steps on lanes {sorted(ls)}: put them on one lane, or run "
                           f"one step over all scenarios (one driver per batch)")
    return bad


def pick_weights(vpw: dict, weights: list[float]) -> list[float]:
    """variants_per_weight.only: train just these of the chosen weights (e.g. the main-line weight)."""
    only = vpw.get("only")
    if only is None:
        return weights
    missing = [w for w in only if not any(abs(w - c) < 1e-9 for c in weights)]
    if missing:
        raise RuntimeError(f"variants_per_weight.only {missing} not among the chosen weights {weights}")
    return [w for w in weights if any(abs(w - o) < 1e-9 for o in only)]


def driver_args(t: dict, scen: str | None, parent: str | None, weights: list[float] | None) -> list[str]:
    """argv of latency_rl_runs.py for a train config (key -> --key; lists comma-joined; true -> flag)."""
    d = dict(t["driver"])
    if scen:
        d["scen"] = [scen]
    vpw = d.pop("variants_per_weight", None)
    if vpw is not None:
        if not weights:
            raise RuntimeError(f"{t['_path']}: variants_per_weight needs the chosen weights (weights step)")
        weights = pick_weights(vpw, weights)
        d["variants"] = {vpw["name"].format(w=f"{w:g}"): {**vpw.get("args", {}), "j_w_ar": w} for w in weights}
    argv = []
    for k, v in d.items():
        flag = "--" + k.replace("_", "-")
        if k == "variants":
            v = json.dumps({name: [x for kk, vv in args.items() for x in
                                   ("--" + kk.replace("_", "-"), json.dumps(vv) if isinstance(vv, (dict, list)) else repr(vv) if isinstance(vv, float) else str(vv))]
                            for name, args in v.items()})
        elif isinstance(v, bool):
            if v:
                argv.append(flag)
            continue
        elif isinstance(v, list):
            v = ",".join(map(str, v))
        argv += [flag, str(v)]
    argv += ["--batch", t["batch"], "--label", t["label"], "--title", t["title"], "--desc", t["desc"],
             "--config", t["_path"]]
    if parent:
        argv += ["--parent", parent]
    return argv


# ── problem-dependent helpers (exact solutions) ────────────────────────────────────────────────────────────────
class Problem:
    def __init__(self, path: str):
        self.p = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
        self.exact = ROOT / self.p["exact_dir"]                               # AR-only / Latency-only endpoints
        self.comb = ROOT / self.p.get("combined_dir", self.p["exact_dir"])    # Combined per weight, weights_auto.json

    def size(self, which: str) -> int:
        return int(self.p["sets"][which]["size"])

    @staticmethod
    def lines(p: Path) -> int:
        try:
            with open(p, "rb") as fh:
                return sum(1 for x in fh if x.strip())
        except FileNotFoundError:
            return 0

    def weights(self) -> list[float] | None:
        p = self.comb / "weights_auto.json"
        return [float(w) for w in json.loads(p.read_text())["chosen_w_ar"]] if p.exists() else None


# ── scheduler ─────────────────────────────────────────────────────────────────────────────────────────────────
class Step:
    def __init__(self, spec: dict):
        self.spec, self.id, self.desc = spec, spec["id"], spec["desc"]
        self.kind, self.lane, self.after = spec["run"], spec.get("lane") or spec["id"], list(spec.get("after") or [])
        self.w = spec.get("with") or {}
        self.status, self.done, self.total = "pending", 0, None
        self.started = self.finished = None
        self.done0, self.t_rate = 0, None
        self.cmds: list[list[str]] = []
        self.proc: subprocess.Popen | None = None
        self.child, self.error, self.note = None, None, None
        self.log = None

    def row(self) -> dict:
        eta = None
        if self.status == "running" and self.total and self.t_rate and self.done > self.done0:
            rate = (self.done - self.done0) / max(time.time() - self.t_rate, 1e-9)
            eta = round((self.total - self.done) / rate) if rate > 0 else None
        return {"id": self.id, "desc": self.desc, "kind": self.kind, "lane": self.lane, "after": self.after,
                "status": self.status, "done": self.done, "total": self.total, "eta_s": eta,
                "started_at": self.started, "finished_at": self.finished, "log": self.log, "child": self.child,
                "error": self.error, "note": self.note, "with": self.w}


class Scheduler:
    def __init__(self, c: dict):
        self.c, self.batch = c, c["batch"]
        self.dir = LOGS / self.batch
        self.dir.mkdir(parents=True, exist_ok=True)
        self.prob = Problem(c["problem"]) if c.get("problem") else None     # ops batches have none
        self.steps = [Step(s) for s in expand(c["steps"])]
        self.by = {s.id: s for s in self.steps}
        self.stop_req = False
        self.t0 = time.time()

    # progress of a step, from its outputs (works for resumed steps too)
    def measure(self, s: Step) -> None:
        P, w = self.prob, s.w
        if s.kind == "script":
            return                                # no measurable output: status only
        if s.kind == "endpoints":
            s.total = P.size(w["set"])
            s.done = min(P.lines(P.exact / f"{w['set']}_{w['scen']}.jsonl"), s.total)
        elif s.kind == "weights":
            grid = [round(float(x), 4) for x in _arange(w.get("step", 0.05))]
            scens = ("lt", "eq", "gt")
            s.total = len(grid) * len(scens) + 1
            s.done = sum(P.lines(P.comb / f"combined_w{g:g}_calib_{sc}.jsonl") >= P.size("calib")
                         for g in grid for sc in scens) + (P.weights() is not None)
        elif s.kind == "combined":
            W = P.weights() or []
            n = P.size(w["set"])
            s.total = len(W) * n or None
            s.done = sum(min(P.lines(P.comb / f"combined_w{x:g}_{w['set']}_{w['scen']}.jsonl"), n) for x in W)
        elif s.kind == "train":
            t = load(w["config"])
            d = t["driver"]
            nvar = len(pick_weights(d["variants_per_weight"], self.prob.weights() or [])) if "variants_per_weight" in d else max(len(d.get("variants") or {}), 1)
            s.total = len(d["algos"]) * len(d["objectives"]) * len(d.get("seeds") or [1]) * nvar or None   # None: weights unknown yet
            m = BM_read(t["batch"])
            runs = [r for r in (m.get("runs") or []) if r.get("scenario") == w.get("scen")]
            s.done = sum(r.get("status") == "done" for r in runs)
            s.child = t["batch"]
            ev = {e.get("stage"): e for e in (m.get("evaluation") or [])}
            s.note = f"{len(runs)} 个 run 已登记" + ("" if not ev else "；评估阶段：" + "、".join(ev))

    def complete(self, s: Step) -> bool:
        self.measure(s)
        if s.kind == "train":
            return False                      # the driver decides (skip_done); always run it
        return s.total is not None and s.done >= s.total

    def commands(self, s: Step) -> list[list[str]]:
        w = s.w
        if s.kind == "endpoints":
            return [[PY, "src/scripts/j_endpoints.py", "--set", w["set"], "--scen", w["scen"],
                     "--workers", str(w.get("workers", 20))]]
        if s.kind == "weights":
            return [[PY, "src/scripts/j_weights_auto.py", "--k", str(w.get("k", 5)), "--step", str(w.get("step", 0.05)),
                     "--workers", str(w.get("workers", 12))]]
        if s.kind == "combined":
            W = self.prob.weights()
            if not W:
                raise RuntimeError("no weights_auto.json")
            n = self.prob.size(w["set"])
            return [[PY, "src/scripts/j_endpoints.py", "--set", w["set"], "--scen", w["scen"], "--combined",
                     "--w", repr(float(x)), "--workers", str(w.get("workers", 12))] for x in W
                    if Problem.lines(self.prob.comb / f"combined_w{x:g}_{w['set']}_{w['scen']}.jsonl") < n]
        if s.kind == "train":
            t = load(w["config"])
            return [[PY, DRIVER, *driver_args(t, w.get("scen"), self.batch, self.prob.weights())]]
        if s.kind == "script":
            return [[PY, w["script"], *map(str, w.get("args") or [])]]
        raise ValueError(s.kind)

    def write(self, status: str | None = None, **extra) -> None:
        rows = [s.row() for s in self.steps]
        tot = [(min(r["done"] / r["total"], 1.0) if r["total"] else (1.0 if r["status"] in ("done", "skipped") else 0.0))
               for r in rows]
        doc = {"batch": self.batch, "config_path": self.c["_path"], "desc": self.c["desc"], "unit": os.environ.get("EXP_UNIT"),
               "heartbeat": time.time(), "started_at": self.t0, "status": status or "running",
               "pct": round(100 * sum(tot) / len(tot), 1) if tot else 0.0, "steps": rows, **extra}
        tmp = self.dir / "progress.json.tmp"
        tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1))
        os.replace(tmp, self.dir / "progress.json")

    def log(self, msg: str) -> None:
        with open(self.dir / "scheduler.log", "a") as fh:
            fh.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")

    def start_step(self, s: Step) -> None:
        if s.kind != "train" and self.complete(s):
            s.status, s.finished = "skipped", time.time()
            s.note = "输出已完整，跳过"
            self.log(f"skip  {s.id} (already complete)")
            return
        s.cmds = self.commands(s)
        if not s.cmds:
            s.status, s.finished = "skipped", time.time()
            return
        s.status, s.started, s.t_rate = "running", time.time(), time.time()
        s.done0 = s.done
        s.log = f"logs/{self.batch}/{s.id}.log"
        self.log(f"start {s.id}: {s.desc}")
        self._next_cmd(s)

    def _next_cmd(self, s: Step) -> None:
        cmd = s.cmds.pop(0)
        fh = open(ROOT / s.log, "a")
        fh.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] $ {' '.join(cmd)}\n")
        fh.flush()
        s.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
                                  env=dict(os.environ, **({"PROBLEM_CONFIG": str(ROOT / self.c["problem"])}
                                                          if self.c.get("problem") else {})))

    def poll(self, s: Step) -> None:
        rc = s.proc.poll()
        if rc is None:
            return
        if rc != 0:
            s.status, s.finished, s.error = "failed", time.time(), f"exit {rc}（见 {s.log}）"
            self.log(f"FAIL  {s.id}: exit {rc}")
            return
        if s.cmds:
            self._next_cmd(s)
            return
        self.measure(s)
        s.status, s.finished = "done", time.time()
        self.log(f"done  {s.id}")

    def kill_all(self, why: str) -> None:
        for s in self.steps:
            if s.status == "running" and s.proc and s.proc.poll() is None:
                try:
                    os.killpg(s.proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        deadline = time.time() + 60
        for s in self.steps:
            if s.status == "running" and s.proc:
                try:
                    s.proc.wait(max(deadline - time.time(), 1))
                except subprocess.TimeoutExpired:
                    os.killpg(s.proc.pid, signal.SIGKILL)
                s.status, s.finished, s.note = "stopped", time.time(), why
        for s in self.steps:
            if s.status == "pending":
                s.status, s.note = "cancelled", why

    def run(self) -> int:
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop_req", True))
        signal.signal(signal.SIGINT, lambda *_: setattr(self, "stop_req", True))
        self.log(f"scheduler start: {self.c['_path']} ({len(self.steps)} steps)")
        for s in self.steps:
            self.measure(s)
        while True:
            if self.stop_req:
                self.kill_all("手动停止")
                self.log("stopped by request")
                self.write("stopped")
                BM.write(self.batch, status="stopped", finished_at=BM._now())
                return 0
            for s in self.steps:
                if s.status == "running":
                    self.poll(s)
                    if s.status == "running":
                        self.measure(s)
            failed = [s for s in self.steps if s.status == "failed"]
            if failed:
                self.kill_all(f"步骤 {failed[0].id} 失败，其余停止")
                err = f"step {failed[0].id}: {failed[0].error}"
                self.write("failed", error=err)
                BM.write(self.batch, status="failed", error=err, finished_at=BM._now())
                return 1
            busy = {s.lane for s in self.steps if s.status == "running"}
            for s in self.steps:                            # declared order = order within a lane
                if s.status != "pending" or s.lane in busy:
                    continue
                if any(x.lane == s.lane and x.status == "pending" for x in self.steps[:self.steps.index(s)]):
                    continue                                # an earlier step of the lane is still waiting
                if all(self.by[a].status in ("done", "skipped") for a in s.after):
                    self.start_step(s)
                    if s.status == "running":
                        busy.add(s.lane)
            self.write()
            if all(s.status in ("done", "skipped") for s in self.steps):
                self.log("ALL_DONE")
                self.write("finished")
                BM.write(self.batch, status="finished", finished_at=BM._now())
                return 0
            time.sleep(TICK)


def _arange(step: float) -> list[float]:
    n = int(round(1.0 / step))
    return [i * step for i in range(1, n)]


def BM_read(batch: str) -> dict:
    p = LOGS / batch / "manifest.json"
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


# ── commands ──────────────────────────────────────────────────────────────────────────────────────────────────
def unit_of(batch: str) -> str:
    return f"exp-{batch.replace('.', '-')}"


def unit_active(unit: str) -> bool:
    return subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode == 0


def cmd_start(a) -> int:
    c = load(a.config)
    bad = validate(c)
    if bad:
        print("配置有误：\n  " + "\n  ".join(bad))
        return 2
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "configs", "bin"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    if dirty and not a.allow_dirty:
        print("src/ configs/ bin/ 有未提交的改动，先提交（批次要记录可复现的 commit）：\n" + dirty)
        return 2
    unit = unit_of(c["batch"])
    if unit_active(unit):
        print(f"{unit} 正在运行；先 bin/exp stop {c['batch']}")
        return 2
    plan = expand(c["steps"]) if c["kind"] in STEPPED else None
    print(f"批次 {c['batch']}（{c['kind']}）：{c['desc']}")
    for s in plan or []:
        print(f"  [{s.get('lane', s['id'])}] {s['id']}: {s['desc']}" + (f"  (after {', '.join(s['after'])})" if s.get("after") else ""))
    if a.dry_run:
        return 0
    cfg = {k: v for k, v in c.items() if not k.startswith("_")}
    common = dict(config=cfg, config_path=c["_path"], desc=c["desc"], label=c["label"], unit=unit, launched_by="exp")
    if c["kind"] in STEPPED:
        prob = yaml.safe_load((ROOT / c["problem"]).read_text()) if c.get("problem") else {}
        BM.write(c["batch"], **BM.plan(c["batch"], "ops" if c["kind"] == "ops" else "data", __file__,
                                       {"zh": c["title"], "en": c.get("title_en") or c["title"]},
                                       outputs=sorted({prob[k] + "/" for k in ("exact_dir", "combined_dir") if k in prob}),
                                       version=prob.get("version")),
                 status="queued", created_at=BM._now(), finished_at=None, error=None, **common)
    (LOGS / c["batch"]).mkdir(parents=True, exist_ok=True)
    out = LOGS / c["batch"] / "exp.out"
    cmd = ["systemd-run", "--user", f"--unit={unit}", "--collect", f"--working-directory={ROOT}",
           "-p", "KillMode=control-group", "-p", "TimeoutStopSec=90",
           "-p", f"StandardOutput=append:{out}", "-p", f"StandardError=append:{out}",
           f"--setenv=EXP_UNIT={unit}", "--setenv=PYTHONUNBUFFERED=1", f"--setenv=PATH={os.environ.get('PATH', '')}",
           f"--setenv=HOME={os.environ.get('HOME', '')}",
           PY, str(Path(__file__).resolve()), "run", c["_path"]]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(r.stderr)
        if c["kind"] in STEPPED:
            BM.write(c["batch"], status="failed", error=f"systemd-run: {r.stderr.strip()[:300]}", finished_at=BM._now())
        return 1
    print(f"已启动：systemd 单元 {unit}；面板批次 {c['batch']}；停止：bin/exp stop {c['batch']}")
    return 0


def cmd_run(a) -> int:
    if not os.environ.get("EXP_UNIT") or not os.environ.get("INVOCATION_ID"):
        print("exp run 只能由 bin/exp start 经 systemd 启动")
        return 2
    c = load(a.config)
    if c.get("problem"):
        os.environ["PROBLEM_CONFIG"] = str(ROOT / c["problem"])
    if c["kind"] == "train":
        argv = [PY, DRIVER, *driver_args(c, None, None, Problem(c["problem"]).weights())]
        os.execv(PY, argv)
    BM.write(c["batch"], status="running", driver_pid=os.getpid(), started_at=BM._now())
    return Scheduler(c).run()


def cmd_stop(a) -> int:
    unit = unit_of(a.batch)
    if not unit_active(unit):
        print(f"{unit} 没有在运行")
        return 1
    r = subprocess.run(["systemctl", "--user", "stop", unit])
    print(f"已停止 {unit}" if r.returncode == 0 else f"停止 {unit} 失败")
    return r.returncode


def cmd_status(a) -> int:
    out = subprocess.run(["systemctl", "--user", "list-units", "exp-*", "--all", "--no-legend", "--plain"],
                         capture_output=True, text=True).stdout.strip()
    print("systemd 单元：\n" + (out or "  （无）"))
    names = [a.batch] if a.batch else [p.parent.name for p in LOGS.glob("*/progress.json")]
    for b in names:
        p = LOGS / b / "progress.json"
        if not p.exists():                       # a training batch (no steps): its runs from the manifest
            m = LOGS / b / "manifest.json"
            if m.exists():
                man = json.loads(m.read_text())
                runs = man.get("runs") or []
                cnt = {}
                for r in runs:
                    cnt[r.get("status")] = cnt.get(r.get("status"), 0) + 1
                print(f"\n{b}  {man.get('desc') or ''}"[:120])
                print("  runs: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items(), key=lambda x: str(x[0]))) + f"（共 {len(runs)}）")
                for s in sorted((LOGS / b / "eval").glob("*.json")):
                    e = json.loads(s.read_text())
                    st, nd = e.get("status"), e.get("runs_done") or 0
                    if st == "finished" and nd < len(runs):          # an earlier pass over fewer runs (as the panel)
                        st = "partial" if nd else "pending"
                    print(f"  评估 {e.get('stage')}: {st}  {nd}/{len(runs)} 个 run")
            continue
        d = json.loads(p.read_text())
        age = time.time() - d.get("heartbeat", 0)
        print(f"\n{b}  {d['status']}  {d['pct']}%  （心跳 {age:.0f} 秒前）  {d['desc'][:60]}")
        for s in d["steps"]:
            prog = f"{s['done']}/{s['total']}" if s["total"] else ""
            eta = f" 约 {s['eta_s'] // 60} 分钟" if s.get("eta_s") else ""
            print(f"  {s['status']:9s} {s['id']:22s} {prog:>12s}{eta}  {s['desc'][:50]}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="exp", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("start")
    p.add_argument("config")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-dirty", action="store_true")
    p = sub.add_parser("run")
    p.add_argument("config")
    p = sub.add_parser("stop")
    p.add_argument("batch")
    p = sub.add_parser("status")
    p.add_argument("batch", nargs="?")
    a = ap.parse_args()
    return {"start": cmd_start, "run": cmd_run, "stop": cmd_stop, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
