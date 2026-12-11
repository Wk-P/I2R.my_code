"""logs/<batch>/manifest.json, the panel's only view of a batch (docs/data_spec.md). Every driver writes it through
this module, which checks the contract on every write (validate) so a batch the panel would show wrongly fails at
the smoke run instead of on the panel:

- TrainingBatch: a batch that launches training runs (purpose main / smoke / sweep / tune), used by
  latency_rl_runs.py and tune_latency.py. Run status and the per-run params are updated with put_run / update_run.
- nontrain_batch: a batch that trains nothing -- an evaluation, a diagnosis or a data build (§6).

The v2 panel lists a batch only through logs/<batch>/manifest.json; a script that writes a report or a data set but
launches no training run wraps its main() in `nontrain_batch(...)` so it shows up there with its status, inputs,
report and log:

    with nontrain_batch("v6.0.3", "eval", __file__, {"zh": "...", "en": "..."}, depends_on=["v6.0.0", "v6.0.1"],
                        report_dir="paper_contents/v6.0.3"):
        main()
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
PURPOSES = ("eval", "diag", "data", "tune", "ops")   # nontrain purposes; tune with runs is a training batch (§2);
                                                     # ops: operations run by bin/exp (kind ops, e.g. panel deploy)
TRAIN_PURPOSES = ("main", "smoke", "sweep", "tune")
RUN_STATUS = ("queued", "running", "done", "failed", "stopped")   # stopped + params.pruned_at = pruned (tune)
RUN_KEYS = ("key", "role", "group", "RL_algorithm", "strategy", "seed", "scenario", "dir", "exp_id", "status", "params")


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _commit(script: str) -> tuple[str | None, bool]:
    """(short HEAD, whether the script differs from HEAD or is untracked)."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain", "--", script], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return head or None, bool(st)
    except OSError:
        return None, False


def _alive_driver(pid, script: str | None) -> bool:
    """pid is alive and its command line runs `script` (a reused pid running something else does not count)."""
    try:
        cmd = Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except (OSError, ValueError):
        return False
    return not script or Path(script).name in cmd


def write(batch: str, /, **fields) -> Path:
    """Create or update logs/<batch>/manifest.json (atomic); fields are merged into what is there."""
    d = LOGS / batch
    d.mkdir(parents=True, exist_ok=True)
    p = d / "manifest.json"
    try:
        man = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        man = {}
    man.update(fields)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(man, indent=2, ensure_ascii=False))
    tmp.replace(p)
    return p


EVAL_STATUS = ("running", "finished", "failed")


def eval_stage(batch: str, stage: str, **fields) -> Path:
    """logs/<batch>/eval/<stage>.json: one evaluation stage of a batch (docs/data_spec.md §2.1), written by the
    evaluation script itself (latency_ckpt_eval.py) -- never by the training driver, so the two never race on
    manifest.json. Fields are merged into what is there; written atomically."""
    if fields.get("status") is not None and fields["status"] not in EVAL_STATUS:
        raise ValueError(f"eval stage {stage}: status {fields['status']!r} not in {EVAL_STATUS}")
    d = LOGS / batch / "eval"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{stage}.json"
    try:
        cur = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        cur = {}
    cur.update(fields, stage=stage, updated_at=_now())
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cur, indent=1, ensure_ascii=False))
    tmp.replace(p)
    return p


def merge_into(batch: str, source: str, objectives: list[str], note: str | None = None,
               algos: list[str] | None = None) -> Path:
    """Declare that `batch`'s main table takes `objectives` from batch `source` (docs/data_spec.md §2.2): the panel
    shows source's runs of those objectives in batch's results / matrix, and batch's own runs of them as superseded.
    algos (run dir names, e.g. ["mask_ppo"]) limits the merge to those algorithms; None = every algorithm.
    Nothing is copied or deleted. Replaces an earlier declaration for the same source; validated before writing."""
    p = LOGS / batch / "manifest.json"
    man = json.loads(p.read_text(encoding="utf-8"))
    merge = [m for m in man.get("merge") or [] if m.get("batch") != source]
    merge.append({"batch": source, "objectives": list(objectives), **({"algos": list(algos)} if algos else {}),
                  "note": note, "at": _now()})
    bad = validate({**man, "merge": merge})
    if bad:
        raise ValueError(f"logs/{batch}/manifest.json breaks docs/data_spec.md: " + "; ".join(bad))
    return write(batch, merge=merge)


def plan(batch: str, purpose: str, script: str, title: dict, depends_on=(), report_dir: str | None = None,
         outputs=(), logs=None, inputs=(), version: str | None = None, links=()) -> dict:
    """The fixed fields of a non-training manifest (docs/data_spec.md §6)."""
    assert purpose in PURPOSES, purpose
    script = str(Path(script).resolve().relative_to(ROOT))
    commit, dirty = _commit(script)
    man = {"schema": 3, "batch": batch, "version": version or batch, "purpose": purpose, "script": script,
           "commit": commit, "script_uncommitted": dirty, "title": title, "depends_on": list(depends_on),
           "inputs": list(inputs), "report_dir": report_dir, "outputs": list(outputs), "runs": [], "references": [],
           "links": list(links)}   # v6.1.0: [{"zh", "en", "url"}] shown on the batch page
    if logs is not None:
        man["logs"] = list(logs)
    return man


@contextmanager
def nontrain_batch(batch: str, purpose: str, script: str, title: dict, **kw):
    """Write the manifest as running (driver_pid = this process), then finished / failed when the block ends."""
    t0 = time.time()
    write(batch, **plan(batch, purpose, script, title, **kw), status="running", driver_pid=os.getpid(),
          created_at=_now(), finished_at=None)
    try:
        yield
    except BaseException as e:
        write(batch, status="failed", error=f"{e.__class__.__name__}: {e}"[:500], finished_at=_now(),
              minutes=round((time.time() - t0) / 60, 1))
        raise
    write(batch, status="finished", finished_at=_now(), minutes=round((time.time() - t0) / 60, 1))


def validate(man: dict) -> list[str]:
    """Contract problems of a manifest (empty = fine); what my-code-panel's backend.v2.check would report as ERROR."""
    bad = []
    if man.get("schema") != 3:
        bad.append(f"schema {man.get('schema')!r} != 3")
    purpose, runs = man.get("purpose", "main"), man.get("runs") or []
    if purpose not in TRAIN_PURPOSES + PURPOSES:
        bad.append(f"purpose {purpose!r} unknown")
    if runs and purpose not in TRAIN_PURPOSES:
        bad.append(f"purpose {purpose!r} with runs")
    if man.get("driver_pid") and not (man.get("driver_script") or man.get("script")):
        bad.append("driver_pid without driver_script / script")
    if runs and not man.get("results_space"):
        bad.append("runs without results_space")
    seen = set()
    for r in runs:
        miss = [k for k in RUN_KEYS if k not in r or (r[k] in (None, "") and k not in ("group",))]
        if miss:
            bad.append(f"run {r.get('key')}: missing {', '.join(miss)}")
        if r.get("status") not in RUN_STATUS:
            bad.append(f"run {r.get('key')}: status {r.get('status')!r} not in {RUN_STATUS}")
        if r.get("exp_id") in seen:
            bad.append(f"run {r.get('key')}: exp_id {r.get('exp_id')} twice")
        seen.add(r.get("exp_id"))
    for m in man.get("merge") or []:
        if not isinstance(m, dict) or not isinstance(m.get("batch"), str) or not m.get("objectives"):
            bad.append(f"merge entry {m!r}: needs batch and objectives")
        elif m["batch"] == man.get("batch"):
            bad.append("merge entry names the batch itself")
        elif not (LOGS / m["batch"] / "manifest.json").is_file():
            bad.append(f"merge entry: no batch {m['batch']}")
        elif "algos" in m and not (isinstance(m["algos"], list) and m["algos"] and all(isinstance(x, str) for x in m["algos"])):
            bad.append(f"merge entry {m!r}: algos must be a non-empty list of algorithm names")
    for s in man.get("evaluation") or []:
        if not isinstance(s, dict) or not s.get("stage") or not s.get("set"):
            bad.append(f"evaluation entry {s!r}: needs stage and set")
    planned = (man.get("params") or {}).get("trials")
    if planned is not None and not isinstance(planned, int):
        bad.append("params.trials is not an int")
    return bad


class TrainingBatch:
    """logs/<batch>/manifest.json of a batch that trains (docs/data_spec.md §2). Thread-safe; every write validates
    the whole manifest and raises ValueError on a contract problem.

        tb = TrainingBatch("latency_full_15m")          # .old = the manifest already there ({} if none)
        tb.start("main", __file__, results_space=..., title=..., params=..., ...)
        tb.put_run({...full run...}, same=lambda r: r["exp_id"] == eid, log=path)   # add or replace
        tb.update_run(eid, "done", train_s=1234)        # status and params of an existing run
    """

    def __init__(self, batch: str):
        self.batch, self.dir = batch, LOGS / batch
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path, self.lock = self.dir / "manifest.json", threading.Lock()
        try:
            self.old = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self.old = {}
        self.m: dict = {}

    def start(self, purpose: str, script: str, **fields) -> None:
        """The batch fields; kept from an earlier manifest: created_at, groups, references, runs (and whatever
        `fields` does not set)."""
        assert purpose in TRAIN_PURPOSES, purpose
        pid = self.old.get("driver_pid")      # one driver per batch: its runs, val watcher and test eval are batch-wide
        if pid and pid != os.getpid() and _alive_driver(pid, self.old.get("driver_script")):
            raise RuntimeError(f"logs/{self.batch}: driver pid {pid} ({self.old.get('driver_script')}) still runs this "
                               f"batch; one driver per batch (run all scenarios in one driver, or wait for it)")
        script = str(Path(script).resolve().relative_to(ROOT))
        commit, _ = _commit(script)
        branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip()
        self.m = {**self.old, "schema": 3, "batch": self.batch, "purpose": purpose, "commit": commit,
                  "branch": None if branch in ("", "HEAD") else branch, "driver_pid": os.getpid(),
                  "driver_script": script, "created_at": self.old.get("created_at") or _now(),
                  "groups": self.old.get("groups", {}), "references": self.old.get("references", []),
                  "runs": self.old.get("runs", []), **fields}
        self._write()

    def put_run(self, run: dict, same=None, log: Path | None = None) -> dict:
        """Add `run`, replacing the runs for which same(r) is true (default: same exp_id); link its log into
        logs/<batch>/ as <name>_<exp_id>.log once the log exists (the panel finds a run's log by its exp_id)."""
        same = same or (lambda r: r.get("exp_id") == run["exp_id"])
        with self.lock:
            before = self.m["runs"]
            self.m["runs"] = [r for r in before if not same(r)] + [run]
            try:
                self._write()
            except ValueError:
                self.m["runs"] = before                # a rejected run is not kept in memory either
                raise
            self._link(run, log)
        return run

    def update_run(self, exp_id: str, status: str | None = None, log: Path | None = None, **params) -> dict:
        with self.lock:
            i = next(i for i, x in enumerate(self.m["runs"]) if x.get("exp_id") == exp_id)
            r = self.m["runs"][i]
            new = {**r, "status": status or r["status"], "params": {**(r.get("params") or {}), **params}}
            self.m["runs"][i] = new
            try:
                self._write()
            except ValueError:
                self.m["runs"][i] = r
                raise
            self._link(new, log)
        return new

    def _link(self, run: dict, log: Path | None) -> None:
        if log is None or not Path(log).exists() or run["exp_id"] in Path(log).name:
            return
        link = self.dir / f"{Path(log).stem}_{run['exp_id']}.log"
        if not link.is_symlink():
            link.symlink_to(Path(log).resolve())

    def _write(self) -> None:
        self.m["updated_at"] = _now()
        if "description" not in self.m and self.path.exists():   # written by hand / later (docs/data_spec.md §2): keep it
            try:
                d = json.loads(self.path.read_text(encoding="utf-8")).get("description")
            except (OSError, ValueError):
                d = None
            if d:
                self.m["description"] = d
        bad = validate(self.m)
        if bad:
            raise ValueError(f"logs/{self.batch}/manifest.json breaks docs/data_spec.md: " + "; ".join(bad))
        tmp = self.path.with_suffix(f".json.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.m, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)
