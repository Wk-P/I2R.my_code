"""
my-code experiment dashboard — read-only view over
results/<branch>/<scenario>/<algo>/<run>/ for the currently checked-out git
branch, plus best-effort process/log introspection for live training
progress.

This module never imports or executes anything under scenarios/ or src/shared/ —
it only reads files (results.json, PNGs, log files) and OS process state
(ps, /proc, git). It cannot affect running or future training runs.
One exception: src/shared/proc.py (psutil process / host helpers, so the panel
also runs on Windows); only its read-only functions are used here.

Serves:
  GET  /api/results                                  summary table (latest run per scenario/algo)
  GET  /api/results/{scenario}/{algo}/{run}/{file}    training_curve.png / comparison.png
  GET  /api/history/{scenario}/{algo}                 all historical runs for one algo
  GET  /api/progress                                  live training progress per scenario
  GET  /api/batches                                    auto-discovered ad-hoc batch names under logs/
  GET  /api/batch_progress/{batch_name}                per-run status/results for one ad-hoc batch
  GET  /api/branch                                    current git branch + whether it has BC support
  GET  /api/system                                    CPU/load info, grouped by pinned core range
  GET  /                                              single-page dashboard (vanilla JS, no build step)
"""

import itertools
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from shared import proc as sysproc     # read-only process / host helpers (Linux and Windows)

APP_DIR           = Path(__file__).parent
PROJECT_ROOT      = APP_DIR.parent.parent
RESULTS_ROOT_BASE = PROJECT_ROOT / "results"
SCENARIOS         = ["eq", "gt", "lt"]

app = FastAPI(title="my-code experiment dashboard")
# v6 (2026-10-13): the new panel (app/web -> static_v2, API in v2/) is served at /, the old one (app/frontend ->
# static, built with base /classic/) at /classic/. Both read the same files; the old API below stays as it is.
(APP_DIR / "static_v2" / "assets").mkdir(parents=True, exist_ok=True)
app.mount("/classic/assets", StaticFiles(directory=APP_DIR / "static" / "assets"), name="classic-assets")
app.mount("/assets", StaticFiles(directory=APP_DIR / "static_v2" / "assets"), name="assets")
from app.backend.optuna_proxy import router as optuna_router   # v6.1.0: optuna-dashboard at /optuna/
app.include_router(optuna_router)


# ── Git branch awareness ────────────────────────────────────────────────────
#
# results/<branch>/... mirrors src/shared/paths.py's own branch-scoped
# results_dir() — see that module's docstring. This backend is a long-lived
# server (unlike the one-shot training scripts), so the branch has to be
# re-resolved on every request rather than cached at import time: a `git
# checkout` in another terminal must show up here without restarting uvicorn.

def _git_current_branch() -> str | None:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=5,
        )
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _git_branch_list() -> list[str]:
    try:
        r = subprocess.run(
            ["git", "for-each-ref", "--format=%(refname:short)", "refs/heads/"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=5,
        )
        return [b for b in r.stdout.splitlines() if b] if r.returncode == 0 else []
    except (OSError, subprocess.SubprocessError):
        return []


def _active_space() -> str:
    """results/<space>/ that new training runs write to: $RESULTS_SPACE, else
    RESULTS_SPACE in src/shared/version_config.py (read as text -- this module
    never imports src/shared/), else the checked-out branch (pre-v4.3.1 layout)."""
    if os.environ.get("RESULTS_SPACE"):
        return os.environ["RESULTS_SPACE"]
    try:
        m = re.search(r'^RESULTS_SPACE\s*=\s*"([^"]+)"',
                      (PROJECT_ROOT / "src" / "shared" / "version_config.py").read_text(), re.M)
        if m:
            return m.group(1)
    except OSError:
        pass
    return _git_current_branch() or "unknown"


def _results_root(branch: str | None = None) -> Path:
    """results/<space>/ -- `branch` (the ?branch= query param, kept under
    that name for URL compatibility) may name any existing results/
    subdirectory, whether or not a git branch of that name still exists;
    anything else falls back to the active space."""
    if branch and "/" not in branch and ".." not in branch and (RESULTS_ROOT_BASE / branch).is_dir():
        return RESULTS_ROOT_BASE / branch
    return RESULTS_ROOT_BASE / _active_space()


@app.get("/api/branch")
def get_branch():
    return {
        # "current" = the results space new runs write to (see _active_space)
        "current":      _active_space(),
        "git_branch":   _git_current_branch(),
        "branches":     _git_branch_list(),
        "bc_supported": (PROJECT_ROOT / "src" / "shared" / "bc_pretrain.py").is_file(),
        # Branches that have a results/<branch>/ tree, with their run count
        # (results.json files), so the UI can offer only browsable branches.
        "result_branches": _result_branches(),
    }


def _test_space_meta(name: str, meta: dict) -> dict:
    """A results/ space not in result_spaces.json: smoke_* / check_* (smoke tests, speed checks) belong to the stage of
    the active space as kind "test"; anything else is unlabelled."""
    if re.match(r"(smoke|check_)", name):
        stage = (meta.get(_active_space()) or {}).get("stage")
        return {"label": f"测试 · {name}", "kind": "test", "order": 50, "stage": stage}
    return {}


def _result_branches() -> list[dict]:
    """Every results/<space>/ with runs, labelled from result_spaces.json
    (stage name, version range, branch vs. model collection) and the actual
    date range of its runs; newest stage first."""
    if not RESULTS_ROOT_BASE.is_dir():
        return []
    meta = _read_json(APP_DIR / "result_spaces.json") or {}
    out = []
    for b in RESULTS_ROOT_BASE.iterdir():
        if not b.is_dir():
            continue
        files = list(b.glob("*/*/*/results.json"))
        if not files:
            continue
        mtimes = [f.stat().st_mtime for f in files]
        m = meta.get(b.name) or _test_space_meta(b.name, meta)
        out.append({
            "name": b.name, "runs": len(files),
            "label": m.get("label", b.name), "versions": m.get("versions"),
            "kind": m.get("kind", "branch"), "order": m.get("order", 99), "stage": m.get("stage"),
            "first": min(mtimes), "last": max(mtimes),
        })
    out.sort(key=lambda x: (x["order"], -x["last"]))
    return out


def _algo_key(data: dict) -> str | None:
    # Any results.json top-level key that isn't the algo's own result block
    # must be listed here, or _algo_key() mistakes it for one and every
    # .get("ar_mean")-style read below blows up on a str/int instead of the
    # algo eval dict. "bc" and "exp_id" are both metadata added by
    # run_all_bc.py — see src/shared/bc_pretrain.py.
    reserved = ("scenario", "prototype_scenario", "scenario_count",
                "train_count", "test_count", "N", "M", "ilp", "training",
                "feasibility", "created_at", "bc", "exp_id",
                # paper_rl (v4.3.1.3+) metadata
                "version", "commit", "algo", "mechanism", "learner", "reward_mode",
                "reward_norm", "obs", "gamma", "full_episode", "exit_action", "action_mode", "seed", "data",
                # v4.4.3: policy network / torch device
                "net", "device",
                # v4.4.16: resume metadata (a dict -- it was taken for the result block before)
                "resumed")
    # paper_rl writes the algo name itself: its block is data[data["algo"]] (v4.4.16 -- no more guessing)
    if isinstance(data.get("algo"), str) and isinstance(data.get(data["algo"]), dict):
        return data["algo"]
    # The algo block is always a dict; skipping scalars keeps a newly added
    # metadata field from taking down /api/experiments again.
    return next((k for k, v in data.items() if k not in reserved and isinstance(v, dict)), None)


def _nan_to_none(v):
    """A crashed/degenerate training run can leave NaN in results.json
    (e.g. ar_mean over zero successful episodes). Python's json module
    round-trips NaN fine, but Starlette's JSONResponse.render() calls
    json.dumps(..., allow_nan=False) and raises ValueError on it, which
    previously took down /api/experiments (and everything downstream of it,
    including the whole batch/results dashboard) for ALL runs the instant
    a single bad run's NaN was in the list."""
    return None if isinstance(v, float) and math.isnan(v) else v


def _row_from_run(scenario: str, algo: str, run_dir: Path) -> dict | None:
    try:
        data = json.loads((run_dir / "results.json").read_text())
    except (json.JSONDecodeError, OSError):
        return None
    algo_key  = _algo_key(data)
    algo_eval = data.get(algo_key, {}) if algo_key else {}
    training  = data.get("training", {})
    ilp       = data.get("ilp", {})
    # run_all_bc.py (ILP behavior-cloning pretrain) writes its result key as
    # "<algo>_bc" (e.g. "maskable_ppo_bc") — see src/shared/bc_pretrain.py and
    # each scenarios/<scenario>/<algo>/run_all_bc.py. That's the single
    # source of truth for "is this a BC run", since it comes straight from
    # the training script itself rather than a directory-naming convention.
    is_bc = bool(algo_key) and algo_key.endswith("_bc")
    # "run" (run_dir.name) and "exp_id" (the whole eq+gt+lt batch id, see
    # src/shared/paths.new_exp_id) are different things that happened to always
    # be equal — until run_all_bc.py started suffixing the run dir with
    # "_bc" to keep it separate from the baseline run in the same algo
    # folder. run_all_bc.py now writes "exp_id" into results.json explicitly
    # so batch grouping (ExperimentTree) can use the real id instead of the
    # directory name. Older baseline runs never had a reason to diverge, so
    # falling back to run_dir.name for them is exact, not approximate.
    exp_id = data.get("exp_id") or run_dir.name
    return {
        "scenario":      scenario,
        "algo":          algo,
        "display_algo":  f"{algo}+bc" if is_bc else algo,
        "is_bc":         is_bc,
        "run":           run_dir.name,
        "exp_id":        exp_id,
        "created_at":    data.get("created_at"),
        "N":             data.get("N"),
        "M":             data.get("M"),
        "train_count":   data.get("train_count"),
        "test_count":    data.get("test_count"),
        "ilp_ar":        _nan_to_none(ilp.get("ar")),
        "test_ar_mean":  _nan_to_none(algo_eval.get("ar_mean")),
        "test_ar_std":   _nan_to_none(algo_eval.get("ar_std")),
        "test_success_rate":        _nan_to_none(algo_eval.get("success_rate")),
        "test_cap_viol_rate":       _nan_to_none(algo_eval.get("cap_viol_rate")),
        "test_conflict_viol_rate":  _nan_to_none(algo_eval.get("conflict_viol_rate")),
        "test_cap_viol_total":      algo_eval.get("cap_viol_total"),
        "test_conflict_viol_total": algo_eval.get("conflict_viol_total"),
        "test_exit_rate":  _nan_to_none(algo_eval.get("exit_rate")),
        "net":             data.get("net") or "mlp",
        "full_episode":    bool(data.get("full_episode")),   # v4.3.7+: Repair can violate at a dead end
        "final_lambda":    training.get("final_lambda"),      # Lagrangian: lambda at the end of training (dual ascent)
        "device":          data.get("device") or "cpu",
        "obs":             data.get("obs"),
        "train_seconds":   training.get("train_seconds"),
        "train_ar_last50": _nan_to_none(training.get("ar_last50")),
        "train_steps":     training.get("total_steps"),
        "train_episodes":  training.get("n_episodes"),
    }


_TS_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})$")


def _sort_key(run_dir: Path) -> str:
    """Run dirs used to be named as timestamps (lexicographic == chronological);
    now they're random exp_id hashes, so chronology has to come from
    results.json's created_at field, with a fallback that normalizes old
    timestamp dir names into the same sortable ISO-ish shape."""
    try:
        data = json.loads((run_dir / "results.json").read_text())
    except (json.JSONDecodeError, OSError):
        data = {}
    if data.get("created_at"):
        return data["created_at"]
    m = _TS_RE.match(run_dir.name)
    if m:
        y, mo, d, h, mi, s = m.groups()
        return f"{y}-{mo}-{d}T{h}:{mi}:{s}"
    return run_dir.name


def _run_dirs(algo_dir: Path) -> list[Path]:
    runs = [d for d in algo_dir.iterdir() if d.is_dir() and (d / "results.json").exists()]
    return sorted(runs, key=_sort_key)


def _collect_results(branch: str | None = None) -> list[dict]:
    rows = []
    results_root = _results_root(branch)
    for scenario in SCENARIOS:
        scenario_dir = results_root / scenario
        if not scenario_dir.is_dir():
            continue
        for algo_dir in sorted(scenario_dir.iterdir()):
            if not algo_dir.is_dir() or algo_dir.name == "ilp":
                continue
            runs = _run_dirs(algo_dir)
            if not runs:
                continue
            row = _row_from_run(scenario, algo_dir.name, runs[-1])
            if row:
                rows.append(row)
    return rows


def _collect_all_experiments(branch: str | None = None) -> list[dict]:
    """Every historical run across every scenario/algo, not just the latest
    one per algo — powers the EXP_ID -> scenario -> algo tree, which needs
    the full history to group by batch (exp_id)."""
    rows = []
    results_root = _results_root(branch)
    for scenario in SCENARIOS:
        scenario_dir = results_root / scenario
        if not scenario_dir.is_dir():
            continue
        for algo_dir in sorted(scenario_dir.iterdir()):
            if not algo_dir.is_dir() or algo_dir.name == "ilp":
                continue
            for run_dir in _run_dirs(algo_dir):
                row = _row_from_run(scenario, algo_dir.name, run_dir)
                if row:
                    rows.append(row)
    return rows


@app.get("/api/results")
def get_results(branch: str | None = None):
    return _collect_results(branch)


def _exp_batch_index() -> dict[str, dict]:
    """exp_id -> {batch, variant, seed} over every batch under logs/."""
    index = {}
    if not LOGS_ROOT.is_dir():
        return index
    for d in LOGS_ROOT.iterdir():
        if d.is_dir():
            runs, manifest = _batch_runs(d)
            for r in runs:
                if r["exp_id"] is None:
                    continue
                index[r["exp_id"]] = {"batch": d.name, "variant": r["variant"], "seed": r["seed"],
                                      "version": manifest.get("version")}
    return index


@app.get("/api/experiments")
def get_experiments(branch: str | None = None):
    rows = _collect_all_experiments(branch)
    index = _exp_batch_index()
    for r in rows:
        info = index.get(r["exp_id"], {})
        r["batch"] = info.get("batch")
        r["variant"] = info.get("variant") or ""
        r["seed"] = info.get("seed")
        r["version"] = info.get("version")
    return rows


def _git_tag_dates() -> dict[str, str]:
    try:
        r = subprocess.run(
            ["git", "for-each-ref", "--sort=-creatordate",
             "--format=%(refname:short)|%(creatordate:short)", "refs/tags"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=5,
        )
        out = {}
        if r.returncode == 0:
            for line in r.stdout.splitlines():
                if "|" in line:
                    tag, date = line.split("|", 1)
                    out[tag] = date
        return out
    except (OSError, subprocess.SubprocessError):
        return {}


# VERSION.md table rows look like: "| v1.2.3 | 2026-07-16 | 摘要文字 | [doc.md](doc.md) |"
_VERSION_TABLE_ROW = re.compile(
    r"^\|\s*(v[\d.]+)\s*\|\s*([\d-]+)\s*\|\s*(.+?)\s*\|\s*(.+?)\s*\|\s*$"
)


def _parse_version_md() -> dict[str, dict]:
    """Reads version/VERSION.md's index table for a one-line summary (and,
    if present, a linked vX.Y.Z.md doc) per tag — this is the single source
    both this endpoint and humans editing the changelog read from, so the
    dashboard never drifts out of sync with what's written there."""
    path = PROJECT_ROOT / "version" / "VERSION.md"
    out: dict[str, dict] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        m = _VERSION_TABLE_ROW.match(line)
        if not m:
            continue
        tag, date, summary, doc_cell = m.groups()
        if tag == "版本":  # header row
            continue
        doc_m = re.search(r"\(([^)]+\.md)\)", doc_cell)
        out[tag] = {
            "date": date,
            "summary": summary,
            "doc_file": doc_m.group(1) if doc_m else None,
        }
    return out


def _tag_sort_key(tag: str):
    """Newest first for any tag shape: v4.1.0, v4.1.0.2, v4.0.0_final_1,
    lt-1M-bestof32-partial-14of30. Version tags sort by their numeric parts
    (suffix after the numbers ranks after the bare version); other tags go
    last, by name."""
    import re as _re
    m = _re.match(r"^v(\d+(?:\.\d+)*)(.*)$", tag)
    if not m:
        return (0, [], tag)
    return (1, [int(x) for x in m.group(1).split(".")], m.group(2))


def _tag_doc_path(tag: str) -> Path | None:
    """version/<doc>.md (from VERSION.md or <tag>.md), else the paper
    package's README (paper_contents/<tag>/ or paper_contents/[<tag>]/)."""
    info = _parse_version_md().get(tag) or {}
    doc_file = info.get("doc_file") or f"{tag}.md"
    if ".." not in Path(doc_file).parts and (PROJECT_ROOT / "version" / doc_file).is_file():
        return PROJECT_ROOT / "version" / doc_file
    if "/" in tag or ".." in tag:
        return None
    for d in (tag, tag.removeprefix("v"), f"[{tag}]"):
        readme = PROJECT_ROOT / "paper_contents" / d / "README.md"
        if readme.is_file():
            return readme
    return None


@app.get("/api/tags")
def get_tags():
    """All git tags with a description for the frontend: VERSION.md's summary
    line, plus whether a standalone version/vX.Y.Z.md doc exists (fetch its
    body via /api/tags/{tag}/doc). Doesn't require a `git checkout` — reads
    tag metadata and the changelog file as committed on the current branch."""
    dates = _git_tag_dates()
    parsed = _parse_version_md()
    docs_dir = PROJECT_ROOT / "version"
    tags = []
    for tag in sorted(dates, key=_tag_sort_key, reverse=True):
        info = parsed.get(tag, {})
        doc_file = info.get("doc_file") or f"{tag}.md"
        has_doc = _tag_doc_path(tag) is not None
        tags.append({
            "tag":       tag,
            "date":      info.get("date") or dates.get(tag),
            "summary":   info.get("summary") or "",
            "has_doc":   has_doc,
            "doc_file":  doc_file if has_doc else None,
        })
    return tags


# ── experiment versions: reports under paper_contents/v*/ (v4.4.14 panel redesign) ──
PAPER_DIR = PROJECT_ROOT / "paper_contents"
REPORT_NAMES = ("report", "seeds_report", "pilot_report")          # primary report preference
_GAP_HEAD = ("测试集相对 gap", "相对 gap", "Test relative gap", "Relative gap")
_SCENS = ("LT", "EQ", "GT")


def _vkey(v: str):
    return tuple(int(x) for x in re.findall(r"\d+", v))


def _pct(cell: str):
    m = re.match(r"\s*(-?[\d.]+)%", cell)
    return float(m.group(1)) if m else None


def _parse_report(text: str) -> dict:
    """Title, the "single change" sentence, and the relative test gap per (scenario, model) from the
    first table that has one (summary table, or one table per "## LT/EQ/GT" section); per-seed tables skipped."""
    lines = text.splitlines()
    title = next((l[2:].strip() for l in lines if l.startswith("# ")), "")
    change = ""
    for l in lines:
        m_ = re.match(r"^- (唯一改动[^：:]*|两个单变量实验[^：:]*|Single change[^:]*)[：:]\s*(.*)", l)
        if m_:
            change = re.split(r"(?<=[。.])\s", m_.group(2), 1)[0]
            break
    gaps, models, section, m = {}, [], None, 0
    while m < len(lines):
        l = lines[m]
        m_ = re.match(r"^##\s+(LT|EQ|GT)\b", l)
        if m_:
            section = m_.group(1)
        if l.startswith("|") and m + 1 < len(lines) and re.match(r"^\|[-| :]+\|?$", lines[m + 1].strip()):
            head = [c.strip() for c in l.strip().strip("|").split("|")]
            rows = []
            n = m + 2
            while n < len(lines) and lines[n].startswith("|"):
                rows.append([c.strip() for c in lines[n].strip().strip("|").split("|")])
                n += 1
            gcol = next((head.index(h) for h in _GAP_HEAD if h in head), None)
            mcol = next((head.index(h) for h in ("模型", "Model") if h in head), None)
            scol = next((head.index(h) for h in ("场景", "Scenario") if h in head), None)
            skip = any(h in head for h in ("种子", "Seed"))
            if gcol is not None and mcol is not None and not skip:
                for r in rows:
                    if len(r) <= max(gcol, mcol):
                        continue
                    sc = r[scol] if scol is not None else section
                    v = _pct(r[gcol])
                    if sc in _SCENS and v is not None and (sc, r[mcol]) not in gaps:
                        gaps[(sc, r[mcol])] = v
                        if r[mcol] not in models:
                            models.append(r[mcol])
            m = n
            continue
        m += 1
    out = {"title": title, "change": change, "models": models,
           "gaps": {mdl: {sc: gaps.get((sc, mdl)) for sc in _SCENS} for mdl in models}}
    refs = [m_ for m_ in models if re.search(r"参照|reference", m_, re.I)]
    variants = [m_ for m_ in models[1:] if m_ not in refs]
    out["refs"], out["variants"] = refs, variants
    if models:
        new, base = (variants[-1] if variants else models[-1]), models[0]
        g = out["gaps"][new]
        out["new_model"], out["base_model"] = new, base
        if all(g[s] is not None for s in _SCENS):
            out["new_avg"] = round(sum(g.values()) / 3, 2)
        b = out["gaps"][base]
        if base != new and all(b[s] is not None for s in _SCENS):
            out["base_avg"] = round(sum(b.values()) / 3, 2)
    return out


def _version_reports(vdir: Path) -> list[Path]:
    files = [vdir / f"{n}.md" for n in REPORT_NAMES if (vdir / f"{n}.md").is_file()]
    return files


@app.get("/api/reports")
def list_reports():
    """One entry per paper_contents/v*/ directory that has a report: version, title, change, test gaps
    of the new variant (last model in the summary) and of the baseline (first model), report files."""
    out = []
    for d in PAPER_DIR.glob("v*"):
        if not d.is_dir() or not re.fullmatch(r"v[\d.]+", d.name):
            continue
        files = _version_reports(d)
        if not files:
            continue
        primary = files[0]
        info = _parse_report(primary.read_text(encoding="utf-8"))
        en = primary.with_name(primary.stem + ".en.md")
        info_en = _parse_report(en.read_text(encoding="utf-8")) if en.is_file() else None
        out.append({"version": d.name, "report": primary.name, "has_en": en.is_file(),
                    "reports": [f.name for f in files], "updated": primary.stat().st_mtime, **info,
                    "en": {k: info_en.get(k) for k in ("title", "change", "new_model", "base_model", "variants", "refs", "models")} if info_en else None})
    out.sort(key=lambda r: _vkey(r["version"]), reverse=True)
    return {"reports": out}


_STEP_RE = re.compile(r"^([\d.]+)M$")
_VAL_RE = re.compile(r"^(-?[\d.]+)%(?:\s*±\s*([\d.]+)%)?$")


def _md_tables(lines):
    """Markdown pipe tables of a block of lines: [(header cells, [row cells])]."""
    out, cur = [], None
    for ln in lines:
        if ln.startswith("|"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if cur is None:
                cur = (cells, [])
            elif not all(set(c) <= set("-: ") for c in cells):
                cur[1].append(cells)
        elif cur is not None:
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    return out


def _val(cell):
    m = _VAL_RE.match(cell.strip())
    return (float(m[1]), float(m[2]) if m[2] else None) if m else (None, None)


def _parse_curves(text: str, default_label: str) -> dict:
    """Learning curves of a report: {metric: [{label, scen, points: [[step_M, mean, std], ...]}]}, metric in
    gap (test relative gap) / train_gap / fail (test failure or EXIT rate). Two layouts: v4.5.x / v5 ("## 学习曲线：
    测试集相对 gap" + "### LT" per scenario, one column per model) and v4.4.15-17 (one table: 场景 | 步数 | 测试集相对 gap |
    训练集相对 gap | 测试 EXIT 率 ...; the version's own model)."""
    lines = text.splitlines()
    out: dict = {}
    sec = [m for m, ln in enumerate(lines) if ln.startswith("## ")] + [len(lines)]
    for a, b in zip(sec, sec[1:]):
        head = lines[a]
        if not (head.startswith("## 学习曲线") or head.startswith("## Learning curve")):
            continue
        metric = ("fail" if ("未通过率" in head or "failure rate" in head) else
                  "avg" if ("三场景平均" in head or "mean over the three" in head) else "gap")
        block = lines[a + 1:b]
        if metric == "avg":
            for hdr, rows in _md_tables(block):
                for n, lab in enumerate(hdr[1:], 1):
                    pts = [[float(_STEP_RE.match(r[0])[1]), *_val(r[n])] for r in rows if _STEP_RE.match(r[0]) and _val(r[n])[0] is not None]
                    if pts:
                        out.setdefault("gap", []).append({"label": lab, "scen": "AVG", "points": pts})
            continue
        subs = [m for m, ln in enumerate(block) if ln.startswith("### ")] + [len(block)]
        if len(subs) > 1:                                # per-scenario layout
            for c, d in zip(subs, subs[1:]):
                scen = block[c][4:].strip().upper()
                for hdr, rows in _md_tables(block[c + 1:d]):
                    for n, lab in enumerate(hdr[1:], 1):
                        pts = [[float(_STEP_RE.match(r[0])[1]), *_val(r[n])] for r in rows
                               if n < len(r) and _STEP_RE.match(r[0]) and _val(r[n])[0] is not None]
                        if pts:
                            out.setdefault(metric, []).append({"label": lab, "scen": scen, "points": pts})
            continue
        for hdr, rows in _md_tables(block):              # one-table layout (v4.4.15-17)
            cols = {"gap": next((k for k, h in enumerate(hdr) if h in ("测试集相对 gap", "Test relative gap")), None),
                    "train_gap": next((k for k, h in enumerate(hdr) if h in ("训练集相对 gap", "Training-set relative gap", "Train relative gap")), None),
                    "fail": next((k for k, h in enumerate(hdr) if "EXIT" in h and "逐" not in h and "per seed" not in h.lower()), None)}
            if len(hdr) < 3 or cols["gap"] is None:
                continue
            for m_, k in cols.items():
                if k is None:
                    continue
                for scen in ("LT", "EQ", "GT"):
                    pts = [[float(_STEP_RE.match(r[1])[1]), *_val(r[k])] for r in rows
                           if r[0].upper() == scen and _STEP_RE.match(r[1]) and _val(r[k])[0] is not None]
                    if pts:
                        out.setdefault(m_, []).append({"label": default_label, "scen": scen, "points": pts})
    return out


@app.get("/api/curves")
def list_curves(lang: str = "zh"):
    """v5.0.0 panel charts: the learning curves parsed from every version's report (lang=en: the .en.md report)."""
    res = []
    for d in PAPER_DIR.glob("v*"):
        if not d.is_dir() or not re.fullmatch(r"v[\d.]+", d.name):
            continue
        files = _version_reports(d)
        if not files:
            continue
        p = files[0]
        if lang == "en" and p.with_name(p.stem + ".en.md").is_file():
            p = p.with_name(p.stem + ".en.md")
        text = p.read_text(encoding="utf-8")
        info = _parse_report(text)
        curves = _parse_curves(text, info.get("new_model") or d.name)
        if curves:
            res.append({"version": d.name, "title": info.get("title"), "interim": "中间报告" in text or "Interim report" in text,
                        "curves": curves})
    res.sort(key=lambda r: _vkey(r["version"]), reverse=True)
    return {"versions": res}


@app.get("/api/reports/{version}")
def get_report(version: str, file: str | None = None, lang: str = "zh"):
    """Markdown of one report of a version (default: the primary one); lang=en serves <name>.en.md when present.
    Also lists every other markdown file of the version (diagnostics) for the detail page."""
    d = PAPER_DIR / version
    if not re.fullmatch(r"v[\d.]+", version) or not d.is_dir():
        raise HTTPException(404)
    files = _version_reports(d)
    if file:
        if "/" in file or not (d / file).is_file():
            raise HTTPException(404)
        path = d / file
    elif files:
        path = files[0]
    else:
        raise HTTPException(404)
    shown = path
    if lang == "en" and not path.stem.endswith(".en"):
        en = path.with_name(path.stem + ".en.md")
        if en.is_file():
            shown = en
    others = sorted(f.name for f in d.glob("*.md") if not f.name.endswith(".en.md"))
    return {"version": version, "file": path.name, "shown": shown.name, "lang_fallback": lang == "en" and shown == path,
            "content": shown.read_text(encoding="utf-8"), "files": others, "parsed": _parse_report(shown.read_text(encoding="utf-8"))}


@app.get("/api/tags/{tag}/doc")
def get_tag_doc(tag: str, lang: str = "zh"):
    path = _tag_doc_path(tag)
    if path is None:
        raise HTTPException(404)
    if lang == "en":                                   # English copy next to the doc: <name>.en.md
        en = path.with_name(path.stem + ".en.md")
        if en.is_file():
            path = en
    return {"tag": tag, "doc_file": str(path.relative_to(PROJECT_ROOT)), "content": path.read_text(encoding="utf-8")}


@app.get("/api/history/{scenario}/{algo}")
def get_history(scenario: str, algo: str, branch: str | None = None):
    algo_dir = _results_root(branch) / scenario / algo
    if not algo_dir.is_dir():
        raise HTTPException(404)
    rows = [_row_from_run(scenario, algo, d) for d in _run_dirs(algo_dir)]
    return [r for r in rows if r]


@app.get("/api/results/{scenario}/{algo}/{run}/{filename}")
def get_result_file(scenario: str, algo: str, run: str, filename: str, branch: str | None = None):
    if filename not in ("training_curve.png", "comparison.png"):
        raise HTTPException(404)
    path = _results_root(branch) / scenario / algo / run / filename
    if not path.is_file():
        raise HTTPException(404)
    # plots can be regenerated in place (v4.4.16: continued runs redrawn with their history) --
    # make the browser revalidate (ETag) instead of showing a heuristically cached old image
    return FileResponse(path, headers={"Cache-Control": "no-cache"})


MONITOR_STATE_PATH = APP_DIR / "monitor_state.json"


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def _read_monitor_state() -> dict:
    """Written by app/backend/monitor.py (a separate long-running watchdog
    process, typically under systemd — see my-code-monitor.service) every
    ~30s. Missing file just means the watchdog isn't running yet; callers
    treat that the same as "no stuck/idle info available" rather than
    erroring, so /api/progress keeps working even before the watchdog is
    installed."""
    try:
        return json.loads(MONITOR_STATE_PATH.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


LOG_SOURCES_PATH = APP_DIR / "log_sources.json"
PHASE_RE = re.compile(r"===\s+\[(\w+)\]\s+(starting|finished)\s+(\w+)\s+at\s+(.+?)\s+===")


def _read_live_progress(scenario: str, algo: str) -> dict | None:
    """Read results/<branch>/<scenario>/<algo>/.progress.json, written
    directly by the training callback (shared.paths.write_progress) on every
    progress tick. Not scraped from stdout: stdout is block-buffered whenever
    it's piped to a file instead of a TTY, so log-tailing for live progress
    lagged for minutes at a time — this file is overwritten fresh on every
    tick instead.

    KNOWN LIMITATION: run_all.py and run_all_bc.py share the same C.OUTDIR
    (and thus the same .progress.json path) for a given branch/scenario/algo,
    since the BC variant only diverges at the run-directory level (exp_id +
    "_bc"), not the algo dir. If baseline and BC training run concurrently
    for the same algo on the same branch checkout, whichever writes last
    "wins" the progress file — this display can transiently show the wrong
    run's step count. Final results.json are unaffected (each run gets its
    own directory). Running them on different branches no longer collides,
    since results/<branch>/... physically separates them."""
    algo = algo.removesuffix("+bc")
    path = _results_root() / scenario / algo / ".progress.json"
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None

# Order the sequential shell loop launches algorithms in, per scenario — used to
# turn "which algo is currently running" into "N/6 models done" overall progress.
ALGO_ORDER = ["ppo", "ppo_mask", "ppo_lagrangian", "ppo_opt", "dqn", "ddqn"]


def _load_log_sources() -> dict:
    """scenario -> log file path. Best-effort: this file just points at wherever
    each scenario's sequential-run stdout is being captured; update it any time
    the launch method changes. Missing/stale entries just mean no live progress."""
    try:
        return json.loads(LOG_SOURCES_PATH.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def _proc_stdout_log_path(pid: int) -> str | None:
    """Resolve the regular file a running process's stdout (fd 1) is
    redirected to, straight from /proc — independent of log_sources.json.
    Returns None if fd 1 isn't a regular file (TTY, pipe, closed, or the
    process/permission lookup fails), so callers can fall back to the
    static log_sources.json pointer for historical/no-longer-running runs."""
    return sysproc.stdout_log(pid, PROJECT_ROOT / "logs")


def _tail_log_progress(path_str: str) -> dict:
    path = Path(path_str)
    if not path.is_file():
        return {}
    try:
        lines = path.read_text(errors="ignore").splitlines()
    except OSError:
        return {}

    completed_algos = []
    for line in lines:
        m = PHASE_RE.search(line)
        if not m:
            continue
        _, event, algo, _ = m.groups()
        if event == "finished" and algo not in completed_algos:
            completed_algos.append(algo)

    return {
        "completed_algos":   completed_algos,
        "log_tail":          lines[-12:],
    }


def _ps_all() -> list[dict]:
    """Read-only process table lookup — never touches the processes themselves.
    Unfiltered; callers narrow down for their own purpose."""
    if sysproc.IS_WIN:                          # no ps: psutil (core is not reported on Windows)
        return [{"pid": r["pid"], "psr": r["core"], "etimes": r["elapsed"], "pcpu": r["pcpu"], "cmd": r["cmd"]}
                for r in sysproc.list_procs()]
    out = subprocess.run(
        ["ps", "-eo", "pid,psr,etimes,pcpu,cmd", "--no-headers"],
        capture_output=True, text=True, timeout=5,
    ).stdout
    procs = []
    for line in out.splitlines():
        parts = line.strip().split(None, 4)
        if len(parts) < 5:
            continue
        pid, psr, etimes, pcpu, cmd = parts
        procs.append({"pid": int(pid), "psr": int(psr), "etimes": int(etimes),
                       "pcpu": float(pcpu), "cmd": cmd})
    return procs


def _ps_snapshot() -> list[dict]:
    """Narrow the full process table down to the canonical training-pipeline
    shape (scenarios/<scenario>/<algo>/run_all.py or its self-imitation
    sibling) that /api/progress's one-process-per-scenario model expects."""
    return [
        p for p in _ps_all()
        if re.search(r"(?:^|[\s/])\w+/run_all(_bc)?\.py", p["cmd"]) or "self_imitation_finetune_v2.py" in p["cmd"]
        or "paper_rl.train" in p["cmd"]
    ]


PROJECT_VENV_PYTHON_MARKER = (str(PROJECT_ROOT.resolve() / ".venv" / "Scripts").replace("\\", "/") if sysproc.IS_WIN
                              else str(PROJECT_ROOT / ".venv" / "bin"))


def _proc_cwd(pid: int) -> str | None:
    return sysproc.cwd(pid)


def _under_project(path: str | None) -> bool:
    return bool(path) and os.path.normcase(path).startswith(os.path.normcase(str(PROJECT_ROOT.resolve())))


# Human-readable English titles for the project's own long-lived infra
# scripts/modules, keyed by the "-m <module>" or "<script>.py" name
# _project_related_procs() extracts. Anything not listed here (any ad-hoc
# exploratory script) falls back to a title-cased version of its filename —
# see _friendly_label() — so this dict only needs entries worth a nicer
# name than that fallback would produce on its own.
KNOWN_SCRIPT_LABELS = {
    "app.backend.monitor": "Backend Monitor",
    "uvicorn": "Dashboard Server",
    "run_full_5M_campaign.py": "Full 5M-Step Campaign",
}


def _friendly_label(scenario: str | None, algo: str | None, script_name: str | None, script_args: list[str]) -> str:
    """One human-readable English label per process, for the frontend's
    "Running now" list — never the raw cmd line, which is unreadable at a
    glance (venv path, flags, etc.) and was the complaint that prompted
    this. Priority: recognized training pipeline > a name from
    KNOWN_SCRIPT_LABELS > a title-cased guess from the script's own
    filename, with its leading args appended for context (e.g. which algo
    a generic sweep script was launched with)."""
    if scenario and algo:
        return f"Training: {scenario}/{algo}"
    if not script_name:
        return "Unrecognized process"
    if script_name in KNOWN_SCRIPT_LABELS:
        return KNOWN_SCRIPT_LABELS[script_name]  # args are internal (e.g. uvicorn's own flags), not worth surfacing
    stem = re.sub(r"\.py$", "", script_name)
    base = stem.replace("_", " ").replace("-", " ").title()
    if script_args:
        return f"{base} ({' '.join(script_args)})"
    return base


def _project_related_procs() -> list[dict]:
    """Broader than _ps_snapshot(): every live process tied to this project,
    not just the canonical run_all.py training pipeline. Two independent
    signals, either one qualifies:
      - the process was launched with THIS project's venv interpreter
        (.venv/bin/python...) — catches ad-hoc/one-off scripts too, even
        ones living outside the repo (e.g. a scratch script under /tmp that
        imports scenarios/shared via sys.path), since what matters is which
        Python env it's running under, not where the .py file sits;
      - its cwd resolves under PROJECT_ROOT — catches a system-python
        invocation run from within the repo.
    Best-effort process/log introspection only; this never touches the
    processes it finds (see module docstring)."""
    out = []
    for p in _ps_all():
        if p["cmd"].startswith("ps ") or " ps -eo" in p["cmd"]:
            continue  # don't report this endpoint's own `ps` subprocess
        if not re.search(r"(?:^|/)python[\d.]*(?:\.exe)?(?:\s|$)", p["cmd"], re.I):
            continue  # cwd can match for a plain shell/editor helper too; require an actual python invocation
        if "multiprocessing" in p["cmd"] or "resource_tracker" in p["cmd"]:
            continue  # uvicorn --reload's own internal worker/tracker helpers, not a project script
        cwd = None
        related = PROJECT_VENV_PYTHON_MARKER in p["cmd"]
        if not related:
            cwd = _proc_cwd(p["pid"])
            related = _under_project(cwd)
        if not related:
            continue
        scenario, algo = _match_scenario_algo(p["cmd"], p["pid"])
        # cmd's last token(s) after the interpreter path make a readable
        # label for ad-hoc scripts that don't match the run_all.py shape
        # (_match_scenario_algo returns (None, None) for those) — covers
        # both `python foo.py args...` and `python -m pkg.module args...`.
        tokens = p["cmd"].split()
        script_name, script_args = None, []
        for m, tok in enumerate(tokens):
            if tok.endswith(".py"):
                script_name, script_args = Path(tok).name, tokens[m + 1:m + 3]
                break
            if tok == "-m" and m + 1 < len(tokens):
                script_name, script_args = tokens[m + 1], tokens[m + 2:m + 4]
                break
        script_label = " ".join([script_name] + script_args) if script_name else None
        out.append({
            "pid": p["pid"], "core": p["psr"], "elapsed_seconds": p["etimes"], "cpu_percent": p["pcpu"],
            "cmd": p["cmd"], "cwd": cwd if cwd is not None else _proc_cwd(p["pid"]),
            "scenario": scenario, "algo": algo, "script": script_label,
            "label": _friendly_label(scenario, algo, script_name, script_args),
            "frozen": _proc_state(p["pid"]) == "T",
        })
    out.sort(key=lambda r: -r["elapsed_seconds"])
    return out


def _proc_state(pid: int) -> str | None:
    """State letter like ps (R, S, D, T = stopped by SIGSTOP / suspended, ...)."""
    return sysproc.state(pid)


def _match_scenario_algo(cmd: str, pid: int | None = None):
    """Returns (scenario, algo) where algo gets a "+bc" suffix when the
    process is running run_all_bc.py (ILP behavior-cloning pretrain variant),
    so it doesn't get conflated with the plain run_all.py baseline in the
    live-progress display.

    Two invocation shapes are supported:
      - the standard src/scripts/start_experiment.sh launcher, which always uses
        the absolute .../scenarios/<scenario>/<algo>/run_all.py form;
      - an ad-hoc `cd scenarios/<scenario> && python3 <algo>/run_all[_bc].py`
        invocation (e.g. a manually backgrounded comparison run), whose cmd
        only contains "<algo>/run_all.py" — the scenario is recovered from
        /proc/<pid>/cwd instead.
    """
    # unified trainer (v4.3.1.3+): python -m paper_rl.train --scen <s> --algo <a>
    if "paper_rl.train" in cmd:
        ms, ma = re.search(r"--scen\s+(\w+)", cmd), re.search(r"--algo\s+(\w+)", cmd)
        return (ms.group(1) if ms else None, ma.group(1) if ma else None)

    m = re.search(r"scenarios/(\w+)/(\w+)/run_all(_bc)?\.py", cmd)
    if m:
        scenario, algo, is_bc = m.group(1), m.group(2), m.group(3)
        return (scenario, f"{algo}+bc" if is_bc else algo)

    # src/scripts/self_imitation_finetune_v2.py (see version/v2.1.0.md) is a
    # lt/ppo_mask-only side experiment, not part of the standard run_all(_bc)
    # pipeline — hardcoded scenario/algo since the script itself is
    # hardcoded to lt/ppo_mask (imports scenarios/lt/ppo_mask/config.py).
    # Writes its own results/<branch>/lt/ppo_mask_selfimit/.progress.json,
    # distinct from lt/ppo_mask's, so it can't collide with the real
    # training run's progress display.
    if re.search(r"self_imitation_finetune_v2\.py", cmd):
        return ("lt", "ppo_mask_selfimit")

    m = re.search(r"(?:^|[\s/])(\w+)/run_all(_bc)?\.py", cmd)
    if not m or pid is None:
        return (None, None)
    algo, is_bc = m.group(1), m.group(2)
    cwd = sysproc.cwd(pid)
    if not cwd:
        return (None, None)
    scenario = Path(cwd).name
    if scenario not in SCENARIOS:
        return (None, None)
    return (scenario, f"{algo}+bc" if is_bc else algo)


@app.get("/api/progress")
def get_progress():
    procs = _ps_snapshot()
    log_sources = _load_log_sources()
    monitor_state = _read_monitor_state()
    result = {}
    for scenario in SCENARIOS:
        proc = next((p for p in procs if _match_scenario_algo(p["cmd"], p["pid"])[0] == scenario), None)
        entry = {"scenario": scenario, "running": proc is not None}

        # Prefer the actually-running process's own stdout target (works no
        # matter how it was launched) over the log_sources.json pointer,
        # which only gets updated by resume_scenario.sh/start_experiment.sh
        # and otherwise goes stale — showing a previous run's log forever.
        live_log_path = _proc_stdout_log_path(proc["pid"]) if proc else None
        log_info = _tail_log_progress(live_log_path or log_sources.get(scenario, ""))
        completed_algos = log_info.pop("completed_algos", [])
        entry["completed_algos"] = completed_algos
        entry["log_tail"] = log_info.get("log_tail", [])

        current_algo = None
        latest_progress = None
        if proc:
            _, current_algo = _match_scenario_algo(proc["cmd"], proc["pid"])
            entry.update({
                "current_algo":    current_algo,
                "pid":             proc["pid"],
                "core":            proc["psr"],
                "cpu_percent":     proc["pcpu"],
                "elapsed_seconds": proc["etimes"],
            })
            latest_progress = _read_live_progress(scenario, current_algo)
        entry["latest_progress"] = latest_progress

        total = len(ALGO_ORDER)
        done = len(completed_algos)
        within_current = (latest_progress["pct"] / 100.0) if (latest_progress and current_algo not in completed_algos) else 0.0
        entry["models_done"]  = done
        entry["models_total"] = total
        entry["overall_pct"]  = round(min(100.0, (done + within_current) / total * 100), 1)

        # "running": true just means a matching process exists — it says
        # nothing about whether it's actually making progress. monitor.py
        # tracks step-count movement across polls (this endpoint is
        # stateless per-request, so it can't) and flags stalls itself.
        mon = monitor_state.get(scenario)
        entry["monitor_status"]  = (mon or {}).get("status", "unknown")
        entry["stalled_seconds"] = (mon or {}).get("stalled_seconds")

        result[scenario] = entry
    return result


_TRAIN_RATE_RE = re.compile(r"\[train\] step=([\d,]+)/[\d,]+ .*?steps/s=([\d,]+)")


def _recent_rate(head: str, tail: str, window: int = 3) -> int | None:
    """Recent training speed from the log alone. The [train] lines carry the cumulative average
    a_k = (s_k - s0) / T_k since the process started (s0 = resume step, from the [resume] line), so
    T_k = (s_k - s0) / a_k and the speed over the last `window` lines is
    (s_k - s_{k-w}) / (T_k - T_{k-w}). Falls back to the cumulative average with fewer lines."""
    m = re.search(r"\[resume\] .* at step ([\d,]+)", head)
    s0 = int(m[1].replace(",", "")) if m else 0
    rows = [(int(a.replace(",", "")), int(b.replace(",", ""))) for a, b in _TRAIN_RATE_RE.findall(tail)]
    rows = [(st, av) for st, av in rows if av > 0 and st > s0]
    if not rows:
        return None
    if len(rows) < 2:
        return rows[-1][1]
    (s1, a1), (s2, a2) = rows[-1 - min(window, len(rows) - 1)], rows[-1]
    dt = (s2 - s0) / a2 - (s1 - s0) / a1
    return round((s2 - s1) / dt) if dt > 0 else rows[-1][1]


def _training_proc_info(pid: int) -> dict:
    """exp_id / seed / reward mode (from the launcher-provided environment),
    owning batch (log directory) and training progress (log tail)."""
    info = {"exp_id": None, "seed": None, "variant": None, "batch": None, "paper_version": None, "progress_pct": None,
            "net": None, "device": None, "steps_per_sec": None, "steps_per_sec_avg": None}
    env = sysproc.environ(pid)
    info["exp_id"] = env.get("EXP_ID") or None
    info["seed"] = env.get("TRAIN_SEED") or None
    info["variant"] = env.get("REWARD_MODE") or None
    info["paper_version"] = env.get("PAPER_VERSION") or None   # v5.0.0: label runs started outside logs/<batch>/
    cmd = sysproc.cmdline(pid)
    arg = lambda flag: cmd[cmd.index(flag) + 1] if flag in cmd and cmd.index(flag) + 1 < len(cmd) else None
    if "paper_rl.train" in cmd:                            # v4.4.3: policy network and torch device
        info["net"] = arg("--net") or "mlp"
        dev = arg("--device") or "cpu"
        gpu = env.get("CUDA_VISIBLE_DEVICES", "")
        info["device"] = f"GPU {gpu}" if dev.startswith("cuda") and gpu else ("GPU" if dev.startswith("cuda") else "CPU")
    log_path = _proc_stdout_log_path(pid)
    if log_path:
        lp = Path(log_path)
        if lp.parent.parent == LOGS_ROOT:
            info["batch"] = lp.parent.name
        try:
            with open(lp, "rb") as fh:
                fh.seek(0, 2)
                fh.seek(max(0, fh.tell() - 8192))
                tail = fh.read().decode(errors="ignore")
            hits = _TRAIN_PCT_RE.findall(tail)
            info["progress_pct"] = float(hits[-1]) if hits else 0.0
            sps = re.findall(r"steps/s=([\d,]+)", tail)
            info["steps_per_sec_avg"] = int(sps[-1].replace(",", "")) if sps else None
            with open(lp, "rb") as fh:
                head = fh.read(4096).decode(errors="ignore")
            info["steps_per_sec"] = _recent_rate(head, tail)
        except OSError:
            pass
    return info


@app.get("/api/system")
def get_system():
    """Live, generic "what's actually running right now" view — independent
    of /api/progress's one-process-per-scenario assumption and /api/batches'
    logs/ naming convention, so it also picks up ad-hoc/exploratory
    runs (a hyperparameter sweep, a one-off timing probe, anything launched
    by hand) that neither of those endpoints know how to parse. A process
    counts as "related" if it runs under this project's venv interpreter or
    its cwd is inside the repo — see _project_related_procs()."""
    procs = _project_related_procs()
    for p in procs:
        if p.get("scenario") and p.get("algo"):
            p.update(_training_proc_info(p["pid"]))
    load1, load5, load15 = sysproc.loadavg()
    gpus = _gpu_status()
    gpu_of = {pid: g["index"] for g in gpus for pid in g.pop("_pids", [])}
    for p in procs:
        if p["pid"] in gpu_of:
            p["gpu"] = gpu_of[p["pid"]]
    return {
        "cpu_count": os.cpu_count(),
        "load_avg": {"1m": load1, "5m": load5, "15m": load15},
        "gpus": gpus,
        "host": _host_status(),
        "processes": procs,
    }


# nvidia-smi clocks_event_reasons bits (nvml.h) -> (zh, en); 0x1 (idle) is not a slowdown
_GPU_THROTTLE = {0x2: ("应用时钟设置", "applications clocks setting"), 0x4: ("软件功耗墙", "SW power cap"),
                 0x8: ("硬件降频", "HW slowdown"), 0x10: ("同步加速", "sync boost"),
                 0x20: ("软件热降频（温度目标）", "SW thermal slowdown (temperature target)"),
                 0x40: ("硬件热降频", "HW thermal slowdown"), 0x80: ("硬件电源制动", "HW power brake slowdown"),
                 0x100: ("显示时钟设置", "display clock setting")}
_GPU_FIELDS = ["index", "name", "uuid", "utilization.gpu", "utilization.memory", "memory.used", "memory.total",
               "temperature.gpu", "fan.speed", "power.draw", "power.limit", "clocks.sm", "clocks.max.sm", "clocks.mem",
               "pstate", "clocks_event_reasons.active", "pcie.link.gen.current", "pcie.link.width.current"]


def _smi(args: list[str]) -> str:
    try:
        return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _gpu_status() -> list[dict]:
    """v4.4.3: one entry per GPU from nvidia-smi (read-only); [] if there is none.
    Since v4.5.2 also power, clocks, fan, P-state, throttle reasons, PCIe link, the slowdown /
    target temperatures and the compute processes on each GPU (_pids, consumed by get_system)."""
    out = _smi([f"--query-gpu={','.join(_GPU_FIELDS)}", "--format=csv,noheader,nounits"])

    def num(x):
        try:
            return float(x)
        except ValueError:
            return None
    gpus, by_uuid = [], {}
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) != len(_GPU_FIELDS):
            continue
        r = dict(zip(_GPU_FIELDS, f))
        try:
            bits = int(r["clocks_event_reasons.active"], 16)
        except ValueError:
            bits = 0
        g = {"index": int(r["index"]), "name": r["name"], "util": num(r["utilization.gpu"]),
             "mem_util": num(r["utilization.memory"]), "mem_used": num(r["memory.used"]), "mem_total": num(r["memory.total"]),
             "temp": num(r["temperature.gpu"]), "fan": num(r["fan.speed"]), "power": num(r["power.draw"]),
             "power_limit": num(r["power.limit"]), "clock_sm": num(r["clocks.sm"]), "clock_sm_max": num(r["clocks.max.sm"]),
             "clock_mem": num(r["clocks.mem"]), "pstate": r["pstate"],
             "throttle": [{"zh": z, "en": e} for b, (z, e) in _GPU_THROTTLE.items() if bits & b],
             "pcie": f"Gen{r['pcie.link.gen.current']} x{r['pcie.link.width.current']}",
             "procs": 0, "procs_mem": 0.0, "_pids": []}
        gpus.append(g)
        by_uuid[r["uuid"]] = g
    for line in _smi(["--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"]).strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) == 3 and f[0] in by_uuid:
            g = by_uuid[f[0]]
            g["procs"] += 1
            g["procs_mem"] += num(f[2]) or 0.0
            if f[1].isdigit():
                g["_pids"].append(int(f[1]))
    q = _smi(["-q", "-d", "TEMPERATURE"])                    # same thresholds on every GPU of this machine
    for key, pat in (("temp_target", r"GPU Target Temperature\s*:\s*(\d+)"), ("temp_slowdown", r"GPU Slowdown Temp\s*:\s*(\d+)"),
                     ("temp_shutdown", r"GPU Shutdown Temp\s*:\s*(\d+)")):
        vals = re.findall(pat, q)
        for g, v in zip(gpus, vals):
            g[key] = float(v)
    return gpus


# ── GPU clock history (v4.5.2) ──────────────────────────────────────────────
# A daemon thread samples nvidia-smi every GPU_SAMPLE_SECONDS and keeps the last GPU_HISTORY_SECONDS in
# memory, so the panel can draw live clock curves that survive a page reload (lost on a panel restart).
GPU_SAMPLE_SECONDS, GPU_HISTORY_SECONDS = 2, 1800
_gpu_hist: "collections.deque" = None
_gpu_hist_lock = None


def _gpu_sampler() -> None:
    fields = "index,clocks.sm,clocks.max.sm,utilization.gpu,temperature.gpu,power.draw,clocks_event_reasons.active"
    while True:
        t = time.time()
        out = _smi([f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
        row = []
        for line in out.strip().splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) != 7:
                continue
            num = lambda x: float(x) if x.replace(".", "", 1).isdigit() else None
            try:
                bits = int(f[6], 16)
            except ValueError:
                bits = 0
            row.append({"i": int(f[0]), "clock": num(f[1]), "max": num(f[2]), "util": num(f[3]), "temp": num(f[4]),
                        "power": num(f[5]), "thr": [e for b, (_, e) in _GPU_THROTTLE.items() if bits & b]})
        if row:
            with _gpu_hist_lock:
                _gpu_hist.append({"t": round(t, 1), "gpus": row})
        time.sleep(max(0.2, GPU_SAMPLE_SECONDS - (time.time() - t)))


@app.on_event("startup")
def _start_gpu_sampler() -> None:
    global _gpu_hist, _gpu_hist_lock
    import collections
    import threading
    _gpu_hist = collections.deque(maxlen=GPU_HISTORY_SECONDS // GPU_SAMPLE_SECONDS)
    _gpu_hist_lock = threading.Lock()
    threading.Thread(target=_gpu_sampler, name="gpu-sampler", daemon=True).start()


@app.get("/api/gpu_history")
def get_gpu_history(since: float = 0.0):
    """GPU samples newer than `since` (unix seconds; 0 = the whole buffer)."""
    if _gpu_hist is None:
        return {"interval": GPU_SAMPLE_SECONDS, "window": GPU_HISTORY_SECONDS, "samples": []}
    with _gpu_hist_lock:
        samples = [s for s in _gpu_hist if s["t"] > since]
    return {"interval": GPU_SAMPLE_SECONDS, "window": GPU_HISTORY_SECONDS, "samples": samples}


_CPU_PREV: dict = {}                                        # last /proc/stat sample (per-core usage between polls)


def _read(path: str) -> str:
    try:
        return Path(path).read_text()
    except OSError:
        return ""


def _host_status() -> dict:
    """Machine-level hardware view (read-only, from /proc and /sys): CPU model / topology / clock /
    usage (overall and per logical core, since the previous poll) / package temperatures, memory
    and swap, the disk holding the project, uptime, kernel, NVIDIA driver."""
    if sysproc.IS_WIN:
        return _host_status_win()
    now = {}
    for line in _read("/proc/stat").splitlines():
        if line.startswith("cpu"):
            f = line.split()
            v = [int(x) for x in f[1:]]
            idle = v[3] + (v[4] if len(v) > 4 else 0)
            now[f[0]] = (sum(v[:8]), idle)
    usage, per_core = None, []
    if _CPU_PREV:
        def pct(k):
            if k not in _CPU_PREV or k not in now:
                return None
            dt, di = now[k][0] - _CPU_PREV[k][0], now[k][1] - _CPU_PREV[k][1]
            return round(100.0 * (1 - di / dt), 1) if dt > 0 else None
        usage = pct("cpu")
        per_core = [pct(f"cpu{m}") for m in range(os.cpu_count() or 0)]
    _CPU_PREV.clear()
    _CPU_PREV.update(now)

    cpuinfo = _read("/proc/cpuinfo")
    model = re.search(r"model name\s*:\s*(.+)", cpuinfo)
    mhz = [float(x) for x in re.findall(r"cpu MHz\s*:\s*([\d.]+)", cpuinfo)]
    sockets = len(set(re.findall(r"physical id\s*:\s*(\d+)", cpuinfo))) or None
    cores = len(set(re.findall(r"physical id\s*:\s*(\d+)\s*\n(?:.*\n)*?core id\s*:\s*(\d+)", cpuinfo))) or None
    max_mhz = _read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq").strip()
    temps = []
    for h in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        if _read(str(h / "name")).strip() != "coretemp":
            continue
        for lab in sorted(h.glob("temp*_label")):
            name = _read(str(lab)).strip()
            if name.startswith("Package"):
                t = _read(str(lab).replace("_label", "_input")).strip()
                crit = _read(str(lab).replace("_label", "_crit")).strip()
                if t:
                    temps.append({"name": name, "temp": int(t) / 1000, "crit": int(crit) / 1000 if crit else None})

    mem = {}
    for line in _read("/proc/meminfo").splitlines():
        k, _, v = line.partition(":")
        if v.strip().endswith("kB"):
            mem[k] = int(v.split()[0]) * 1024
    try:
        import shutil
        du = shutil.disk_usage(PROJECT_ROOT)
        disk = {"path": str(PROJECT_ROOT), "total": du.total, "used": du.used, "free": du.free}
    except OSError:
        disk = None
    up = _read("/proc/uptime").split()
    drv = _smi(["--query-gpu=driver_version", "--format=csv,noheader"]).strip().splitlines()
    cuda = re.search(r"CUDA Version:\s*([\d.]+)", _smi([]))
    return {
        "hostname": os.uname().nodename, "kernel": os.uname().release,
        "uptime_seconds": float(up[0]) if up else None,
        "cpu": {"model": model[1].strip() if model else None, "sockets": sockets, "cores": cores, "threads": os.cpu_count(),
                "mhz_avg": round(sum(mhz) / len(mhz)) if mhz else None,
                "mhz_max": round(int(max_mhz) / 1000) if max_mhz.isdigit() else None,
                "usage": usage, "per_core": per_core, "temps": temps},
        "memory": {"total": mem.get("MemTotal"), "available": mem.get("MemAvailable"),
                   "cached": (mem.get("Cached", 0) + mem.get("Buffers", 0) + mem.get("SReclaimable", 0)) or None,
                   "swap_total": mem.get("SwapTotal"), "swap_free": mem.get("SwapFree")},
        "disk": disk,
        "nvidia_driver": drv[0] if drv else None, "cuda": cuda[1] if cuda else None,
    }


def _host_status_win() -> dict:
    """_host_status() for Windows, from psutil: same keys; sockets, package temperatures and the page-cache size
    are not available there and come back empty."""
    import psutil
    import shutil

    def times(t):
        return (t.user + t.system + t.idle, t.idle)
    now = {"cpu": times(psutil.cpu_times())}
    now.update({f"cpu{m}": times(t) for m, t in enumerate(psutil.cpu_times(percpu=True))})
    usage, per_core = None, []
    if _CPU_PREV:
        def pct(k):
            if k not in _CPU_PREV or k not in now:
                return None
            dt, di = now[k][0] - _CPU_PREV[k][0], now[k][1] - _CPU_PREV[k][1]
            return round(100.0 * (1 - di / dt), 1) if dt > 0 else None
        usage = pct("cpu")
        per_core = [pct(f"cpu{m}") for m in range(os.cpu_count() or 0)]
    _CPU_PREV.clear()
    _CPU_PREV.update(now)
    cur, mx = sysproc.cpu_freq_mhz()
    try:
        du = shutil.disk_usage(PROJECT_ROOT)
        disk = {"path": str(PROJECT_ROOT), "total": du.total, "used": du.used, "free": du.free}
    except OSError:
        disk = None
    drv = _smi(["--query-gpu=driver_version", "--format=csv,noheader"]).strip().splitlines()
    cuda = re.search(r"CUDA Version:\s*([\d.]+)", _smi([]))
    return {
        "hostname": sysproc.hostname(), "kernel": sysproc.kernel(), "uptime_seconds": sysproc.uptime_seconds(),
        "cpu": {"model": sysproc.cpu_model(), "sockets": None, "cores": psutil.cpu_count(logical=False),
                "threads": os.cpu_count(), "mhz_avg": cur, "mhz_max": mx, "usage": usage, "per_core": per_core, "temps": []},
        "memory": sysproc.memory(),
        "disk": disk,
        "nvidia_driver": drv[0] if drv else None, "cuda": cuda[1] if cuda else None,
    }


def _driver_alive(manifest: dict) -> bool:
    """docs/data_spec.md §3: manifest v2 records the driver's pid; alive = that pid still runs a driver script."""
    pid = manifest.get("driver_pid")
    return bool(pid) and "src/scripts/run_" in sysproc.cmd(pid)


def _live_exp_ids(procs: list[dict]) -> set[str]:
    """exp_id of every live training process. Two sources, either is enough:
    the EXP_ID environment variable every campaign launcher passes to
    run_all.py, and the trailing _<exp_id>.log of the process's stdout log
    (older launchers). Matching on exp_id rather than (scenario, algo) keeps
    a stale entry of a killed batch from borrowing liveness from an
    unrelated later campaign's process for the same scenario/algo."""
    exp_ids = set()
    for p in procs:
        eid = sysproc.environ(p["pid"]).get("EXP_ID")
        if eid:
            exp_ids.add(eid)
        log_path = _proc_stdout_log_path(p["pid"])
        m = LOG_EXP_ID_RE.search(Path(log_path).name) if log_path else None
        if m:
            exp_ids.add(m["exp_id"])
    return exp_ids


# Old-style batch log name: {scenario}_{algo}_{steps}_seed{seed}_{exp_id}.log
BATCH_LOG_DIR_RE = re.compile(
    r"^(?P<scenario>eq|gt|lt)_(?P<algo>\w+)_(?P<steps>\d+)_seed(?P<seed>\d+)_(?P<exp_id>[0-9a-f]+)\.log$"
)
LOG_EXP_ID_RE = re.compile(r"_(?P<exp_id>[0-9a-f]{8})\.log$")
LOGS_ROOT = PROJECT_ROOT / "logs"


def _manifest_runs(manifest: dict) -> list[dict]:
    """Flatten a campaign manifest's nested exp_ids dict into runs. Launchers
    nest it differently ({scen: {algo: {seed: id}}} for seed campaigns,
    {mode: {scen: {algo: id}}} for the reward pilot), so each key on the path
    is classified instead of assuming one order: lt/eq/gt is the scenario,
    a member of manifest["algos"] is the algo, a bare integer is the seed,
    and anything else is a variant label (e.g. a reward mode)."""
    algos = set(manifest.get("algos") or [])
    # v4.4.3: "keys" maps a manifest key to a variant of the (single) algo, e.g.
    # {"mask_ppo": "graph", "mask_ppo_mlp": "mlp"}; the results live under the algo.
    keys = manifest.get("keys") if isinstance(manifest.get("keys"), dict) else {}
    key_algo = (manifest.get("algos") or [None])[0]
    runs = []

    def walk(node, path):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, path + [str(k)])
            return
        if not isinstance(node, str):
            return
        run = {"scenario": None, "algo": None, "seed": None, "variant": "", "exp_id": node}
        variant = []
        for k in path:
            if k in SCENARIOS and run["scenario"] is None:
                run["scenario"] = k
            elif k in keys and run["algo"] is None:
                # v4.5: manifest["variants"][key]["algo"] -- a batch may mix algos (Mask-DQN and Mask-DDQN)
                run["algo"] = (manifest.get("variants") or {}).get(k, {}).get("algo") or key_algo
                variant.append(keys[k])
            elif k in algos and run["algo"] is None:
                run["algo"] = k
            elif k.isdigit() and run["seed"] is None:
                run["seed"] = int(k)
            else:
                variant.append(k)
        if run["scenario"] and run["algo"]:
            if run["seed"] is None and manifest.get("seed") is not None:
                run["seed"] = int(manifest["seed"])
            run["variant"] = "/".join(variant)
            runs.append(run)

    walk(manifest.get("exp_ids") or {}, [])

    # Planned but not yet launched: the manifest only lists launched runs, so
    # fill in the rest of scenarios x algos x modes x seeds as queued
    # (exp_id None) -- otherwise queued jobs are invisible until they start.
    scens = manifest.get("scenarios") or []
    seeds = manifest.get("seeds") or ([manifest["seed"]] if manifest.get("seed") is not None else [None])
    modes = list(keys.values()) if keys else (manifest.get("modes") or [""])
    if scens and algos:
        have = {(r["scenario"], r["algo"], r["variant"], r["seed"]) for r in runs}
        vmap = manifest.get("variants") or {}
        combos = ([(keys[k], v["algo"]) for k, v in vmap.items() if k in keys] if vmap
                  else [(m, al) for m in modes for al in manifest["algos"]])
        for (mode, algo), scen, seed in itertools.product(combos, scens, seeds):
            seed = int(seed) if seed is not None else None
            if (scen, algo, mode, seed) not in have:
                runs.append({"scenario": scen, "algo": algo, "seed": seed, "variant": mode, "exp_id": None})
    return runs


def _v2_runs(manifest: dict) -> list[dict]:
    """manifest v2 (docs/data_spec.md §3): every planned run with its role / group / params; "variant" stays empty
    (params replace it)."""
    return [{"scenario": r["scenario"], "algo": r["algo"], "seed": r.get("seed"), "variant": "", "exp_id": r.get("exp_id"),
             "key": r.get("key"), "role": r.get("role") or "main", "group": r.get("group"),
             "depends_on": r.get("depends_on") or [], "params": r.get("params") or {}, "steps": r.get("steps")}
            for r in manifest.get("runs", [])]


def _legacy_runs(runs: list[dict]) -> list[dict]:
    """docs/data_spec.md §5: an old manifest's runs in the v2 shape -- role main, the old variant label in
    params.variant (the panel drops it when it equals the network)."""
    for r in runs:
        r.update(key=None, role="main", group=None, depends_on=[], steps=None,
                 params={"variant": r["variant"]} if r["variant"] else {})
    return runs


def _slot(r: dict) -> tuple:
    """A run's place in the plan: scenario, algo, role, params, steps, seed."""
    return (r["scenario"], r["algo"], r.get("role"), json.dumps(r.get("params") or {}, sort_keys=True), r.get("steps"), r["seed"])


def _batch_runs(log_dir: Path) -> tuple[list[dict], dict]:
    """(runs, manifest) of one batch. manifest.json wins when present;
    otherwise runs come from old-style log file names."""
    manifest_path = log_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("kind") == "eval":       # no training runs / exp_ids, see _eval_batch_state
                return [], manifest
            if manifest.get("schema") == 2:          # docs/data_spec.md §3: the plan is explicit
                return _v2_runs(manifest), manifest
            return _legacy_runs(_manifest_runs(manifest)), manifest
        except (json.JSONDecodeError, OSError):
            pass
    runs = []
    for f in sorted(log_dir.glob("*.log")):
        m = BATCH_LOG_DIR_RE.match(f.name)
        if m:
            runs.append({"scenario": m["scenario"], "algo": m["algo"], "seed": int(m["seed"]),
                         "variant": "", "exp_id": m["exp_id"]})
    return _legacy_runs(runs), {}


def _branch_holding(runs: list[dict]) -> str | None:
    """Branch whose results/ tree holds this batch's runs (old batches have
    no manifest saying which branch they ran on). None = current branch."""
    if not RESULTS_ROOT_BASE.is_dir():
        return None
    for r in runs:
        for bdir in RESULTS_ROOT_BASE.iterdir():
            if r["exp_id"] and (bdir / r["scenario"] / r["algo"] / r["exp_id"]).is_dir():
                return bdir.name
    return None


_TRAIN_PCT_RE = re.compile(r"\[train\] step=[\d,]+/[\d,]+ \(\s*([\d.]+)%\)")


def _log_train_pct(log_dir: Path, exp_id: str) -> float | None:
    """Latest "[train] ... (P%)" in this run's own log -- per run, unlike
    .progress.json, which concurrent runs of one algo overwrite in turn."""
    for f in log_dir.glob(f"*{exp_id}*.log"):
        try:
            with open(f, "rb") as fh:
                fh.seek(0, 2)
                fh.seek(max(0, fh.tell() - 8192))
                tail = fh.read().decode(errors="ignore")
        except OSError:
            continue
        hits = _TRAIN_PCT_RE.findall(tail)
        if hits:
            return float(hits[-1])
    return None


def _birth_time(paths: list[Path]) -> float | None:
    """Earliest creation time of these files. ctime is no good for a batch's start:
    it moves on every write to a log, so it tracked the oldest *last write*."""
    paths = [str(p) for p in paths if p.is_file()]
    if not paths:
        return None
    try:
        out = subprocess.run(["stat", "-c", "%W", *paths], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    times = [int(t) for t in out.split() if t.lstrip("-").isdigit() and int(t) > 0]
    return float(min(times)) if times else None


def _elapsed(st: dict) -> float:
    end = time.time() if st["status"] == "running" else st["last_updated"]
    return round(max(end - st["started_at"], 0.0), 1)


# ── evaluation batches ──────────────────────────────────────────────────────
# A batch whose manifest.json has "kind": "eval" re-evaluates saved models (no
# training, no exp_id of its own). Its manifest lists every job up front:
#   {"kind": "eval", "version", "script", "log", "workers", "started_at",
#    "jobs": [{"scenario", "algo", "seed"}],
#    "raw": "<per-run jsonl, written when the script ends>",
#    "raw_format": "best_of_k" | "single", "ks": [...], "report", "description"}
# Metrics per K: success rate; AR and ILP AR averaged over the same successful
# instances; AR gap = ILP AR - AR.
# A job is done once its run is in the raw file or the log has
# "done <scen> <algo> seed<N> (<ms> ms/episode)". While the script is alive,
# the first `workers` unfinished jobs are running (Pool.map hands jobs out in
# order, one at a time), the rest are queued.
EVAL_DONE_RE = re.compile(r"done (?P<scen>lt|eq|gt) (?P<algo>\S+) seed(?P<seed>\d+) \((?P<ms>[\d.]+) ms/episode\)")
_eval_raw_cache: dict[str, tuple[float, dict]] = {}


def _script_alive(script: str) -> bool:
    return bool(sysproc.find(re.escape(script.replace("\\", "/"))))


def _eval_raw_summary(manifest: dict) -> dict:
    """(scen, algo, seed) -> {"ms": ms/episode, "k": {K: [success rate, AR, ILP AR]}},
    from the raw jsonl; cached on its mtime (it can be tens of MB)."""
    path = PROJECT_ROOT / manifest.get("raw", "")
    if not manifest.get("raw") or not path.is_file():
        return {}
    mtime = path.stat().st_mtime
    hit = _eval_raw_cache.get(str(path))
    if hit and hit[0] == mtime:
        return hit[1]
    ks = manifest.get("ks") or [1]
    out = {}
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:          # a run being appended right now
                continue
            key = (r["scen"], r["algo"], int(r["seed"]))
            rows = r["rows"]
            per_k = {}
            for k in ks:
                n_ok, ar_sum, ilp_sum = 0, 0.0, 0.0
                for x in rows:
                    if manifest.get("raw_format") == "best_of_k":
                        ok, ar = max(x["samples"][:k], key=lambda s: (s[0], s[1]))
                    else:
                        ok, ar = x["success"], x["ar"]
                    if ok:
                        n_ok, ar_sum, ilp_sum = n_ok + 1, ar_sum + ar, ilp_sum + x["ar_star"]
                # [success rate, AR, ILP AR] -- AR and ILP AR over the same successful instances
                per_k[str(k)] = [n_ok / len(rows), ar_sum / n_ok if n_ok else None, ilp_sum / n_ok if n_ok else None]
            ms = r.get("ms_episode")
            if ms is None and rows and "ms" in rows[0]:
                ms = sum(x["ms"] for x in rows) / len(rows)
            out[key] = {"ms": ms, "k": per_k}
    _eval_raw_cache[str(path)] = (mtime, out)
    return out


def _eval_batch_state(batch_name: str, manifest: dict) -> dict:
    log_dir = LOGS_ROOT / batch_name
    log = PROJECT_ROOT / manifest["log"] if manifest.get("log") else None
    done_ms = {}
    if log and log.is_file():
        for m in EVAL_DONE_RE.finditer(log.read_text(errors="ignore")):
            done_ms[(m["scen"], m["algo"], int(m["seed"]))] = float(m["ms"])
    summary = _eval_raw_summary(manifest)
    alive = bool(manifest.get("script")) and _script_alive(manifest["script"])
    free = int(manifest.get("workers") or 1) if alive else 0
    runs = []
    for n in manifest.get("jobs", []):
        key = (n["scenario"], n["algo"], int(n["seed"]))
        if key in summary or key in done_ms:
            status = "done"
        elif free:
            status, free = "running", free - 1
        else:
            status = "queued" if alive else "skipped"
        runs.append({"scenario": n["scenario"], "algo": n["algo"], "seed": int(n["seed"]), "variant": "",
                     "exp_id": None, "status": status,
                     "ms": (summary.get(key) or {}).get("ms") or done_ms.get(key),
                     "metrics": (summary.get(key) or {}).get("k")})
    counts = {s: sum(1 for r in runs if r["status"] == s) for s in ("done", "running", "queued", "stopped", "skipped")}
    total = len(runs)
    if (log_dir / ".cancelled").is_file():
        status = "cancelled"
    elif alive:
        status = "running"
    elif total and counts["done"] == total:
        status = "finished"
    else:
        status = "stopped"
    files = [p for p in (log, PROJECT_ROOT / manifest.get("raw", "_")) if p and p.is_file()]
    started = manifest.get("started_at") or _birth_time(files) or log_dir.stat().st_ctime
    return {
        "batch_name": batch_name, "kind": "eval", "status": status,
        "version": manifest.get("version"), "branch": _active_space(), "steps": None,
        "description": manifest.get("description"), "report": manifest.get("report"),
        "ks": manifest.get("ks") or [1], "workers": manifest.get("workers"),
        "total_runs": total, **counts,
        "overall_pct": round(100.0 * counts["done"] / total, 1) if total else 0.0,
        "started_at": started,
        "last_updated": max([p.stat().st_mtime for p in files] or [log_dir.stat().st_mtime]),
        "runs": runs, "results_root": None, "ilp": manifest.get("ilp"),
    }


def _eval_batch_progress(st: dict) -> dict:
    import statistics
    groups: dict[tuple, list[dict]] = {}
    for r in st["runs"]:
        groups.setdefault((r["scenario"], r["algo"]), []).append(r)

    def agg(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return [None, None]
        return [statistics.fmean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0]

    rows = []
    for (scenario, algo), rs in groups.items():
        done = [r for r in rs if r["status"] == "done"]
        metrics = {}
        for k in map(str, st["ks"]):
            got = [r["metrics"][k] for r in done if r["metrics"] and k in r["metrics"]]
            metrics[k] = {"success": agg([g[0] for g in got]), "ar": agg([g[1] for g in got]),
                          "ilp_ar": agg([g[2] for g in got]),
                          "gap": agg([g[2] - g[1] for g in got if g[1] is not None]), "n": len(got)}
        rows.append({"scenario": scenario, "algo": algo, "variant": "", "n_done": len(done), "n_total": len(rs),
                     "ms": agg([r["ms"] for r in done]), "metrics": metrics,
                     "seeds": sorted(({"seed": r["seed"], "status": r["status"], "exp_id": None,
                                       "progress_pct": None} for r in rs), key=lambda x: x["seed"])})
    st.pop("runs")
    st.pop("results_root")
    st["rows"] = rows
    st["elapsed_seconds"] = _elapsed(st)
    return st


def _batch_state(batch_name: str, live_exp_ids: set[str]) -> dict | None:
    log_dir = LOGS_ROOT / batch_name
    runs, manifest = _batch_runs(log_dir)
    if manifest.get("kind") == "eval":
        return _eval_batch_state(batch_name, manifest)
    if not runs:
        return None
    branch = manifest.get("results_space") or manifest.get("branch") or _branch_holding(runs)
    results_root = _results_root(branch)
    for r in runs:
        if r["exp_id"] is None:
            r["status"] = "queued"
            continue
        run_dir = results_root / r["scenario"] / r["algo"] / r["exp_id"]
        if (run_dir / "results.json").is_file():
            r["status"] = "done"
        elif r["exp_id"] in live_exp_ids:
            r["status"] = "running"
        elif (run_dir / ".progress.json").is_file() or run_dir.is_dir():
            r["status"] = "stopped"   # started, never finished, not alive
        else:
            r["status"] = "queued"

    # A slot can hold several attempts after a crash/retry: keep the best one.
    rank = {"done": 0, "running": 1, "waiting": 2, "queued": 2, "stopped": 3}
    best: dict[tuple, dict] = {}
    for r in runs:
        slot = _slot(r)
        if slot not in best or rank[r["status"]] < rank[best[slot]["status"]]:
            best[slot] = r
    runs = list(best.values())
    # v2: a run that waits for a group (e.g. the lambda_max sweep) still running or queued
    open_groups = {r["group"] for r in runs if r.get("group") and r["status"] in ("running", "queued", "waiting")}
    for r in runs:
        if r["status"] == "queued" and any(g in open_groups for g in r.get("depends_on") or []):
            r["status"] = "waiting"

    counts = {s: sum(1 for r in runs if r["status"] == s) for s in rank}
    # A manifest only lists runs launched so far; the planned total is the
    # product of its scenarios / algos / seeds / modes lists.
    total = 1
    # "keys" (v4.4.3+) already names every variant together with its algo; "algos" then only lists
    # the algos those keys use, so multiplying both double-counts (v5.0.2: 900 planned instead of 90).
    dims = ("scenarios", "seeds", "modes", "keys") if manifest.get("keys") else ("scenarios", "algos", "seeds", "modes")
    for k in dims:
        if isinstance(manifest.get(k), (list, dict)) and manifest[k]:
            total *= len(manifest[k])
    if manifest.get("schema") == 2:                   # the plan is explicit
        total = len(manifest.get("runs", []))
    total = max(total if manifest else 0, len(runs))
    if (log_dir / ".cancelled").is_file():
        status = "cancelled"
    elif counts["running"] or (counts["done"] < len(runs) and _driver_alive(manifest)):
        status = "running"                            # v2: the driver is alive between launches too
    elif counts["done"] == len(runs):
        status = "finished"
    else:
        status = "stopped"
    if status in ("stopped", "cancelled", "finished"):
        # nothing is going to launch them any more
        for r in runs:
            if r["status"] in ("queued", "waiting"):
                r["status"] = "skipped"
        counts["skipped"] = counts.pop("queued") + counts.pop("waiting")
        counts["queued"] = counts["waiting"] = 0
    else:
        counts["skipped"] = 0
    log_files = list(log_dir.glob("*.log"))
    mtimes = [f.stat().st_mtime for f in log_files] or [log_dir.stat().st_mtime]
    ctimes = [f.stat().st_ctime for f in log_files] or [log_dir.stat().st_ctime]
    return {
        "batch_name": batch_name,
        "status": status,
        "version": manifest.get("version"),
        # docs/data_spec.md: main / smoke / test (old batches: from the name)
        "purpose": manifest.get("purpose") or ("smoke" if "smoke" in batch_name else "main"),
        "title": manifest.get("title"),
        "branch": branch or _active_space(),
        "steps": manifest.get("steps"),
        "lam_sweep": manifest.get("lam_sweep"), "lambda_max": manifest.get("lambda_max"),
        "total_runs": total,
        **counts,
        "queued": counts["queued"] + (total - len(runs)),
        "overall_pct": round(100.0 * counts["done"] / total, 1),
        "started_at": _birth_time(log_files + [log_dir / "manifest.json"]) or min(ctimes),
        "last_updated": max(mtimes),
        "runs": runs,
        "results_root": results_root,
    }


REPORT_RE = re.compile(r"^\[report\] regret (\d+)/(\d+)")
REGRET_RE = re.compile(r"^\[regret\] solved (\d+)/(\d+) .*eta ([\d.]+) min")
SOLVED_RE = re.compile(r"^solved in ([\d.]+) min")


def _report_progress(batch_name: str) -> dict | None:
    """v4.4.11: report stage of a batch (after training), from its driver log logs/run_<batch>_driver.log:
    "[report] replay", "[report] regret k/n" (report scripts) and "[regret] solved x/y ... eta m min"
    (src/scripts/diag_regret.py). Overall = (finished diagnostics + current fraction) / n; older scripts
    without "[report] regret k/n" give the current diagnostic only (n = None). None before training ends."""
    log = LOGS_ROOT / f"run_{batch_name}_driver.log"
    if not log.is_file():
        return None
    with open(log, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 400_000))
        lines = f.read().decode("utf-8", "replace").splitlines()
    done_at = max((m for m, l in enumerate(lines) if l.startswith("=== done")), default=None)
    if done_at is None:
        return None
    after = lines[done_at + 1:]
    finished = any(l.startswith("report -> ") and "/regret_" not in l for l in after)
    k = n = None
    x = y = eta = None
    durations = [float(m_.group(1)) for l in after if (m_ := SOLVED_RE.match(l))]
    stage = "replay" if any(l.startswith("[report] replay") for l in after) else "starting"
    for l in after:
        if m_ := REPORT_RE.match(l):
            k, n, x, y, eta = int(m_.group(1)), int(m_.group(2)), None, None, None
            stage = "regret"
        elif m_ := REGRET_RE.match(l):
            x, y, eta = int(m_.group(1)), int(m_.group(2)), float(m_.group(3))
            stage = "regret"
        elif l.endswith("steps to solve"):
            stage, x, y, eta = "regret", 0, None, None
    if k is None and stage == "regret":
        k = len(durations) + (0 if x is not None and y and x == y else 1)   # old scripts: count finished diagnostics
    cur = (x / y) if (x is not None and y) else 0.0
    pct = None
    if n:
        pct = round(100 * min(1.0, ((k or 1) - 1 + cur) / n), 1)
        if eta is not None and durations:
            eta = eta + (n - (k or 1)) * (sum(durations) / len(durations))
    return {"stage": "done" if finished else stage, "finished": finished, "k": k, "n": n,
            "current_done": x, "current_total": y, "current_pct": round(100 * cur, 1) if y else None,
            "overall_pct": 100.0 if finished else pct, "eta_minutes": None if finished or eta is None else round(eta, 1),
            "updated": log.stat().st_mtime}


QUEUE_PATH = LOGS_ROOT / "queue.json"


@app.get("/api/queue")
def get_queue():
    """Read-only view of the serial experiment queue (logs/queue.json, managed by src/scripts/queue_runner.py
    from the command line) and whether its runner service is active."""
    try:
        q = json.loads(QUEUE_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        q = {"items": [], "paused": False, "updated": None}
    active = ""
    if not sysproc.IS_WIN:
        try:
            active = subprocess.run(["systemctl", "--user", "is-active", "my-code-queue.service"],
                                    capture_output=True, text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            active = ""
    if active not in ("active", "inactive", "failed", "activating", "deactivating"):   # no systemd (Docker, Windows)
        try:
            active = "active" if sysproc.find(r"queue_runner\.py run") else "inactive"
        except Exception:
            active = "unknown"
    return {"items": [{k: it.get(k) for k in ("id", "status", "wait_for", "added", "started", "finished", "exit", "log", "cmd")}
                      for it in q.get("items", [])],
            "paused": bool(q.get("paused")), "updated": q.get("updated"), "runner": active}


@app.get("/api/batches")
def list_batches(all: bool = False, branch: str | None = None):
    """Batches under logs/ (one subdirectory each, described by a
    manifest.json or by old-style run log names). Default: only batches with
    a live run (what "currently training" needs). all=true: every batch with
    its status (running / finished / stopped / cancelled), newest first."""
    if not LOGS_ROOT.is_dir():
        return {"batches": []}
    live = _live_exp_ids(_ps_snapshot())
    batches = []
    for d in LOGS_ROOT.iterdir():
        if not d.is_dir():
            continue
        st = _batch_state(d.name, live)
        if st is None:
            continue
        st["report"] = _report_progress(d.name) if st["status"] != "running" else None
        reporting = bool(st["report"] and not st["report"]["finished"] and time.time() - st["report"]["updated"] < 3600)
        if not all and st["status"] != "running" and not reporting:
            continue
        if branch and st["branch"] != branch:
            continue
        st.pop("runs")
        st.pop("results_root")
        batches.append(st)
    batches.sort(key=lambda b: b["last_updated"], reverse=True)
    return {"batches": batches}


def _reference_rows(batch_name: str, agg) -> list[dict]:
    """docs/data_spec.md §3: the manifest's references (other batches' runs), one row per (scenario, label), with
    the metrics of their results.json; role "reference"."""
    try:
        manifest = json.loads((LOGS_ROOT / batch_name / "manifest.json").read_text())
    except (OSError, json.JSONDecodeError):
        return []
    groups: dict[tuple, list[dict]] = {}
    for ref in manifest.get("references") or []:
        groups.setdefault((ref["scenario"], ref["algo"], json.dumps(ref.get("label") or {}, sort_keys=True)), []).append(ref)
    rows = []
    keys = ("test_success_rate", "test_ar_mean", "ilp_ar", "test_cap_viol_rate", "test_conflict_viol_rate", "test_exit_rate")
    for (scenario, algo, _), refs in groups.items():
        got = []
        for ref in refs:
            run = _row_from_run(scenario, algo, _results_root(ref.get("results_space")) / scenario / algo / str(ref.get("exp_id")))
            got.append((ref, run))
        done = [run for _, run in got if run]
        row = {"scenario": scenario, "algo": algo, "variant": "", "key": None, "role": "reference",
               "label": refs[0].get("label"), "params": refs[0].get("params") or {}, "steps": refs[0].get("steps"),
               "waiting_for": [], "net": refs[0].get("net"), "device": None,
               "full_episode": any(run.get("full_episode") for run in done), "n_done": len(done), "n_total": len(refs),
               "seeds": sorted(({"seed": ref.get("seed"), "status": "done" if run else "stopped", "exp_id": ref.get("exp_id"),
                                 "progress_pct": None, "branch": ref.get("results_space")} for ref, run in got),
                               key=lambda x: x["seed"] or 0)}
        for k in keys:
            row[k + "_mean"], row[k + "_std"] = agg([run.get(k) for run in done])
        rows.append(row)
    return rows


@app.get("/api/batch_progress/{batch_name}")
def get_batch_progress(batch_name: str):
    """Per-run status and metrics of one batch, plus mean/std per
    (scenario, algo, variant) over the finished seeds."""
    import statistics
    if not (LOGS_ROOT / batch_name).is_dir():
        raise HTTPException(status_code=404, detail=f"no such batch: {batch_name}")
    st = _batch_state(batch_name, _live_exp_ids(_ps_snapshot()))
    if st is None:
        raise HTTPException(status_code=404, detail=f"batch {batch_name} has no runs")
    if st.get("kind") == "eval":
        return _eval_batch_progress(st)
    results_root = st.pop("results_root")

    for r in st["runs"]:
        r["progress_pct"] = None
        run_dir = results_root / r["scenario"] / r["algo"] / (r["exp_id"] or "_")
        if r["status"] == "done":
            row = _row_from_run(r["scenario"], r["algo"], run_dir)
            if row:
                for k in ("test_success_rate", "test_ar_mean", "ilp_ar",
                          "test_cap_viol_rate", "test_conflict_viol_rate", "test_exit_rate", "device", "net", "full_episode",
                          "final_lambda"):
                    r[k] = row.get(k)
        elif r["status"] == "running":
            r["progress_pct"] = _log_train_pct(LOGS_ROOT / batch_name, r["exp_id"])

    def agg(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return None, None
        return round(statistics.fmean(vals), 6), (round(statistics.stdev(vals), 6) if len(vals) > 1 else 0.0)

    groups: dict[tuple, list[dict]] = {}
    for r in st["runs"]:
        groups.setdefault(_slot(r)[:5], []).append(r)
    rows = []
    for (scenario, algo, *_), rs in groups.items():
        done = [r for r in rs if r["status"] == "done"]
        r0 = rs[0]
        row = {"scenario": scenario, "algo": algo, "variant": r0["variant"], "key": r0.get("key"),
               "role": r0.get("role") or "main", "params": r0.get("params") or {}, "steps": r0.get("steps"),
               "waiting_for": sorted({g for r in rs if r["status"] == "waiting" for g in r.get("depends_on") or []}),
               "net": next((r.get("net") for r in done if r.get("net")), None),
               "device": "/".join(sorted({r["device"] for r in done if r.get("device")})) or None,
               "full_episode": any(r.get("full_episode") for r in done),
               "n_done": len(done), "n_total": len(rs),
               "seeds": sorted(({"seed": r["seed"], "status": r["status"], "exp_id": r["exp_id"],
                                 "progress_pct": r["progress_pct"]} for r in rs),
                               key=lambda x: (x["seed"] is None, x["seed"] or 0))}
        for k in ("test_success_rate", "test_ar_mean", "ilp_ar", "test_cap_viol_rate", "test_conflict_viol_rate",
                  "test_exit_rate", "final_lambda"):
            row[k + "_mean"], row[k + "_std"] = agg([r.get(k) for r in done])
        rows.append(row)
    scen_order = {"lt": 0, "eq": 1, "gt": 2}
    rows.sort(key=lambda x: (scen_order.get(x["scenario"], 9), x["algo"], x["variant"]))
    st["rows"] = rows + _reference_rows(batch_name, agg)
    st["elapsed_seconds"] = _elapsed(st)
    st["report"] = _report_progress(batch_name) if st["status"] != "running" else None
    return st


ICONS = ["favicon.ico", "favicon.svg", "favicon-16x16.png", "favicon-32x32.png", "favicon-48x48.png", "apple-touch-icon.png",
         "apple-touch-icon-precomposed.png", "apple-touch-icon-120x120.png", "apple-touch-icon-152x152.png",
         "apple-touch-icon-167x167.png", "icon-192.png", "icon-512.png", "site.webmanifest"]


@app.get("/{name}", include_in_schema=False)
def icon(name: str):
    """Icons from app/frontend/public (copied into static/ by the Vite build). iOS also probes
    apple-touch-icon-precomposed.png on its own; it gets the normal 180px icon."""
    if name == "classic":                               # /classic -> the old panel (this route is matched first)
        return RedirectResponse("/classic/")
    if name not in ICONS:
        raise HTTPException(404)
    path = APP_DIR / "static" / ("apple-touch-icon.png" if name == "apple-touch-icon-precomposed.png" else name)
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path, headers={"Cache-Control": "public, max-age=86400"})


@app.get("/classic/", response_class=HTMLResponse)
def classic_dashboard():
    html = (APP_DIR / "static" / "index.html").read_text()
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


@app.get("/", response_class=HTMLResponse)
def dashboard():
    new = APP_DIR / "static_v2" / "index.html"
    html = (new if new.is_file() else APP_DIR / "static" / "index.html").read_text()
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


from .v2 import router as v2_router  # noqa: E402  (v2 imports this module lazily)
from .v2.api import warm_traces  # noqa: E402
app.include_router(v2_router)
app.on_event("startup")(warm_traces)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8081)
