#!/usr/bin/env python3
"""Archive a finished series (default v7) as the non-training batch <series>_archive (docs/data_spec.md §0, §6).

    .venv/bin/python src/scripts/archive_series.py [--series v7] [--dry-run]

Moves only, never deletes. Idempotent: what is already archived is only verified.
1. results/<x> -> results/archive/<series>/<x> for every entry except KEEP (training pool, current series, archive);
   loose files (.log / .sh / .db ...) -> results/archive/<series>/_loose/.
2. Every batch manifest logs/<b>/manifest.json not of the current series (name not starting with CURRENT_PREFIX):
   results_space -> archive/<series>/<space>, "outputs" under results/ likewise.
3. Run-log symlinks under logs/ that point into the moved results are re-pointed to the archive.
4. Those batches are marked archived for the panel (logs/<b>/.panel.json, note says why).
Every action is listed in logs/<series>_archive/archive.log.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
from shared.batch_manifest import nontrain_batch  # noqa: E402

LOGS, RES = ROOT / "logs", ROOT / "results"
KEEP = {"sup_diag", "v8", "archive"}          # training pool (all series), current series, the archive itself
CURRENT_PREFIX = "v8_"
NOTE = {"v7": "v7：旧时延定义（欧氏距离 / 按请求数加权），已由 v8 取代（2026-12-10 归档）"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="v7")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    batch = f"{a.series}_archive"
    arch = RES / "archive" / a.series
    log_p = LOGS / batch / "archive.log"
    log_p.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_p, "a")

    def log(msg: str) -> None:
        fh.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {'(dry) ' if a.dry_run else ''}{msg}\n")
        fh.flush()

    title = {"zh": f"归档 {a.series} 系列：结果移到 results/archive/{a.series}/，批次标为已归档（只移动不删除）",
             "en": f"Archive series {a.series}: results moved to results/archive/{a.series}/, batches marked archived"}
    with nontrain_batch(batch, "data", __file__, title, outputs=[f"results/archive/{a.series}/"],
                        logs=[str(log_p.relative_to(ROOT))]):
        log(f"start (series {a.series}, keep {sorted(KEEP)})")
        # 1. results
        n = 0
        for p in sorted(RES.iterdir()):
            if p.name in KEEP:
                continue
            dst = arch / p.name if p.is_dir() else arch / "_loose" / p.name
            if dst.exists():
                raise FileExistsError(dst)
            log(f"move results/{p.name} -> {dst.relative_to(ROOT)}")
            if not a.dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), str(dst))
            n += 1
        log(f"1. results: {n} moved now; archive holds {len(list(arch.iterdir())) if arch.exists() else 0} entries")
        # 2 + 4. manifests and panel marks
        mans = marks = 0
        old = [d for d in sorted(LOGS.iterdir()) if (d / "manifest.json").is_file()
               and not d.name.startswith(CURRENT_PREFIX) and not d.name.endswith("_archive")]
        for d in old:
            mp = d / "manifest.json"
            m = json.loads(mp.read_text())
            ch = False
            sp = m.get("results_space")
            if sp and not sp.startswith("archive/"):
                m["results_space"] = f"archive/{a.series}/{sp}"
                ch = True
            outs = m.get("outputs") or []
            new = [o.replace("results/", f"results/archive/{a.series}/", 1)
                   if o.startswith("results/") and not o.startswith(("results/archive/", "results/sup_diag")) else o
                   for o in outs]
            if new != outs:
                m["outputs"], ch = new, True
            if ch:
                log(f"manifest {d.name}: results_space -> {m.get('results_space')}")
                if not a.dry_run:
                    tmp = mp.with_suffix(".tmp")
                    tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1))
                    os.replace(tmp, mp)
                mans += 1
            k = d / ".panel.json"
            mk = json.loads(k.read_text()) if k.exists() else {}
            if not mk.get("archived"):
                note = "；".join(x for x in (mk.get("note"), NOTE.get(a.series, f"{a.series} 已归档")) if x)
                log(f"mark {d.name} archived")
                if not a.dry_run:
                    k.write_text(json.dumps({"archived": True, "note": note, "at": time.time()}, ensure_ascii=False))
                marks += 1
        log(f"2/4. {len(old)} batches of earlier series: {mans} manifests rewritten now, {marks} marked now")
        # 3. run-log symlinks
        fixed = broken = 0
        rs = str(RES) + "/"
        for p in LOGS.rglob("*"):
            if not p.is_symlink() or p.exists():
                continue
            t = os.readlink(p)
            s = t if os.path.isabs(t) else os.path.normpath(str(p.parent / t))
            cand = rs + f"archive/{a.series}/" + s[len(rs):] if s.startswith(rs) and not s.startswith(rs + "archive/") else None
            if cand and os.path.exists(cand):
                log(f"relink {p.relative_to(ROOT)}")
                if not a.dry_run:
                    p.unlink()
                    p.symlink_to(cand if os.path.isabs(t) else os.path.relpath(cand, p.parent))
                fixed += 1
            else:
                broken += 1
                log(f"BROKEN {p.relative_to(ROOT)} -> {t}")
        log(f"3. symlinks: {fixed} re-pointed now, {broken} broken")
        if broken:
            raise RuntimeError(f"{broken} broken log symlinks, see {log_p.relative_to(ROOT)}")
        log("done")


if __name__ == "__main__":
    main()
