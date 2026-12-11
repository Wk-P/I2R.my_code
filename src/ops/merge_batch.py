#!/usr/bin/env python3
"""Declare a main-table merge (docs/data_spec.md §2.2): batch --into takes --objectives (and, with --algos, only those
algorithms) from batch --from. Writes the merge entry of logs/<into>/manifest.json; nothing is copied or deleted.

    exp script step: merge_batch.py --into v81_ar_ppo_20m --from v81_ar_mask_plain_20m --objectives ar --algos mask_ppo \
                                    --note "..."
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
from shared.batch_manifest import merge_into  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--into", required=True, help="batch whose main table changes")
    ap.add_argument("--from", dest="source", required=True, help="batch the runs come from")
    ap.add_argument("--objectives", required=True, help="comma list, e.g. ar or ar,joint")
    ap.add_argument("--algos", default=None, help="comma list of run dir names, e.g. mask_ppo; default every algorithm")
    ap.add_argument("--note", default=None)
    a = ap.parse_args()
    algos = a.algos.split(",") if a.algos else None
    p = merge_into(a.into, a.source, a.objectives.split(","), a.note, algos=algos)
    entry = [m for m in json.loads(p.read_text(encoding="utf-8"))["merge"] if m["batch"] == a.source]
    print(f"{p.relative_to(ROOT)}: merge {json.dumps(entry, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
