#!/usr/bin/env python3
"""Wait until another exp batch has finished (logs/<batch>/progress.json status), so a pipeline can queue behind it.

    exp script step: wait_batch.py --batch v81_joint [--poll 60]
                     wait_batch.py --batch v81_ar_ppo_20m --eval test   # a train step of another pipeline (no
                     progress.json of its own): wait for its evaluation stage logs/<batch>/eval/<split>.json

Exit 0 when the batch is finished; exit 1 if it failed or was stopped (the waiting pipeline then fails too).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--batch", required=True)
    ap.add_argument("--poll", type=float, default=60.0)
    ap.add_argument("--eval", default=None, help="wait for this evaluation stage (eval/<split>.json) instead of progress.json")
    a = ap.parse_args()
    p = ROOT / "logs" / a.batch / ("progress.json" if a.eval is None else f"eval/{a.eval}.json")
    last = None
    while True:
        try:
            st = json.loads(p.read_text()).get("status")
        except (OSError, ValueError):
            st = None
        if st != last:
            print(f"{time.strftime('%H:%M:%S')} {a.batch}: {st}", flush=True)
            last = st
        if st == "finished":
            return 0
        if st in ("failed", "stopped"):
            print(f"{a.batch} ended as {st}: not starting the steps queued behind it", flush=True)
            return 1
        time.sleep(a.poll)


if __name__ == "__main__":
    sys.exit(main())
