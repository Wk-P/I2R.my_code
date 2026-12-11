#!/usr/bin/env python3
"""Publish the main-line list (configs/mainline.yaml) as logs/mainline.json, which the panel reads (docs/data_spec.md
§2.4) to show main-line and side-line batches apart. logs/ is what the panel mirror syncs; the yaml is the source.

    exp script step: publish_mainline.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
SRC = ROOT / "configs" / "mainline.yaml"
OUT = ROOT / "logs" / "mainline.json"


def main() -> int:
    m = yaml.safe_load(SRC.read_text(encoding="utf-8"))
    items = m.get("items") or []
    for it in items:
        if not it.get("key") or not it.get("batch"):
            sys.exit(f"{SRC}: every item needs key and batch: {it}")
        if not (ROOT / "logs" / it["batch"] / "manifest.json").is_file():
            print(f"warning: {it['batch']} has no manifest yet", flush=True)
    out = {"schema": 1, "source": str(SRC.relative_to(ROOT)), "doc": m.get("doc"), "published_at": time.time(),
           "pipelines": m.get("pipelines") or [], "items": items}
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(OUT)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(items)} items, pipelines {out['pipelines']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
