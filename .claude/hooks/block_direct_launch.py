#!/usr/bin/env python3
"""PreToolUse hook (Bash): experiment work only through bin/exp (docs/data_spec.md §7).

Blocks (exit 2) a command that starts experiment work behind the panel's back:
  (a) setsid / nohup / disown / systemd-run / screen / tmux / a background '&' together with python or .venv;
  (b) a direct run of an experiment script (driver, solvers, evaluation, training, archive), unless --help / --dry-run;
  (c) src/shared/exp.py run (only systemd runs it, via bin/exp start).
Allowed: bin/exp start|stop|status, git, quick foreground checks such as latency_ar_study.py --selftest.
"""
import json
import re
import sys

MSG = "实验只能用 bin/exp start <configs/...yaml> 启动（统一接口，面板可见）；停止用 bin/exp stop <批次>"
SCRIPTS = r"(latency_rl_runs|tune_latency|j_endpoints|j_weights_auto|joint_weights_pipeline|latency_ckpt_eval|archive_series)\.py"
TRAIN = r"(src/paper_rl/train\.py|paper_rl\.train\b)"


def blocked(cmd: str) -> str | None:
    # strip quoted strings' contents? no: commit messages may mention scripts; skip git / bin/exp commands entirely
    segs = re.split(r"\|\||&&|;|\n", cmd)
    for seg in segs:
        s = seg.strip()
        if not s or re.match(r"^(git|bin/exp|\./bin/exp|cat|grep|sed|head|tail|ls|echo|wc|less|vi|nano)\b", s):
            continue
        py = re.search(r"(\bpython[0-9.]*\b|\.venv/)", s)
        if py and re.search(r"(^|\s)(setsid|nohup|disown|systemd-run|screen|tmux)\b", s):
            return "后台启动（setsid / nohup / systemd-run …）"
        if py and re.search(r"(?<![&>|])&(?![&>])\s*$", s):
            return "用 & 放到后台"
        if re.search(r"src/shared/exp\.py\s+run\b", s):
            return "直接运行 exp.py run（只能由 systemd 运行）"
        if py and (re.search(SCRIPTS, s) or re.search(TRAIN, s)) and not re.search(r"--help\b|-h\b|--dry-run\b", s):
            return "直接运行实验脚本"
    # a trailing background '&' anywhere in the whole command with python
    if re.search(r"(\bpython[0-9.]*\b|\.venv/)", cmd) and re.search(r"(?<![&>|])&(?![&>])\s*(\n|$|;)", cmd) \
            and not re.match(r"^\s*(git|bin/exp)\b", cmd):
        return "用 & 放到后台"
    return None


def main() -> int:
    try:
        data = json.load(sys.stdin)
    except Exception:  # noqa: BLE001
        return 0
    if data.get("tool_name") != "Bash":
        return 0
    why = blocked((data.get("tool_input") or {}).get("command") or "")
    if why:
        print(f"已拦截：{why}。{MSG}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
