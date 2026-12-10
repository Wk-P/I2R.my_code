#!/usr/bin/env python3
"""Deploy my-code-panel: one subcommand per step of configs/ops/panel_deploy.yaml (run ONLY through bin/exp).

    bin/exp start configs/ops/panel_deploy.yaml

The public panel is the mirror on the lab server (build host: it has Node; this machine has none). The local panel
(systemd user unit, data source of the mirror) runs the same commit and serves the bundle built on the mirror.
Steps, in order (each one fails loudly; exp stops the rest):
    check           local panel repo on the deploy branch; backend/ without uncommitted changes (they would run here
                    but never reach the mirror); other uncommitted files are only listed (the build uses commits);
                    the mirror is reachable
    push            git push the branch (fast-forward only, never forced)
    pull            on the mirror: uncommitted local changes stashed, git pull --ff-only, stash popped again
                    (a conflict fails and keeps the stash); the mirror's HEAD must equal the local HEAD
    build           on the mirror: npm run build in web/ (npm ci first with --ci or when node_modules is missing)
    restart-remote  restart the mirror's panel unit, wait until it answers
    fetch-static    copy the mirror's built bundle (backend/static_v2/) to the local panel
    restart-local   restart the local panel unit, wait until it answers
    verify          both panels serve the same bundle as the local files, both run the deployed commit; a mirror
                    sync unit active since before the pull (it keeps the old code) is reported, not killed
Every setting (host, directories, branch, units, URLs) comes from the config's `deploy` section (--config).
"""
from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

STATE = Path(__file__).resolve().parents[2] / "logs" / "panel_deploy"     # pull time, for verify


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], check: bool = True, **kw) -> subprocess.CompletedProcess:
    say("$ " + " ".join(shlex.quote(c) for c in cmd))
    r = subprocess.run(cmd, text=True, capture_output=True, **kw)
    out = (r.stdout + r.stderr).strip()
    if out:
        print(out, flush=True)
    if check and r.returncode:
        raise SystemExit(f"FAILED (exit {r.returncode}): {' '.join(cmd)}")
    return r


def ssh(a, script: str, check: bool = True) -> subprocess.CompletedProcess:
    return run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", a.host,
                f"set -e; cd {shlex.quote(a.remote_dir)}; {script}"], check=check)


def git(a, *args, check: bool = True) -> subprocess.CompletedProcess:
    return run(["git", "-C", a.panel_dir, *args], check=check)


def local_head(a) -> str:
    return git(a, "rev-parse", "HEAD").stdout.strip()


def remote_head(a) -> str:
    return ssh(a, "git rev-parse HEAD").stdout.strip()


def bundle_of(url: str) -> str | None:
    with urllib.request.urlopen(url.rstrip("/") + "/", timeout=10) as r:
        m = re.search(r"assets/index-[A-Za-z0-9_-]+\.js", r.read().decode("utf-8", "replace"))
    return m.group(0) if m else None


def wait_up(url: str, seconds: int = 60) -> None:
    t0 = time.time()
    while time.time() - t0 < seconds:
        try:
            b = bundle_of(url)
            say(f"{url} answers ({b}) after {time.time() - t0:.1f}s")
            return
        except Exception:  # noqa: BLE001
            time.sleep(1)
    raise SystemExit(f"FAILED: {url} not answering after {seconds}s")


# ── steps ─────────────────────────────────────────────────────────────────────────────────────────────────────
def check(a) -> None:
    br = git(a, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    if br != a.branch:
        raise SystemExit(f"FAILED: {a.panel_dir} is on {br}, deploy branch is {a.branch}")
    dirty = [ln for ln in git(a, "status", "--porcelain").stdout.splitlines() if ln.strip()]
    backend = [ln for ln in dirty if ln[3:].startswith("backend/") and not ln[3:].startswith("backend/static")]
    if backend:
        raise SystemExit("FAILED: uncommitted backend changes (would run locally, never on the mirror):\n  "
                         + "\n  ".join(backend))
    if dirty:
        say("uncommitted, NOT deployed (the mirror builds the commit):\n  " + "\n  ".join(dirty))
    say(f"local {a.branch} at {local_head(a)[:10]}")
    say(f"mirror reachable, at {remote_head(a)[:10]}")


def push(a) -> None:
    git(a, "push", "origin", f"{a.branch}:{a.branch}")


def pull(a) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / "pulled_at").write_text(str(int(time.time())))
    tag = f"panel_deploy {time.strftime('%Y-%m-%d %H:%M:%S')}"
    ssh(a, f"test \"$(git rev-parse --abbrev-ref HEAD)\" = {shlex.quote(a.branch)}; "
           f"stashed=0; if [ -n \"$(git status --porcelain --untracked-files=no)\" ]; then "
           f"git stash push -m {shlex.quote(tag)}; stashed=1; fi; "
           f"git pull --ff-only; "
           f"if [ $stashed = 1 ]; then git stash pop || {{ echo 'stash pop conflict: stash kept, fix on the mirror'; exit 3; }}; fi; "
           f"git log --oneline -1")
    lh, rh = local_head(a), remote_head(a)
    if lh != rh:
        raise SystemExit(f"FAILED: mirror at {rh[:10]}, local at {lh[:10]} (pushed?)")
    say(f"mirror at {rh[:10]} = local")


def build(a) -> None:
    ci = "npm ci; " if a.ci else "[ -d node_modules ] || npm ci; "
    ssh(a, f"cd web; {ci}npm run build 2>&1 | tail -15")


def restart_remote(a) -> None:
    ssh(a, f"systemctl --user restart {shlex.quote(a.remote_unit)}; systemctl --user is-active {shlex.quote(a.remote_unit)}")
    wait_up(a.remote_url)


def fetch_static(a) -> None:
    src = f"{a.host}:{a.remote_dir.rstrip('/')}/backend/static_v2/"
    dst = str(Path(a.panel_dir) / "backend" / "static_v2") + "/"
    run(["rsync", "-a", "--delete", "--itemize-changes", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10", src, dst])


def restart_local(a) -> None:
    run(["systemctl", "--user", "restart", a.local_unit])
    run(["systemctl", "--user", "is-active", a.local_unit])
    wait_up(a.local_url)


def verify(a) -> None:
    idx = (Path(a.panel_dir) / "backend" / "static_v2" / "index.html").read_text(encoding="utf-8")
    m = re.search(r"assets/index-[A-Za-z0-9_-]+\.js", idx)
    want = m.group(0) if m else None
    got = {u: bundle_of(u) for u in (a.local_url, a.remote_url)}
    for u, b in got.items():
        say(f"{u}: {b}")
    bad = [u for u, b in got.items() if b != want]
    lh, rh = local_head(a), remote_head(a)
    say(f"commit: local {lh[:10]}, mirror {rh[:10]}; bundle {want}")
    if bad or lh != rh:
        raise SystemExit(f"FAILED: bundle differs on {bad} or commits differ")
    # a sync unit that started before the pull runs the old code (and keeps looping on pushes): report it
    pulled = int((STATE / "pulled_at").read_text()) if (STATE / "pulled_at").exists() else None
    r = ssh(a, f"systemctl --user show {shlex.quote(a.sync_unit)} -p ActiveState -p ActiveEnterTimestamp --timestamp=unix",
            check=False)
    st = dict(ln.split("=", 1) for ln in r.stdout.splitlines() if "=" in ln)
    t = st.get("ActiveEnterTimestamp", "").lstrip("@")
    if st.get("ActiveState") in ("active", "activating") and pulled and t.isdigit() and int(t) < pulled:
        say(f"WARNING: {a.sync_unit} on {a.host} has run since before the pull (old code); it ends by itself or "
            f"has to be stopped by hand")
    say("deploy verified")


STEPS = {"check": check, "push": push, "pull": pull, "build": build, "restart-remote": restart_remote,
         "fetch-static": fetch_static, "restart-local": restart_local, "verify": verify}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=list(STEPS))
    ap.add_argument("--config", required=True, help="configs/ops/panel_deploy.yaml: its `deploy` section")
    ap.add_argument("--ci", action="store_true", help="build: npm ci first")
    a = ap.parse_args()
    import yaml
    root = Path(__file__).resolve().parents[2]
    d = yaml.safe_load((root / a.config).read_text(encoding="utf-8"))["deploy"]
    for k in ("panel_dir", "branch", "host", "remote_dir", "remote_unit", "sync_unit", "local_unit", "remote_url",
              "local_url"):
        if not d.get(k):
            raise SystemExit(f"FAILED: deploy.{k} missing in {a.config}")
        setattr(a, k, str(d[k]))
    a.ci = a.ci or bool(d.get("npm_ci"))
    a.panel_dir = str(Path(a.panel_dir).expanduser())
    say(f"step {a.step}")
    STEPS[a.step](a)
    say(f"step {a.step} OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
