"""Build the panel frontend after a frontend change (replaces app/deploy.sh).

    .venv\\Scripts\\python.exe app\\deploy.py            # npm ci (first time) + npm run build
    .venv\\Scripts\\python.exe app\\deploy.py --ci       # always npm ci first (after package-lock.json changed)

The build lands in app/backend/static/, which the backend serves; a backend started with --reload picks it up
without a restart. On a Linux host with the my-code-panel systemd user service, that service is restarted too.
Needs Node.js 18+.
"""
import argparse, shutil, subprocess, sys
from pathlib import Path

FRONTEND = Path(__file__).resolve().parent / "frontend"


def npm(*args):
    # on Windows, prefer npm.cmd: Python 3.12's which("npm") can return the extensionless bash script
    exe = (sys.platform == "win32" and shutil.which("npm.cmd")) or shutil.which("npm")
    if not exe:
        sys.exit("npm not found: install Node.js 18+ (https://nodejs.org/)")
    print(f"$ npm {' '.join(args)}", flush=True)
    subprocess.run([exe, *args], cwd=FRONTEND, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ci", action="store_true", help="run npm ci even if node_modules exists")
    a = ap.parse_args()
    if a.ci or not (FRONTEND / "node_modules").is_dir():
        npm("ci")
    npm("run", "build")
    if sys.platform.startswith("linux") and shutil.which("systemctl"):
        r = subprocess.run(["systemctl", "--user", "restart", "my-code-panel.service"])
        print("restarted my-code-panel.service" if r.returncode == 0 else "my-code-panel.service not restarted (not installed?)")
    print("deployed.")


if __name__ == "__main__":
    main()
