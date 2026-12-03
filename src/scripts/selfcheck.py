"""Environment self-check: is this checkout ready for experiments?

    python src/scripts/selfcheck.py            # quick checks (~10 s)
    python src/scripts/selfcheck.py --train    # plus a 4096-step training run + test-set eval (~1.5 min on GPU)

Checks the Python version, the pinned packages, the GPU, the ILP solver (CBC via PuLP), the tracked data
files and the process helpers. --train runs paper_rl.train end to end into results/selfcheck/ and removes
it afterwards. Exits non-zero if anything required fails; GPU-related problems are warnings on hosts
without an NVIDIA GPU (training then runs on CPU).
"""
import argparse, importlib, os, platform, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
results = []                                     # (status, name, detail); status in OK / WARN / FAIL


def check(name, required=True):
    def deco(fn):
        t = time.time()
        try:
            detail = fn() or ""
            results.append(("OK", name, detail))
        except Exception as e:                   # noqa: BLE001 - every failure is reported, none is fatal here
            results.append(("FAIL" if required else "WARN", name, f"{type(e).__name__}: {e}"))
        print(f"  {results[-1][0]:4s} {name:28s} {results[-1][2]}  ({time.time() - t:.1f}s)", flush=True)
        return fn
    return deco


def pinned():
    pins = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.split(";")[0].strip()
        if line and not line.startswith(("#", "-")) and "==" in line:
            k, v = line.split("==", 1)
            pins[k.strip().lower()] = v.strip()
    return pins


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="store_true", help="also run a short end-to-end training + evaluation")
    ap.add_argument("--device", default=None, help="device for --train (default: cuda if available, else cpu)")
    a = ap.parse_args()
    print(f"selfcheck  {platform.system()} {platform.release()}  python {sys.version.split()[0]}  {sys.executable}", flush=True)
    os.chdir(ROOT)

    @check("python 3.12")
    def _():
        assert sys.version_info[:2] == (3, 12), f"found {sys.version.split()[0]}, the project pins 3.12 (.python-version)"
        return sys.version.split()[0]

    @check("pinned packages")
    def _():
        from importlib.metadata import PackageNotFoundError, version
        bad = []
        for pkg, want in pinned().items():
            if pkg == "uvloop" and sys.platform == "win32":
                continue
            try:
                have = version(pkg)
            except PackageNotFoundError:
                bad.append(f"{pkg} missing")
                continue
            if have != want:
                bad.append(f"{pkg} {have} != {want}")
        assert not bad, "; ".join(bad[:6]) + (" ..." if len(bad) > 6 else "")
        return f"{len(pinned())} pins match"

    @check("project imports")
    def _():
        for m in ("paper_rl.train", "paper_rl.env", "shared.proc", "shared.paths", "stable_baselines3", "sb3_contrib", "fastapi"):
            importlib.import_module(m)
        import paper_rl
        assert Path(paper_rl.__file__).resolve().is_relative_to(ROOT / "src"), \
            f"paper_rl comes from {paper_rl.__file__}, not this checkout (run: pip install -e . --no-deps)"
        return "paper_rl, shared from src/"

    gpu = {"ok": False}

    @check("torch + CUDA", required=False)
    def _():
        import torch
        assert torch.version.cuda, f"torch {torch.__version__} is a CPU build"
        assert torch.cuda.is_available(), f"torch {torch.__version__} (CUDA {torch.version.cuda}) sees no GPU - driver missing?"
        x = torch.randn(512, 512, device="cuda")
        (x @ x).sum().item()
        torch.cuda.synchronize()
        gpu["ok"] = True
        return f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}, {torch.cuda.device_count()} GPU(s)"

    @check("nvidia-smi", required=False)
    def _():
        assert shutil.which("nvidia-smi"), "not on PATH"
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20)
        assert out.returncode == 0, out.stderr.strip() or out.stdout.strip()
        return out.stdout.strip().splitlines()[0]

    @check("ILP solver (CBC)")
    def _():
        from shared.ilp_utils import solve_ilp_max_ar
        r = solve_ilp_max_ar([10.0, 10.0], [3.0, 4.0, 5.0])
        assert r["status"] == "Optimal", r["status"]
        return f"toy instance solved, {r['active_ecus']} ECU(s) active"

    @check("tracked data")
    def _():
        from paper_rl import config as C
        need = [f"data/{C.DATA_VERSION}/{s}.yaml" for s in ("eq", "gt", "lt")]
        need += [f"data/testset_v6.0.4/{s}.json" for s in ("eq", "gt", "lt")]
        missing = [p for p in need if not (ROOT / p).is_file()]
        assert not missing, "missing " + ", ".join(missing)
        pool = [s for s in ("eq", "gt", "lt") if (ROOT / f"results/sup_diag/{s}.json").is_file()]
        return f"DATA_VERSION {C.DATA_VERSION} + test sets" + ("" if pool else "  (no results/sup_diag train pool: --train-pool runs need it copied over)")

    @check("process helpers")
    def _():
        from shared import proc
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], **proc.detached_kwargs())
        try:
            assert proc.alive(p.pid), "child not seen alive"
            proc.kill_tree(p.pid)
            p.wait(timeout=10)
            assert not proc.alive(p.pid), "child survived kill_tree"
        finally:
            if p.poll() is None:
                p.kill()
        return "spawn / alive / kill_tree"

    if a.train:
        device = a.device or ("cuda" if gpu["ok"] else "cpu")

        @check(f"train 4096 steps ({device})")
        def _():
            space = "selfcheck"
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "EXP_ID": "selfcheck", "PAPER_VERSION": "selfcheck",
                   "RESULTS_SPACE": space, "NOTIFY_EMAIL_TO": "", "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0")}
            cmd = [sys.executable, "-u", "-m", "paper_rl.train", "--scen", "eq", "--algo", "mask_ppo", "--net", "graph",
                   "--reward", "ar_pen", "--gamma", "1.0", "--full-episode", "--exit-action", "--steps", "4096",
                   "--seed", "1", "--device", device, "--test-set", "data/testset_v6.0.4/{scen}.json"]
            try:
                out = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
                log = out.stdout + out.stderr
                assert out.returncode == 0, f"rc={out.returncode}\n" + "\n".join(log.splitlines()[-15:])
                assert "CUDA error" not in log, "CUDA error in the training log"
                ev = next((ln.strip() for ln in log.splitlines() if ln.strip().startswith("eval:")), "")
                assert ev, "no eval line in the training log"
                return ev.split("|")[1].strip() if "|" in ev else ev
            finally:
                shutil.rmtree(ROOT / "results" / space, ignore_errors=True)

    fails = [r for r in results if r[0] == "FAIL"]
    warns = [r for r in results if r[0] == "WARN"]
    print(f"\n{len(results) - len(fails) - len(warns)} ok, {len(warns)} warning(s), {len(fails)} failure(s)", flush=True)
    if not a.train and not fails:
        print("next: python src/scripts/selfcheck.py --train   (short end-to-end training run)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
