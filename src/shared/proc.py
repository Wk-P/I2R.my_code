"""Cross-platform process and host helpers (Linux and Windows), built on psutil.

Replaces the direct /proc, ps, pgrep, os.killpg / SIGSTOP and os.wait4 uses of the campaign driver, the queue
runner and the panel, so the same code runs on the old Linux server, WSL and native Windows.

Windows note: a venv's Scripts\\python.exe is only a launcher -- it starts the base interpreter as a child with the
same arguments and kills it when it is killed itself. A "run" is therefore a small process tree; everything here
that measures or controls a run works on the whole tree (cpu_seconds, mem_mb, kill_tree, suspend_tree), and
list_procs() / find() report the worker and hide its launcher.
"""
from __future__ import annotations

import os
import platform
import re
import signal
import subprocess
import time
from pathlib import Path

import psutil

IS_WIN = os.name == "nt"


# ── launching ──────────────────────────────────────────────────────────────────
def venv_python(root: Path, venv: str = ".venv") -> str:
    """Interpreter of a venv under `root` (bin/python on Linux, Scripts\\python.exe on Windows)."""
    d = Path(root) / venv
    return str(d / "Scripts" / "python.exe") if IS_WIN else str(d / "bin" / "python")


def detached_kwargs() -> dict:
    """subprocess.Popen kwargs that put the child in its own process group / session, so a Ctrl+C or hang-up of
    the launching terminal does not reach it (start_new_session on Linux, CREATE_NEW_PROCESS_GROUP on Windows)."""
    if IS_WIN:
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def norm(cmdline: list[str]) -> str:
    """A command line as one string with forward slashes, so the same substring checks
    ("src/scripts/run_", "paper_rl.train") work on both systems."""
    return " ".join(cmdline).replace("\\", "/")


# ── one process ──────────────────────────────────────────────────────────────
def _p(pid) -> psutil.Process | None:
    try:
        return psutil.Process(int(pid))
    except (psutil.Error, TypeError, ValueError):
        return None


def alive(pid) -> bool:
    """The process exists and is not a zombie."""
    p = _p(pid) if pid else None
    try:
        return bool(p) and p.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def cmdline(pid) -> list[str]:
    p = _p(pid)
    try:
        return p.cmdline() if p else []
    except psutil.Error:
        return []


def cmd(pid) -> str:
    """Normalised command line ("" if gone or not readable)."""
    return norm(cmdline(pid))


def cwd(pid) -> str | None:
    p = _p(pid)
    try:
        return p.cwd() if p else None
    except psutil.Error:
        return None


def environ(pid) -> dict:
    p = _p(pid)
    try:
        return dict(p.environ()) if p else {}
    except psutil.Error:
        return {}


_STATE = {psutil.STATUS_RUNNING: "R", psutil.STATUS_SLEEPING: "S", psutil.STATUS_DISK_SLEEP: "D",
          psutil.STATUS_STOPPED: "T", psutil.STATUS_ZOMBIE: "Z", psutil.STATUS_IDLE: "I"}


def state(pid) -> str | None:
    """One-letter state like ps (R, S, D, T = stopped / suspended, Z); a run counts as stopped when its worker is."""
    procs = tree(pid)
    if not procs:
        return None
    try:
        letters = [_STATE.get(p.status(), "?") for p in procs]
    except psutil.Error:
        return None
    return "T" if "T" in letters[1:] else letters[0]


# ── a run = a process and its descendants ─────────────────────────────────────
def tree(pid) -> list[psutil.Process]:
    p = _p(pid)
    if not p:
        return []
    try:
        return [p, *p.children(recursive=True)]
    except psutil.Error:
        return [p]


def kill_tree(pid) -> None:
    """Hard-kill a process and everything it started (SIGKILL / TerminateProcess)."""
    for p in reversed(tree(pid)):
        try:
            p.kill()
        except psutil.Error:
            pass


# Native Windows: TerminateProcess on a run with CUDA work in flight can raise NVIDIA driver errors (nvlddmkm events
# 13 "FECS exception" / 153 recovery) that sometimes take down the other runs on the same GPU ("illegal memory
# access", "unspecified launch failure"; seen in the win2 / win4 smoke batches, never under WSL2 or Linux). So a run
# is first asked to exit by itself: paper_rl.train catches CTRL_BREAK, waits for the GPU and exits.
STOP_GRACE = 20.0          # seconds a run gets to exit by itself before it is hard-killed


def request_stop(pid) -> bool:
    """Ask a run to exit by itself. Windows only: CTRL_BREAK_EVENT to the run's process group, after resuming it if it
    is suspended so that it can react. The run must lead its own process group (started with detached_kwargs())
    and share this process's console. False where that is not possible (Linux, no console, run gone): the caller
    then kills it outright."""
    if not IS_WIN or not alive(pid):
        return False
    if state(pid) == "T":
        for p in tree(pid):
            try:
                p.resume()
            except psutil.Error:
                pass
    try:
        os.kill(int(pid), signal.CTRL_BREAK_EVENT)
    except OSError:
        return False
    return True


def stop_tree(pids, grace: float = STOP_GRACE) -> None:
    """Stop runs and wait for them: request_stop() each, give them `grace` seconds together, hard-kill the rest."""
    pids = [p for p in pids if p]
    asked = [p for p in pids if request_stop(p)]
    deadline = time.time() + grace
    while asked and time.time() < deadline and any(alive(p) for p in asked):
        time.sleep(0.5)
    for p in pids:
        kill_tree(p)               # no-op for a run that is gone


def suspend_tree(pid) -> None:
    """Freeze a process and its descendants (SIGSTOP on Linux, thread suspension on Windows)."""
    for p in tree(pid):
        try:
            p.suspend()
        except psutil.Error:
            pass


def cpu_seconds(pid) -> float | None:
    """user + system CPU seconds of the whole tree, None once the process is gone."""
    procs = tree(pid)
    if not procs:
        return None
    tot = 0.0
    for p in procs:
        try:
            t = p.cpu_times()
            tot += t.user + t.system
        except psutil.Error:
            pass
    return tot


def _peak_mb(p: psutil.Process) -> float:
    if IS_WIN:
        return p.memory_info().peak_wset / 2**20
    try:                                             # Linux: VmHWM (lifetime peak RSS)
        for ln in Path(f"/proc/{p.pid}/status").read_text().splitlines():
            if ln.startswith("VmHWM:"):
                return int(ln.split()[1]) / 1024
    except (OSError, ValueError):
        pass
    return p.memory_info().rss / 2**20


def mem_mb(pid) -> tuple[float | None, float | None]:
    """(current RSS, lifetime peak RSS) of the whole tree in MB; (None, None) once it is gone."""
    procs = tree(pid)
    if not procs:
        return None, None
    rss = peak = 0.0
    for p in procs:
        try:
            rss += p.memory_info().rss / 2**20
            peak += _peak_mb(p)
        except psutil.Error:
            pass
    return rss, peak


def stdout_log(pid, under: Path | None = None) -> str | None:
    """The regular file a process's stdout goes to. Linux: /proc/<pid>/fd/1. Windows has no fd table to read, so
    take the newest open *.log of the tree (under `under` if given) -- the launchers redirect stdout to one."""
    if not IS_WIN:
        try:
            target = os.readlink(f"/proc/{pid}/fd/1")
        except OSError:
            return None
        return target if target.startswith("/") and Path(target).is_file() else None
    best = None
    for p in tree(pid):
        try:
            files = p.open_files()
        except psutil.Error:
            continue
        for f in files:
            fp = Path(f.path)
            if fp.suffix != ".log" or (under and not str(fp).lower().startswith(str(under).lower())):
                continue
            try:
                m = fp.stat().st_mtime
            except OSError:
                continue
            if best is None or m > best[0]:
                best = (m, str(fp))
    return best[1] if best else None


# ── the process table ────────────────────────────────────────────────────────
_CIM = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-CimInstance Win32_Process | "
        "Where-Object { $_.CommandLine } | Select-Object ProcessId,ParentProcessId,CommandLine,"
        "@{n='Created';e={([DateTimeOffset]$_.CreationDate).ToUnixTimeMilliseconds()}},UserModeTime,KernelModeTime | "
        "ConvertTo-Json -Compress")


def _split_win(cmdline: str) -> list[str]:
    """argv of a Windows command line, split the way the C runtime does (CommandLineToArgvW)."""
    import ctypes
    from ctypes import wintypes
    f = ctypes.windll.shell32.CommandLineToArgvW
    f.argtypes, f.restype = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int)], ctypes.POINTER(wintypes.LPWSTR)
    n = ctypes.c_int()
    p = f(cmdline, ctypes.byref(n))
    if not p:
        return cmdline.split()
    try:
        return [p[i] for i in range(n.value)]
    finally:
        ctypes.windll.kernel32.LocalFree(p)


def _win_rows() -> list[dict] | None:
    """The whole Windows process table from one CIM query (~1 s). psutil needs a separate system call per process
    and attribute, which takes tens of seconds while training saturates the CPU. None if PowerShell fails."""
    import json
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _CIM], capture_output=True,
                             timeout=60, creationflags=subprocess.CREATE_NO_WINDOW).stdout.decode("utf-8", "replace")
        data = json.loads(out or "[]")
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    now, rows = time.time(), []
    for d in [data] if isinstance(data, dict) else data:
        argv = _split_win(d["CommandLine"])
        el = max(0.0, now - (d.get("Created") or now * 1000) / 1000)
        busy = ((d.get("UserModeTime") or 0) + (d.get("KernelModeTime") or 0)) / 1e7          # 100 ns units
        rows.append({"pid": d["ProcessId"], "ppid": d["ParentProcessId"], "argv": argv, "cmd": norm(argv),
                     "elapsed": int(el), "pcpu": round(100.0 * busy / el, 1) if el > 0 else 0.0, "core": None,
                     "stopped": None})                   # not in Win32_Process: ask state() for the few rows that matter
    return rows


def _psutil_rows() -> list[dict]:
    now, rows = time.time(), []
    for p in psutil.process_iter(["pid", "ppid", "cmdline", "create_time", "cpu_times", "status"]):
        i = p.info
        argv = i.get("cmdline") or []
        if not argv:
            continue
        el = max(0.0, now - (i.get("create_time") or now))
        ct = i.get("cpu_times")
        busy = (ct.user + ct.system) if ct else 0.0
        core = None
        if not IS_WIN:
            try:
                core = p.cpu_num()
            except (psutil.Error, AttributeError):
                core = None
        rows.append({"pid": i["pid"], "ppid": i.get("ppid"), "argv": argv, "cmd": norm(argv),
                     "elapsed": int(el), "pcpu": round(100.0 * busy / el, 1) if el > 0 else 0.0, "core": core,
                     "stopped": i.get("status") == psutil.STATUS_STOPPED})
    return rows


def list_procs() -> list[dict]:
    """Every process with a command line, as {pid, ppid, cmd (normalised), argv, elapsed (s), pcpu (lifetime
    average %, like ps), core (None on Windows), stopped (None on Windows: use state())}. A Windows venv launcher
    whose child runs the same arguments is folded into that child."""
    raw = (_win_rows() if IS_WIN else None) or _psutil_rows()
    rows = {r["pid"]: r for r in raw}
    launchers = {r["ppid"] for r in rows.values()
                 if r["ppid"] in rows and rows[r["ppid"]]["argv"][1:] == r["argv"][1:]}
    for pid in launchers:          # the worker keeps the launcher's start time and its venv interpreter path
        child = next(r for r in rows.values() if r["ppid"] == pid and r["argv"][1:] == rows[pid]["argv"][1:])
        child["elapsed"] = max(child["elapsed"], rows[pid]["elapsed"])
        child["argv"], child["cmd"], child["launcher"] = rows[pid]["argv"], rows[pid]["cmd"], pid
    return [r for pid, r in rows.items() if pid not in launchers]


def find(pattern: str, exclude: tuple[int, ...] = ()) -> list[dict]:
    """Processes whose normalised command line matches the regex `pattern` (this process and `exclude` skipped)."""
    rx, skip = re.compile(pattern), {os.getpid(), *exclude}
    return [r for r in list_procs() if r["pid"] not in skip and r.get("launcher") not in skip and rx.search(r["cmd"])]


# ── the host ─────────────────────────────────────────────────────────────────
def hostname() -> str:
    return platform.node()


def kernel() -> str:
    return f"Windows {platform.version()}" if IS_WIN else platform.release()


def loadavg() -> tuple[float, float, float] | tuple[None, None, None]:
    """Load average; on Windows psutil emulates it (it reads 0 for the first few seconds after the first call)."""
    try:
        return psutil.getloadavg()
    except (OSError, AttributeError):
        return None, None, None


def cpu_model() -> str | None:
    if IS_WIN:
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            return platform.processor() or None
    try:
        for ln in Path("/proc/cpuinfo").read_text().splitlines():
            if ln.startswith("model name"):
                return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def cpu_freq_mhz() -> tuple[int | None, int | None]:
    """(current mean, max) in MHz. On Windows the "current" value is a coarse estimate; max is the rated clock."""
    try:
        f = psutil.cpu_freq()
    except (OSError, NotImplementedError, AttributeError):
        f = None
    if not f:
        return None, None
    return (round(f.current) if f.current else None), (round(f.max) if f.max else None)


def memory() -> dict:
    """Bytes: total, available, cached (Linux page cache; None on Windows), swap_total, swap_free."""
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    cached = sum(getattr(vm, k, 0) or 0 for k in ("cached", "buffers")) or None
    return {"total": vm.total, "available": vm.available, "cached": cached, "swap_total": sw.total, "swap_free": sw.free}


def uptime_seconds() -> float:
    return time.time() - psutil.boot_time()
