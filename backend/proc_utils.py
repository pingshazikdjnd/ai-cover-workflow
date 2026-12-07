from __future__ import annotations

import asyncio
import os
import signal
import subprocess
from typing import Optional

from backend.jobs import LogHub


def kill_pid_tree_sync(pid: Optional[int], timeout: float = 3.0) -> bool:
    """Synchronously terminates a process tree by PID without touching an event loop."""
    if not pid or pid <= 0:
        return False
    try:
        if os.name == "nt":
            res = subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
            )
            return res.returncode == 0
        sig = getattr(signal, "SIGKILL", signal.SIGTERM)
        os.kill(pid, sig)
        return True
    except (ProcessLookupError, OSError, subprocess.SubprocessError):
        return False


async def wait_proc_safe(
    proc: Optional[asyncio.subprocess.Process],
    *,
    hub: Optional[LogHub] = None,
    timeout: float = 5.0,
) -> int:
    """Waits for a subprocess with a bounded timeout, escalating to force-kill if hung."""
    if proc is None:
        return 0
    if proc.returncode is not None:
        return proc.returncode
    try:
        return await asyncio.wait_for(proc.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        if hub is not None:
            hub.log(
                f"子进程 (pid={getattr(proc, 'pid', '?')}) 退出超时 ({timeout:.1f}s)，正在强制终止...",
                level="warn",
            )
        try:
            if proc.returncode is None:
                proc.kill()
        except ProcessLookupError:
            pass
        try:
            return await asyncio.wait_for(proc.wait(), timeout=2.0)
        except Exception:
            return proc.returncode if proc.returncode is not None else -1


async def kill_proc_tree_async(
    proc: Optional[asyncio.subprocess.Process],
    *,
    hub: Optional[LogHub] = None,
    timeout: float = 5.0,
) -> bool:
    """Terminates a subprocess tree without blocking the event loop."""
    if proc is None or proc.returncode is not None:
        return False
    try:
        if os.name == "nt" and getattr(proc, "pid", None):
            res = await asyncio.to_thread(
                subprocess.run,
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
            )
            if res.returncode != 0 and proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            await wait_proc_safe(proc, hub=hub, timeout=timeout)
            return True

        try:
            proc.terminate()
        except ProcessLookupError:
            return False
        try:
            await asyncio.wait_for(proc.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except Exception:
                    pass
        return True
    except asyncio.CancelledError:
        if proc.returncode is None:
            try:
                proc.kill()
            except Exception:
                pass
        raise
    except Exception:
        try:
            if proc.returncode is None:
                proc.kill()
            await wait_proc_safe(proc, hub=hub, timeout=2.0)
            return True
        except Exception:
            return False
