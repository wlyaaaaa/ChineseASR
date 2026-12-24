from __future__ import annotations

import os
import signal
import subprocess
import time
from typing import Any


def managed_popen_kwargs() -> dict[str, Any]:
    if os.name == "nt":
        return {
            "creationflags": (
                subprocess.CREATE_NEW_PROCESS_GROUP
                | subprocess.CREATE_NO_WINDOW
            )
        }
    return {"start_new_session": True}


def terminate_process_tree(process: subprocess.Popen, wait_sec: float = 5.0) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(1.0, wait_sec),
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return

    try:
        process.wait(timeout=wait_sec)
        return
    except (AttributeError, subprocess.TimeoutExpired):
        pass

    if os.name != "nt":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
    else:
        try:
            process.kill()
        except OSError:
            return
    try:
        process.wait(timeout=wait_sec)
    except (AttributeError, subprocess.TimeoutExpired):
        return


def watch_process_exit(pid: int, on_exit):
    """Watch one supervisor identity without depending on Python signal delivery.

    A Windows process handle remains bound to the original process even if its
    PID is reused. The daemon owns and closes that handle. On POSIX this helper
    is used only for a direct parent, whose reparenting proves the original exit.
    """
    import threading
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0 or pid == os.getpid():
        raise ValueError("Invalid supervisor process id")
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE only.
        if not handle:
            raise OSError(ctypes.get_last_error(), "Cannot monitor the ASR supervisor")
        def wait():
            try:
                result = kernel.WaitForSingleObject(handle, 0xFFFFFFFF)
                if result == 0:
                    on_exit()
                else:
                    # A broken watchdog cannot authorize unowned GPU work.
                    on_exit()
            finally:
                kernel.CloseHandle(handle)
    else:
        if os.getppid() != pid:
            raise ValueError("The supplied process is not the direct supervisor")
        def wait():
            while os.getppid() == pid:
                time.sleep(0.2)
            on_exit()
    thread = threading.Thread(target=wait, name="asr-supervisor-lifetime", daemon=True)
    thread.start()
    return thread
