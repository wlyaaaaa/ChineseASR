"""Windows live captions JSONL backend bridging WASAPI/SenseVoice to WPF overlay."""
from collections import deque
import ctypes
import json
import logging
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")

from .config import project_root
from .dictation_windows import SingleInstanceGuard, _WinApi

PREFS = project_root() / "outputs" / "dictation" / "caption.json"
OVERLAY_EXE = project_root() / "overlay" / "bin" / "ChineseASR.CaptionOverlay.exe"
COPY_WINDOW_SEC = 180.0
POLL_INTERVAL_SEC = 0.06


class History(deque):
    """Recent 3-minute finalized captions stored as (item_id, stamp, text)."""

    def expire(self, now):
        removed = []
        while self and self[0][1] < now - COPY_WINDOW_SEC:
            removed.append(self.popleft())
        return removed

    def copy_text(self, now):
        self.expire(now)
        if not self:
            return "暂无字幕", ""
        return "已复制", "\n".join(text for _, _, text in self)


class CaptionSwitch:
    """Publish and retire the owner and its auto-reset close event together."""

    def __init__(self, api, name=r"Local\ChineseASR.LiveCaption"):
        self.api, self.name = api, name + ".close"
        self.owner = SingleInstanceGuard(api, name)
        self.gate = SingleInstanceGuard(api, name + ".switch")
        self.event = 0

    def toggle(self):
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            if self.gate.acquire():
                try:
                    if self.owner.acquire():
                        self.event = self.api.create_quit_event(self.name)
                        if not self.event:
                            error = ctypes.WinError(ctypes.get_last_error())
                            self.owner.release()
                            raise error
                        return True
                    # An older host may have published only the mutex so far.
                    if self.api.toggle_caption_event(self.name):
                        return False
                finally:
                    self.gate.release()
            time.sleep(.01)
        raise TimeoutError("实时字幕开关未就绪")

    def close_requested(self):
        """Return True if a peer toggle signaled quit, while KEEPING the owner mutex held."""
        if not self.event:
            return False
        if not self.gate.acquire():
            return False
        try:
            return bool(self.api.event_is_signaled(self.event))
        finally:
            self.gate.release()

    def close(self, *, if_requested=False):
        if not self.event:
            return False
        # Never block the bridge loop. A concurrent press finishes before the next poll.
        deadline = time.monotonic() + 1
        while not self.gate.acquire():
            if if_requested:
                return False
            if time.monotonic() >= deadline:
                raise TimeoutError("实时字幕开关未就绪")
            time.sleep(.01)
        try:
            if if_requested and not self.api.event_is_signaled(self.event):
                return False
            self.api.close_handle(self.event)
            self.event = 0
            self.owner.release()
            return True
        finally:
            self.gate.release()


class CaptionBridge:
    """Owns CaptionSwitch + Session and speaks UTF-8 JSONL to ChineseASR.CaptionOverlay.exe."""

    def __init__(
        self,
        switch,
        session,
        *,
        overlay_exe: Path | None = None,
        prefs_path: Path | None = None,
        extra_args: list[str] | None = None,
        send_fn=None,
        poll_interval: float = POLL_INTERVAL_SEC,
    ):
        self.switch = switch
        self.session = session
        self.overlay_exe = Path(overlay_exe) if overlay_exe is not None else OVERLAY_EXE
        self.prefs_path = Path(prefs_path) if prefs_path is not None else PREFS
        self.extra_args = list(extra_args or [])
        self._send_fn = send_fn
        self.poll_interval = poll_interval

        self.history = History()
        self.running = True
        self.skip_notice = ""
        self.skip_seen = 0
        self.skip_start = 0
        self.skip_until = 0.0
        self._next_id = 1
        self._id_to_stamp: dict[int, float] = {}
        self._stamp_to_id: dict[float, int] = {}
        self._last_state: dict | None = None
        self._process: subprocess.Popen | None = None
        self._cmd_queue: queue.Queue = queue.Queue()
        self._closed = False

    def _emit(self, payload: dict) -> bool:
        if self._send_fn is not None:
            self._send_fn(payload)
            return True
        proc = self._process
        if proc is None or proc.stdin is None:
            return False
        try:
            proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            return True
        except (BrokenPipeError, OSError, ValueError):
            return False

    def drain_results(self):
        while self.session.results:
            stamp, line = self.session.results.popleft()
            text = " ".join(line.splitlines()).strip()
            if not text:
                continue
            item_id = self._next_id
            self._next_id += 1
            self.history.append((item_id, stamp, text))
            self._id_to_stamp[item_id] = stamp
            self._stamp_to_id[stamp] = item_id

    def _prune_expired(self, now: float):
        removed = self.history.expire(now)
        for item_id, stamp, _ in removed:
            self._id_to_stamp.pop(item_id, None)
            self._stamp_to_id.pop(stamp, None)
        return len(removed)

    def update_skip_notice(self, now: float):
        samples = self.session.skipped_samples
        if samples != self.skip_seen:
            if not self.skip_notice:
                self.skip_start = self.skip_seen
            self.skip_seen = samples
            seconds = (samples - self.skip_start) / self.session.settings.sample_rate
            self.skip_notice = f"已跳过约{seconds:.1f}秒语音"
            self.skip_until = now + 8
        elif self.skip_notice:
            if self.session.loading_since is not None:
                self.skip_until = now + 8
            elif now >= self.skip_until:
                self.skip_notice = ""

    def build_state_payload(self, now: float, replay_sec: int | None) -> dict:
        preview = self.session.preview if self.running else ""
        status = "已暂停"
        if self.running:
            status = self.session.audio_status or self.session.model_status or ""
            loading = self.session.loading_since
            if loading is not None and not status:
                status = f"正在加载字幕模型… {int(max(0.0, now - loading))} 秒"
            if not self.history and not preview and not status:
                status = "等待电脑播放声音…"

        items = [
            {
                "id": item_id,
                "text": text,
                "replayable": bool(self.session.available(stamp)),
            }
            for item_id, stamp, text in self.history
        ]

        replaying_id = None
        if replay_sec is not None and self.session.playing is not None:
            replaying_id = self._stamp_to_id.get(self.session.playing)

        return {
            "type": "state",
            "running": self.running,
            "status": status,
            "skip_notice": self.skip_notice,
            "draft": preview,
            "items": items,
            "replaying_id": replaying_id,
            "replay_sec": int(replay_sec) if replay_sec is not None else 0,
        }

    def push_state(self, now: float | None = None, *, force: bool = False) -> dict:
        now = time.monotonic() if now is None else now
        self.update_skip_notice(now)
        if self.running:
            self.drain_results()
        self._prune_expired(now)
        replay_sec = self.session.poll_replay()
        payload = self.build_state_payload(now, replay_sec)
        if force or payload != self._last_state:
            self._last_state = payload
            self._emit(payload)
        return payload

    def handle_command(self, message: dict, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        cmd = str(message.get("cmd") or "").strip().lower()
        if not cmd:
            return True

        if cmd == "ready":
            self.push_state(now, force=True)
            return True

        if cmd == "pause":
            if self.running:
                self.session.pause()
                self.drain_results()
                self._prune_expired(now)
                self.running = False
                self.push_state(now, force=True)
            return True

        if cmd == "resume":
            if not self.running:
                self.session.start()
                self.running = True
                self.push_state(now, force=True)
            return True

        if cmd == "replay":
            item_id = message.get("id")
            if isinstance(item_id, int) and item_id in self._id_to_stamp:
                self.session.replay(self._id_to_stamp[item_id])
                self.push_state(now, force=True)
            return True

        if cmd == "stop_replay":
            self.session.stop_replay()
            self.push_state(now, force=True)
            return True

        if cmd == "copy_3min":
            if self.running:
                self.drain_results()
            notice, text = self.history.copy_text(now)
            # Keep id maps in sync after expire inside copy_text.
            live_ids = {item_id for item_id, _, _ in self.history}
            self._id_to_stamp = {k: v for k, v in self._id_to_stamp.items() if k in live_ids}
            self._stamp_to_id = {v: k for k, v in self._id_to_stamp.items()}
            self._emit({"type": "copy_result", "notice": notice, "text": text})
            return True

        if cmd == "close":
            return False

        return True

    def _spawn_overlay(self) -> subprocess.Popen:
        if not self.overlay_exe.is_file():
            raise FileNotFoundError(
                f"未找到实时字幕窗口程序 {self.overlay_exe}，请先运行 scripts/build-caption-overlay.ps1"
            )
        self.prefs_path.parent.mkdir(parents=True, exist_ok=True)
        args = [str(self.overlay_exe), "--prefs", str(self.prefs_path), *self.extra_args]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creationflags,
        )

    def _read_stdout_loop(self, stream):
        try:
            for raw in stream:
                line = raw.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except ValueError:
                    continue
                if isinstance(data, dict):
                    self._cmd_queue.put(data)
        except (OSError, ValueError):
            pass
        finally:
            self._cmd_queue.put(None)

    def run(self, process: subprocess.Popen | None = None):
        try:
            if self.switch.close_requested():
                return
            self._process = process if process is not None else self._spawn_overlay()
            reader = threading.Thread(
                target=self._read_stdout_loop,
                args=(self._process.stdout,),
                name="caption-overlay-stdout",
                daemon=True,
            )
            reader.start()

            self.push_state(force=True)
            keep_running = True
            while keep_running:
                if self.switch.close_requested():
                    self._emit({"type": "quit"})
                    break

                try:
                    msg = self._cmd_queue.get(timeout=self.poll_interval)
                except queue.Empty:
                    msg = ...

                if msg is None:
                    break
                if msg is not ...:
                    keep_running = self.handle_command(msg)
                    if not keep_running:
                        break
                    # Drain any burst of queued commands immediately.
                    while True:
                        try:
                            nxt = self._cmd_queue.get_nowait()
                        except queue.Empty:
                            break
                        if nxt is None:
                            keep_running = False
                            break
                        if not self.handle_command(nxt):
                            keep_running = False
                            break
                    if not keep_running:
                        break

                if self._process.poll() is not None:
                    break

                self.push_state()
        finally:
            self.close()

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.session.close()
            proc = self._process
            if proc is not None:
                try:
                    if proc.stdin is not None and not proc.stdin.closed:
                        try:
                            proc.stdin.write(json.dumps({"type": "quit"}) + "\n")
                            proc.stdin.flush()
                        except (BrokenPipeError, OSError, ValueError):
                            pass
                        proc.stdin.close()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                try:
                    if proc.stdout is not None and not proc.stdout.closed:
                        proc.stdout.close()
                except OSError:
                    pass
        finally:
            # Release Local\ChineseASR.LiveCaption mutex ONLY AFTER session and overlay exit,
            # eliminating the rapid toggle-off -> reopen race on caption.json and audio handles.
            self.switch.close()


def main():
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    api = _WinApi()
    switch = CaptionSwitch(api)
    if not switch.toggle():
        return
    try:
        from .caption_audio import Session
        if switch.close_requested():
            return
        session = Session()
        session.start()  # Load CPU SenseVoice and open WASAPI while WPF overlay starts.
        try:
            CaptionBridge(switch, session).run()
        finally:
            if not session.quit.is_set():
                session.close()
    except Exception:
        logging.exception("Live caption bridge failed")
    finally:
        switch.close()


if __name__ == "__main__":
    main()
