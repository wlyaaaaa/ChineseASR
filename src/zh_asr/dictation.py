"""Local desktop dictation; no file-job queue, cloud upload or transcript archive."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field, replace
import json
import logging
from logging.handlers import RotatingFileHandler
from math import gcd, isfinite
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Literal

if __name__ == "__main__" and sys.platform == "win32":
    # The desktop path handles one audio stream. Avoid starting a desktop-wide
    # OpenBLAS thread pool in both the host and its model child on Windows.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from .config import get_engine_spec, load_model_config, project_root
from .dictation_vad import VoiceActivityDetector, contains_speech
from .dictation_windows import InsertionResult
from .gpu_broker import GpuBrokerConflict, GpuBrokerLease
from .dictation_worker import ProcessDictationEngine, DictationWorkerFailure

LOG = logging.getLogger("zh_asr.dictation")
HOTKEY_LABEL = "Win+H / Ctrl+Win+H"
_MICROPHONE_OPEN_TIMEOUT_SEC = 8.0


@dataclass(frozen=True)
class DictationSettings:
    engine: str = "qwen3-asr-1.7b"
    sample_rate: int = 16000
    silence_ms: int = 600
    min_speech_ms: int = 240
    max_chunk_sec: float = 20
    input_device: str | int | None = None
    hotwords: str = ""
    panel_monitor_ids: list[str] | None = None
    idle_unload_seconds: float = 1200
    language: str | None = None

    def with_preferences(self) -> "DictationSettings":
        try:
            value = json.loads(preferences_path().read_text(encoding="utf-8"))
            selected = value["input_device"]
            if selected is None or isinstance(selected, str):
                return replace(self, input_device=selected)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return self

    @classmethod
    def load(cls, path: Path | None = None) -> "DictationSettings":
        import yaml
        source = path or project_root() / "configs" / "dictation.yaml"
        settings = cls(**(yaml.safe_load(source.read_text(encoding="utf-8")) or {}))
        if settings.sample_rate != 16000:
            raise ValueError("Dictation requires 16 kHz audio.")
        if not 200 <= settings.silence_ms <= 2000:
            raise ValueError("silence_ms must be between 200 and 2000.")
        if not 60 <= settings.min_speech_ms <= 1000:
            raise ValueError("min_speech_ms must be between 60 and 1000.")
        if not 3 <= settings.max_chunk_sec <= 30:
            raise ValueError("max_chunk_sec must be between 3 and 30.")
        idle = settings.idle_unload_seconds
        if (type(idle) not in (float, int) or not isfinite(idle)
                or not 0 < idle <= threading.TIMEOUT_MAX):
            raise ValueError("idle_unload_seconds must be a positive timer interval.")
        if settings.panel_monitor_ids is not None:
            if (not isinstance(settings.panel_monitor_ids, list)
                    or not settings.panel_monitor_ids
                    or any(not isinstance(value, str) or not value.strip()
                           for value in settings.panel_monitor_ids)):
                raise ValueError("panel_monitor_ids must be null or a non-empty list of monitor hardware IDs.")
        return settings


def resample_audio(audio: np.ndarray, source_sample_rate: int, target_sample_rate: int) -> np.ndarray:
    """Convert one in-memory phrase to the model's required sample rate."""

    source = int(source_sample_rate)
    target = int(target_sample_rate)
    if source <= 0 or target <= 0:
        raise ValueError("Audio sample rates must be positive.")
    values = np.asarray(audio, dtype=np.float32).reshape(-1)
    if source == target:
        return values.copy()
    divisor = gcd(source, target)
    from scipy.signal import resample_poly
    return np.asarray(
        resample_poly(values, target // divisor, source // divisor),
        dtype=np.float32,
    )


def preferences_path() -> Path:
    return project_root() / "outputs" / "dictation" / "preferences.json"


def save_microphone_preference(value: str | None) -> None:
    path = preferences_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps({"input_device": value}, ensure_ascii=False), encoding="utf-8")
    pending.replace(path)


class PauseSegmenter:
    """Keep short pre-roll and end a phrase at pauses, with a bounded long phrase.

    VAD selects phrase boundaries; every sample inside a phrase is retained,
    including pre-roll, unvoiced consonants and quiet word endings.
    """

    def __init__(self, settings: DictationSettings, detector=None, sample_rate: int | None = None):
        self.settings = settings
        self.sample_rate = int(sample_rate or settings.sample_rate)
        self.detector = detector or VoiceActivityDetector(self.sample_rate)
        self.pre_roll: deque[np.ndarray] = deque(maxlen=10)  # 200 ms at 20 ms/block
        self.blocks: list[np.ndarray] = []
        self.speech_flags: list[bool] = []
        self.voiced_samples = 0
        self.silent_samples = 0
        self.samples = 0

    def feed(self, samples: np.ndarray) -> list[np.ndarray]:
        samples = np.asarray(samples, dtype=np.float32).reshape(-1).copy()
        if not samples.size:
            return []
        active = self.detector.is_speech(samples)
        if not self.blocks and not active:
            self.pre_roll.append(samples)
            return []
        if not self.blocks:
            self.blocks.extend(self.pre_roll)
            self.speech_flags.extend(False for _ in self.pre_roll)
            self.samples = sum(len(block) for block in self.blocks)
            self.pre_roll.clear()
        self.blocks.append(samples)
        self.speech_flags.append(active)
        self.samples += len(samples)
        self.voiced_samples += len(samples) if active else 0
        self.silent_samples = 0 if active else self.silent_samples + len(samples)
        sr = self.sample_rate
        if self.silent_samples >= sr * self.settings.silence_ms / 1000:
            result = self.flush()
            return [result] if result is not None else []
        if self.samples >= sr * self.settings.max_chunk_sec:
            # Prefer the quietest 20 ms near the limit over cutting through a
            # syllable exactly at the clock boundary. Keep every following sample.
            first = max(1, len(self.blocks) - 50)
            cut = min(range(first, len(self.blocks)),
                      key=lambda i: float(np.mean(self.blocks[i] ** 2))) + 1
            head, tail = self.blocks[:cut], self.blocks[cut:]
            head_voiced = sum(len(block) for block, voiced in
                              zip(head, self.speech_flags[:cut], strict=False) if voiced)
            self.blocks = tail
            self.speech_flags = self.speech_flags[cut:]
            self.samples = sum(len(block) for block in tail)
            self.voiced_samples = sum(len(block) for block, voiced in
                                      zip(tail, self.speech_flags, strict=False) if voiced)
            self.silent_samples = 0
            return ([np.concatenate(head)] if head_voiced >=
                    sr * self.settings.min_speech_ms / 1000 else [])
        return []

    def flush(self) -> np.ndarray | None:
        result = None
        if (self.blocks and self.voiced_samples >=
                self.sample_rate * self.settings.min_speech_ms / 1000):
            result = np.concatenate(self.blocks)
        self.blocks.clear()
        self.speech_flags.clear()
        self.pre_roll.clear()
        self.voiced_samples = self.silent_samples = self.samples = 0
        return result


class DesktopEngine:
    """Keep weights in RAM; hold the shared GPU lease only during a session.

    Parking on CPU avoids both repeated disk/model initialization and an idle
    tray app monopolizing the GPU used by other local tools.
    """

    caption = False

    def __init__(self, settings: DictationSettings):
        self.settings = settings
        self.wrapper = None
        self.lease: GpuBrokerLease | None = None

    def activate(self) -> None:
        self.load()
        if self.lease is not None:
            self.lease.raise_if_lost()
            return
        lease = GpuBrokerLease("chineseasr", caption=self.caption)
        lease.__enter__()
        self.lease = lease
        try:
            from .adapters.qwen_asr import qwen_load_stage
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA GPU is unavailable.")
            with qwen_load_stage("move_to_gpu"):
                self.network.to("cuda:0")
        except BaseException:
            self.park()
            raise

    def dispose(self) -> None:
        """Quit directly, without copying GPU weights back to RAM first."""
        lease, self.lease = self.lease, None
        had_model = self.wrapper is not None
        self.wrapper = None
        try:
            if had_model:
                import torch
                # CPU-resident weights need no full-heap GC before process exit.
                # A live GPU lease does: free any cycles before admitting another job.
                if lease is not None:
                    import gc
                    gc.collect()
                if torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
        finally:
            if lease is not None:
                lease.__exit__(None, None, None)

    def park(self) -> None:
        lease, self.lease = self.lease, None
        if lease is None:
            return
        try:
            import torch
            if self.wrapper is not None:
                try:
                    self.network.to("cpu")
                except Exception:
                    # A failed transfer must not leave GPU weights behind a released lease.
                    self.wrapper = None
                    import gc
                    gc.collect()
                    raise
            torch.cuda.empty_cache()
        finally:
            lease.__exit__(None, None, None)


class QwenDictationEngine(DesktopEngine):
    @property
    def network(self):
        return self.wrapper.model.model

    def load(self, *, desktop=False) -> None:
        if self.wrapper is not None:
            return
        from .adapters import get_adapter
        from .pipeline import prepare_model_env
        config = load_model_config()
        spec = get_engine_spec(self.settings.engine, config)
        if spec.adapter != "qwen-asr":
            raise ValueError("The desktop adapter currently supports qwen-asr engines.")
        options = dict(spec.options or {})
        options.update(context=self.settings.hotwords,
                       max_inference_batch_size=1, max_new_tokens=384)
        if desktop and os.name == "nt":
            options["_weight_cache"] = project_root() / "outputs" / "dictation"
        spec = replace(spec, options=options, language=self.settings.language or spec.language)
        self.wrapper = get_adapter(spec.adapter).build_model(
            spec, "cpu", prepare_model_env(), config.model_aliases)
        self.wrapper.model.model.eval()

    def transcribe(self, audio: np.ndarray) -> str:
        if not contains_speech(audio, self.settings.sample_rate, self.settings.min_speech_ms):
            LOG.info("dictation chunk skipped: no sustained speech detected")
            return ""
        return self._infer(audio)

    def _infer(self, audio: np.ndarray) -> str:
        self.activate()
        self.lease.raise_if_lost()
        started = time.perf_counter()
        import torch
        from .text_normalizer import to_simplified
        with torch.inference_mode():
            results = self.wrapper.model.transcribe(
                audio=(audio, self.settings.sample_rate),
                language=self.wrapper.language, context=self.settings.hotwords)
        self.lease.raise_if_lost()
        text = "".join(str(getattr(item, "text", "") or "") for item in (results or [])).strip()
        LOG.info("transcribed audio_sec=%.3f elapsed_sec=%.3f chars=%d",
                 len(audio) / self.settings.sample_rate, time.perf_counter() - started, len(text))
        return to_simplified(text)

    def warmup(self) -> None:
        self.activate()
        limit = self.wrapper.model.max_new_tokens
        try:
            self.wrapper.model.max_new_tokens = 1
            # Warm the actual GPU kernels; the normal input gate rejects silence.
            self._infer(np.zeros(self.settings.sample_rate // 2, dtype=np.float32))
        finally:
            self.wrapper.model.max_new_tokens = limit


@dataclass(frozen=True)
class SegmentDelivery:
    """Half-open character range in the session transcript, in recognition order."""

    start: int
    end: int
    status: Literal["delivered", "undelivered", "uncertain"]


@dataclass
class Recording:
    chunks: queue.Queue
    cancelled: threading.Event
    stopped: threading.Event
    text: str = ""
    error: str = ""
    settings: DictationSettings | None = None
    segmenter: PauseSegmenter | None = None
    input_sample_rate: int = 16000
    stream: object = None
    submitted: bool = False
    audio_lock: threading.Lock = field(default_factory=threading.Lock)
    capture_finished: threading.Event = field(default_factory=threading.Event)
    recognition_finished: threading.Event = field(default_factory=threading.Event)
    open_timeout_timer: threading.Timer | None = None
    open_timed_out: bool = False
    captured_samples: int = 0
    submitted_chunks: int = 0
    _deliveries: list[SegmentDelivery] = field(default_factory=list, init=False)
    trigger_ns: int = field(default_factory=time.monotonic_ns)
    capture_ns: int | None = None
    first_chunk_ns: int | None = None
    model_ready_ns: int | None = None

    @property
    def deliveries(self) -> tuple[SegmentDelivery, ...]:
        return tuple(self._deliveries)

    def submit_chunk(self, chunk: np.ndarray) -> None:
        if not self.submitted_chunks:
            self.first_chunk_ns = time.monotonic_ns()
        self.chunks.put(chunk)
        self.submitted_chunks += 1

    def record_delivery(self, start: int, result: InsertionResult | None) -> None:
        # SendInput failure can include partial delivery. Never replay it.
        status = "uncertain"
        if result is InsertionResult.INSERTED:
            status = "delivered"
        elif result is InsertionResult.TEMPORARILY_UNAVAILABLE:
            status = "undelivered"
        self._deliveries.append(SegmentDelivery(start, len(self.text), status))
        if len(self._deliveries) != 1:
            return
        end = time.monotonic_ns()
        capture, chunk, ready = self.capture_ns, self.first_chunk_ns, self.model_ready_ns
        if capture is None or chunk is None or ready is None:
            return
        # Activation overlaps capture. Count only the wait left after segmentation.
        runnable = max(chunk, ready)
        LOG.info(
            "dictation first_phrase trigger_ns=%d capture_ns=%d first_chunk_ns=%d "
            "model_ready_ns=%d %s=%d open_ms=%.3f segment_ms=%.3f model_wait_ms=%.3f "
            "recognize_and_send_ms=%.3f total_ms=%.3f",
            self.trigger_ns, capture, chunk, ready,
            "delivered_ns" if status == "delivered" else "attempt_end_ns", end,
            (capture - self.trigger_ns) / 1e6, (chunk - capture) / 1e6,
            (runnable - chunk) / 1e6, (end - runnable) / 1e6, (end - self.trigger_ns) / 1e6,
        )

    def capture_failed(self, message: str) -> None:
        self.error = message
        # Stop collecting, but let the worker finish phrases already queued.
        if not self.submitted_chunks:
            self.cancelled.set()


class DictationController:
    """The UI never waits for a driver, model load, inference or GPU cleanup."""

    def __init__(self, host, settings: DictationSettings, engine=None):
        self.host = host
        self.settings = settings
        self.quit_event = threading.Event()
        self.engine = engine or ProcessDictationEngine(settings, cancel_event=self.quit_event, desktop=True)
        self.commands: queue.Queue = queue.Queue()
        self.audio_commands: queue.Queue = queue.Queue()
        self.recording: Recording | None = None
        self._last_deliveries: tuple[SegmentDelivery, ...] = ()
        self._trigger_ns = 0
        self.model_ready = False
        self.pending_start = False
        self.worker = threading.Thread(target=self._worker, name="dictation-asr", daemon=True)
        self.audio_worker = threading.Thread(target=self._audio_worker, name="dictation-audio", daemon=True)

    def start(self) -> None:
        self.host.show("准备就绪", "按快捷键开始录音，首次使用时加载模型")
        self.audio_worker.start()
        self.audio_commands.put(("devices", False))
        self.worker.start()

    @property
    def deliveries(self) -> tuple[SegmentDelivery, ...]:
        """Current or just-finished session, without retaining its audio or text."""
        recording = self.recording
        return recording.deliveries if recording is not None else self._last_deliveries

    def toggle(self, trigger_ns: int | None = None) -> None:
        self._trigger_ns = time.monotonic_ns() if trigger_ns is None else trigger_ns
        LOG.info("dictation toggle received")
        self.host.open_panel()
        if self.quit_event.is_set():
            return
        if self.recording is not None:
            if self.recording.open_timed_out:
                self.pending_start = False
                self.host.show(
                    "麦克风打开超时",
                    "驱动仍在处理中；请从托盘退出后重新启动听写",
                    error=True,
                )
                return
            if not self.recording.stopped.is_set():
                self.pending_start = False
                self.stop()
            else:
                self.pending_start = not self.pending_start
                self.host.show("准备继续录音" if self.pending_start else "已暂停", "正在完成上一段" if self.pending_start else "点击麦克风继续")
            return
        self._begin_recording()

    def toggle_visibility(self, trigger_ns: int | None = None) -> None:
        """Hotkeys control visibility; the on-panel button controls recording."""
        if self.host.panel_visible:
            self.hide()
        else:
            self.toggle(trigger_ns)

    def _begin_recording(self) -> None:
        if self.quit_event.is_set():
            return
        recording = Recording(queue.Queue(),
                              threading.Event(), threading.Event(), settings=self.settings,
                              trigger_ns=self._trigger_ns)
        self._last_deliveries = ()
        self.recording = recording
        self.host.set_busy(True)
        self.host.show("正在打开麦克风", "再次按快捷键或按钮可暂停")
        self._schedule_microphone_open_timeout(recording)
        self.audio_commands.put(("open", recording))

    def _schedule_microphone_open_timeout(self, recording: Recording) -> None:
        """Leave Tk on its own thread if an audio driver never returns from open."""

        timer = threading.Timer(
            _MICROPHONE_OPEN_TIMEOUT_SEC,
            lambda r=recording: self.host.post_to_ui(lambda: self._microphone_open_timed_out(r)),
        )
        timer.daemon = True
        recording.open_timeout_timer = timer
        timer.start()

    @staticmethod
    def _cancel_microphone_open_timeout(recording: Recording) -> None:
        timer, recording.open_timeout_timer = recording.open_timeout_timer, None
        if timer is not None:
            timer.cancel()

    def _microphone_open_timed_out(self, recording: Recording) -> None:
        """Stop waiting in the UI; a blocked native driver call cannot be cancelled here."""

        if (self.recording is not recording or recording.submitted
                or recording.capture_finished.is_set() or recording.open_timed_out):
            return
        recording.open_timed_out = True
        recording.cancelled.set()
        with recording.audio_lock:
            recording.stopped.set()
        recording.error = "麦克风打开超时；请从托盘退出后重新启动听写"
        self.pending_start = False
        self.host.set_busy(False)
        self.host.show(
            "麦克风打开超时",
            "驱动仍在处理中，已停止等待；请从托盘退出后重新启动听写",
            error=True,
        )
        LOG.error("microphone open timed out; waiting for native call to return before cleanup")

    def _audio_worker(self) -> None:
        from .dictation_audio import MicrophoneOpenError, list_microphones, open_microphone
        while True:
            command = self.audio_commands.get()
            if command is None:
                return
            action, value = command
            if action == "devices":
                try:
                    options = list_microphones(refresh=bool(value))
                    self.host.post_to_ui(lambda options=options: self.host.set_microphones(options, self.settings.input_device))
                except Exception:
                    LOG.exception("microphone enumeration failed")
                continue
            recording = value
            if action == "open":
                if recording.stopped.is_set() or self.quit_event.is_set():
                    self._close_capture(recording)
                    continue
                def set_input_sample_rate(sample_rate: int, r=recording) -> None:
                    r.input_sample_rate = int(sample_rate)
                    r.segmenter = PauseSegmenter(r.settings, sample_rate=r.input_sample_rate)
                try:
                    LOG.info("microphone open requested device=%r", recording.settings.input_device)
                    recording.stream = open_microphone(
                        recording.settings,
                        lambda data, frames, timing, status, r=recording: self._audio_callback(r, data, status),
                        on_sample_rate=set_input_sample_rate,
                    )
                    if recording.segmenter is None:
                        set_input_sample_rate(
                            int(getattr(recording.stream, "_zh_asr_input_sample_rate", recording.settings.sample_rate))
                        )
                    self._cancel_microphone_open_timeout(recording)
                    # Stream callbacks can precede open_microphone's return. Wait for
                    # stop() to finish queuing the tail before treating a pause as empty.
                    with recording.audio_lock:
                        paused_empty = recording.stopped.is_set() and not recording.submitted_chunks
                    if paused_empty or recording.cancelled.is_set() or self.quit_event.is_set():
                        LOG.warning("microphone open returned after recording was stopped; closing without submission")
                        self._close_capture(recording)
                        continue
                    recording.submitted = True
                    LOG.info("microphone capture started sample_rate=%d", recording.input_sample_rate)
                    self.commands.put(recording)
                    self.host.post_to_ui(lambda r=recording: self._capture_started(r))
                except Exception as error:
                    unavailable = isinstance(error, MicrophoneOpenError) and error.unavailable
                    LOG.exception("microphone open failed (%s)", "unavailable" if unavailable else "start")
                    self._cancel_microphone_open_timeout(recording)
                    if not recording.open_timed_out:
                        device = recording.settings.input_device
                        name = f"选的麦克风 {device} " if device is not None else "Windows 默认麦克风"
                        problem, retry = ("没连上", "连上后") if unavailable else ("没能打开", "确认连接后")
                        recording.error = f"{name}{problem}。{retry}点麦克风重试；要换别的麦，点小箭头。"
                    recording.cancelled.set()
                    recording.stopped.set()
                    self._close_capture(recording)
            elif action == "close":
                self._close_capture(recording)

    def _capture_started(self, recording: Recording) -> None:
        if self.recording is recording and not recording.stopped.is_set() and not self.quit_event.is_set():
            if self.model_ready:
                self.host.show("正在聆听", "点击麦克风或快捷键暂停", recording=True)
            else:
                self.host.show("正在准备模型", "录音已开始，准备完成后自动转写", recording=True)

    def _close_capture(self, recording: Recording) -> None:
        # All PortAudio open/close/enumeration runs on this one audio thread.
        self._cancel_microphone_open_timeout(recording)
        LOG.info(
            "microphone capture closing cancelled=%s samples=%d chunks=%d",
            recording.cancelled.is_set(), recording.captured_samples, recording.submitted_chunks,
        )
        stream, recording.stream = recording.stream, None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                recording.capture_failed("麦克风连接已中断，请重新连接或选择其他设备")
                LOG.exception("microphone stop failed")
            finally:
                try:
                    stream.close()
                except Exception:
                    LOG.exception("microphone close failed")
        recording.capture_finished.set()
        if not recording.submitted:
            recording.recognition_finished.set()
        self.host.post_to_ui(lambda r=recording: self._recording_finished(r))

    def _audio_callback(self, recording: Recording, data, status) -> None:
        with recording.audio_lock:
            if recording.stopped.is_set() or recording.cancelled.is_set() or recording.error:
                return
            if status:
                recording.capture_failed("录音发生丢帧，请重新连接或选择其他麦克风")
            elif recording.segmenter is None:
                recording.capture_failed("麦克风采样率尚未准备好，请重新开始听写")
            else:
                try:
                    if not recording.captured_samples:
                        recording.capture_ns = time.monotonic_ns()
                    recording.captured_samples += len(data)
                    for chunk in recording.segmenter.feed(data[:, 0]):
                        recording.submit_chunk(chunk)
                    return
                except Exception:
                    LOG.exception("microphone callback failed")
                    recording.capture_failed("录音处理发生错误，请重新开始听写")
            self.host.post_to_ui(lambda r=recording: self._stop_failed_callback_recording(r))

    def _stop_failed_callback_recording(self, recording: Recording) -> None:
        """A stale PortAudio callback must never stop the following recording."""

        if self.recording is not recording:
            return
        self.stop(cancel=recording.cancelled.is_set())
        if self.recording is recording:
            self.host.show("录音发生错误", recording.error, error=True)

    def stop(self, cancel: bool = False) -> None:
        recording = self.recording
        if recording is None:
            return
        if recording.open_timed_out:
            if cancel:
                recording.cancelled.set()
            return
        if cancel:
            recording.cancelled.set()
        with recording.audio_lock:
            if not recording.stopped.is_set():
                recording.stopped.set()  # Stop accepting samples before touching a driver.
                tail = (
                    recording.segmenter.flush()
                    if not cancel and not recording.error and recording.segmenter is not None
                    else None
                )
                if tail is not None and not cancel:
                    recording.submit_chunk(tail)
                recording.chunks.put(None)
                self.audio_commands.put(("close", recording))
        LOG.info(
            "microphone capture stopped cancelled=%s samples=%d chunks=%d",
            recording.cancelled.is_set(), recording.captured_samples, recording.submitted_chunks,
        )
        if not self.model_ready and recording.submitted and not cancel:
            self.host.show("正在准备模型", "录音已暂停，加载完成后自动转写")
        else:
            self.host.show("已暂停", "点击麦克风或快捷键继续")

    def cancel(self) -> None:
        self.pending_start = False
        self.stop(cancel=True)

    def hide(self) -> None:
        self.host.hide_panel()
        self.pending_start = False
        self.stop()

    def select_microphone(self, value: str | None) -> None:
        self.pending_start = False
        self.stop()  # Complete the old device's last phrase; apply only to the next session.
        self.settings = replace(self.settings, input_device=value)
        try:
            save_microphone_preference(value)
        except OSError:
            LOG.exception("microphone preference save failed")
        self.host.show("麦克风已切换", "点击麦克风开始录音")
        self.audio_commands.put(("devices", True))

    def refresh_devices(self) -> None:
        self.pending_start = False
        self.stop()
        self.audio_commands.put(("devices", True))

    def _recording_finished(self, recording: Recording) -> None:
        if not (recording.capture_finished.is_set() and recording.recognition_finished.is_set()):
            return
        if self.recording is not recording:
            return
        self._last_deliveries = recording.deliveries
        self.recording = None
        self.host.set_busy(False)
        if recording.error:
            title = "麦克风没打开" if not recording.submitted else "暂时无法听写"
            self.host.show(title, recording.error, error=True)
        if self.pending_start and not self.quit_event.is_set():
            self.pending_start = False
            self._begin_recording()

    def close(self) -> None:
        if self.quit_event.is_set():
            return
        self.host.hide_panel()  # Disappear now; cleanup must never hold a panel on screen.
        self.pending_start = False
        self.stop(cancel=True)
        self.quit_event.set()
        self.commands.put(None)
        self.audio_commands.put(None)
        threading.Thread(target=self._finish_close, name="dictation-close", daemon=True).start()

    def _finish_close(self) -> None:
        self.worker.join(timeout=20)
        self.audio_worker.join(timeout=3)
        self.host.close()

    def _load_model(self) -> None:
        started = time.perf_counter()
        for attempt in range(2):
            try:
                self.engine.load()
                break
            except DictationWorkerFailure:
                if attempt or self.quit_event.is_set():
                    raise
                self.host.show("正在恢复模型", "录音留在内存，正在重试加载", recording=None)
        LOG.info("model loaded seconds=%.3f; worker_pid=%s", time.perf_counter() - started,
                 getattr(self.engine, "worker_pid", None))
        self.model_ready = True

    def _worker(self) -> None:
        # This thread alone owns the model. Only an empty session queue after
        # parking can expire it, never a timer racing inference or shutdown.
        timeout = None
        try:
            while not self.quit_event.is_set():
                try:
                    recording = self.commands.get(timeout=timeout)
                except queue.Empty:
                    current = self.recording
                    if current is not None and not current.stopped.is_set():
                        # A hotkey already arrived and the driver is opening.
                        timeout = 0.25
                        continue
                    timeout = None
                    self.model_ready = False
                    try:
                        self.engine.dispose()
                        LOG.info("idle dictation model released")
                    except Exception:
                        LOG.exception("idle model cleanup failed")
                    continue
                if recording is None:
                    break
                try:
                    if not getattr(self.engine, "is_ready", self.model_ready):
                        self.model_ready = False
                        if not recording.cancelled.is_set():
                            self._load_model()
                    self._recognize(recording)
                except Exception:
                    LOG.exception("dictation session failed")
                    recording.cancelled.set()
                    recording.error = ("转写暂时失败，可重新开始" if self.model_ready else
                                       "语音模型加载失败，点击麦克风可重试")
                finally:
                    if not recording.stopped.is_set():
                        def stop_failed_session(r=recording):
                            if self.recording is r:
                                self.stop(cancel=True)
                        self.host.post_to_ui(stop_failed_session)
                    if not self.quit_event.is_set():
                        try:
                            self.engine.park()
                        except Exception:
                            LOG.exception("GPU cleanup failed")
                        self.model_ready = getattr(self.engine, "is_ready", self.model_ready)
                        timeout = self.settings.idle_unload_seconds if self.model_ready else None
                    recording.recognition_finished.set()
                    self.host.post_to_ui(lambda r=recording: self._recording_finished(r))
        finally:
            started = time.perf_counter()
            try:
                self.engine.dispose()
            except Exception:
                LOG.exception("GPU release failed")
            LOG.info("dictation worker stopped; dispose_seconds=%.3f", time.perf_counter() - started)

    def _activate(self, recording: Recording, *, reload=False) -> bool:
        if reload and not recording.cancelled.is_set() and not self.quit_event.is_set():
            self.engine.load()
        while not recording.cancelled.is_set() and not self.quit_event.is_set():
            if not reload and recording.submitted and recording.stopped.is_set():
                # stop() marks capture stopped before flushing the final phrase under this lock.
                with recording.audio_lock:
                    if not recording.submitted_chunks:
                        return False
            try:
                self.engine.activate()
                if not recording.text:
                    recording.model_ready_ns = time.monotonic_ns()
                if recording.cancelled.is_set() or self.quit_event.is_set():
                    return False
                if not recording.stopped.is_set():
                    self.host.show("正在聆听", "点击麦克风或快捷键暂停", recording=True)
                return True
            except GpuBrokerConflict as error:
                if reload and error.reason not in {
                    "gpu_lease_active", "gpu_conflict", "ollama_session_active", "ollama_request_active"
                }:
                    raise
                if error.reason in {"ollama_session_active", "ollama_request_active"}:
                    owner = "本地大语言模型"
                else:
                    owner = {"chineseasr-cli": "文件转写任务", "chineseasr": "另一段听写",
                             "ollama": "本地大语言模型", "unknown": "其他 GPU 任务"}.get(
                                 error.owner, error.owner or "其他 GPU 任务")
                self.host.show("等待 GPU", f"正在等待{owner}释放资源；录音保留在内存，Esc 可取消",
                               recording=not recording.stopped.is_set())
                recording.cancelled.wait(0.3)
        return False

    def _recognize(self, recording: Recording) -> None:
        insertion_result = InsertionResult.INSERTED
        self._activate(recording)
        while not recording.cancelled.is_set() and not self.quit_event.is_set():
            try:
                audio = recording.chunks.get(timeout=0.1)
            except queue.Empty:
                continue
            if audio is None:
                break
            audio = resample_audio(
                audio,
                recording.input_sample_rate,
                int(recording.settings.sample_rate if recording.settings else self.settings.sample_rate),
            )
            if isinstance(self.engine, ProcessDictationEngine):
                # A replacement process must acquire its own lease before the single retry.
                text = self.engine.transcribe(audio, prepare_retry=lambda: self._activate(recording, reload=True))
            else:
                text = self.engine.transcribe(audio)
            if recording.cancelled.is_set() or self.quit_event.is_set():
                break
            if not text:
                continue
            start = len(recording.text)
            recording.text += text
            self.host.set_last_text(recording.text)
            try:
                insertion_result = self.host.insert_text(text, cancelled=recording.cancelled)
            except Exception:
                recording.record_delivery(start, None)
                raise RuntimeError("dictation insertion interrupted") from None
            recording.record_delivery(start, insertion_result)
            if recording.cancelled.is_set() or self.quit_event.is_set():
                break
            if insertion_result is InsertionResult.TEMPORARILY_UNAVAILABLE:
                LOG.info("dictation text available to copy; insertion temporarily unavailable")
                self.host.show("等待输入位置", "请点击输入框继续；可从菜单复制最近文字",
                               recording=not recording.stopped.is_set())
            elif insertion_result is InsertionResult.FAILED:
                LOG.error("dictation text insertion failed")
                self.host.show("文字输入失败", "可从菜单复制最近文字；下一段将重新尝试", error=True,
                               recording=not recording.stopped.is_set())
            else:
                LOG.info("dictation text inserted")
                if not recording.stopped.is_set():
                    self.host.show("正在聆听", "点击麦克风或快捷键暂停", recording=True)
        if recording.error:
            self.host.show("录音未能完整采集", recording.error, error=True)
        elif recording.cancelled.is_set():
            self.host.show("已暂停", "已输入的文字保留")
        elif insertion_result is InsertionResult.FAILED:
            self.host.show("已暂停", "可从托盘复制最近文字", error=True)
        elif insertion_result is InsertionResult.TEMPORARILY_UNAVAILABLE:
            self.host.show("已暂停", "可从菜单复制最近文字")
        else:
            self.host.show("已暂停", "点击麦克风或快捷键继续")


def configure_logging() -> None:
    directory = project_root() / "outputs" / "dictation"
    directory.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(directory / "runtime.log", maxBytes=262144,
                                  backupCount=1, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOG.setLevel(logging.INFO)
    LOG.addHandler(handler)


def _in_ai_child_session() -> bool:
    """The logon task also fires for the computer MCP's AI background desktop, a
    loopback RDP session (client name = this computer) logged off after use."""
    if sys.platform != "win32":
        return False
    import ctypes
    import winreg
    session = ctypes.c_ulong()
    if not ctypes.windll.kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(session)) or not session.value:
        return False
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, rf"Volatile Environment\{session.value}") as key:
            client = winreg.QueryValueEx(key, "CLIENTNAME")[0]
    except OSError:
        return False
    return bool(client) and client.casefold() == os.environ.get("COMPUTERNAME", "").casefold()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="ChineseASR Windows Win+H dictation")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--start", action="store_true", help="Show or toggle the running tray app")
    parser.add_argument("--stop", action="store_true", help="Gracefully stop the running tray app")
    parser.add_argument("--transcribe", type=Path, help="Verify the dictation engine using one named audio file")
    args = parser.parse_args(argv)
    if args.start:
        from .dictation_windows import request_existing_start
        return 0 if request_existing_start() else 1
    if args.stop:
        from .dictation_windows import request_existing_quit
        request_existing_quit()
        return 0
    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return 0
    if _in_ai_child_session():
        return 0
    settings = DictationSettings.load(args.config).with_preferences()
    # pythonw has no console streams. Dependencies must not crash writing progress.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    temp_dir = Path("E:/Cache/Codex/Temp/chineseasr-dictation")
    temp_dir.mkdir(parents=True, exist_ok=True)
    for key in ("TEMP", "TMP", "TMPDIR"):
        os.environ[key] = str(temp_dir)
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    configure_logging()
    if args.transcribe:
        import soundfile as sf
        audio, sample_rate = sf.read(args.transcribe, dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        mono = resample_audio(mono, sample_rate, settings.sample_rate)
        engine = QwenDictationEngine(settings)
        try:
            started = time.perf_counter()
            engine.load()
            loaded = time.perf_counter()
            text = engine.transcribe(mono)
            print(json.dumps({"text": text, "load_seconds": loaded - started,
                              "transcribe_seconds": time.perf_counter() - loaded}, ensure_ascii=False))
        finally:
            engine.park()
        return 0
    from .dictation_windows import WindowsHost
    controller = None
    host = WindowsHost(on_toggle=lambda: controller.toggle(),
                       on_cancel=lambda: controller.cancel(),
                       on_quit=lambda: controller.close(),
                       on_hide=lambda: controller.hide(),
                       on_hotkey=lambda: controller.toggle_visibility(host.hotkey_trigger_ns),
                       on_device_change=lambda value: controller.select_microphone(value),
                       on_refresh_devices=lambda: controller.refresh_devices(),
                       monitor_ids=settings.panel_monitor_ids)
    if not host.acquire_single_instance():
        host.close()
        return 0
    controller = DictationController(host, settings)
    controller.start()
    try:
        host.run()
    except Exception:
        LOG.exception("dictation desktop host failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
