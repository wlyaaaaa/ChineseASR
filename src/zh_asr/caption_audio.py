"""In-memory loopback, rolling SenseVoice recognition and sentence replay."""
from collections import deque
from dataclasses import replace
from functools import partial
from http.client import HTTPException
from itertools import islice, repeat
import json
import logging
import os
import subprocess
import threading
import time
import urllib.request

import numpy as np

from .dictation import DesktopEngine, DictationSettings, PauseSegmenter
from .dictation_windows import DICTATION_BUSY, _WinApi
from .dictation_worker import DictationWorkerCancelled, ProcessDictationEngine, _engine_main
from .gpu_broker import CAPTION_YIELD, GpuBrokerConflict
from .wasapi_loopback import loopback

MAX_LAG = 2.5
PARK_AFTER = 4.5


def _caption_worker(connection, settings):
    if os.name == "nt":
        # FunASR probes ffmpeg on import. Keep console helpers in this worker hidden.
        subprocess.check_output = partial(subprocess.check_output, creationflags=subprocess.CREATE_NO_WINDOW)
    _engine_main(connection, settings, engine_type=CaptionEngine)


class CaptionEngine(DesktopEngine):
    caption = True

    @property
    def network(self):
        return self.wrapper.model

    def load(self, *, desktop=False):
        if self.wrapper is not None:
            return
        from .adapters import get_adapter
        from .config import get_engine_spec, load_model_config
        from .pipeline import prepare_model_env
        config = load_model_config()
        # Loopback is already segmented. SenseVoice supplies its own punctuation.
        spec = replace(get_engine_spec(self.settings.engine, config), vad_model=None, punc_model=None)
        self.wrapper = get_adapter(spec.adapter).build_model(
            spec, "cpu", prepare_model_env(), config.model_aliases)

    def transcribe(self, audio):
        import torch
        from .result_writer import extract_text
        from .text_normalizer import to_simplified
        self.activate()
        with torch.inference_mode():
            results = self.wrapper.generate(input=audio, device="cuda:0", language="auto",
                                            use_itn=True, disable_pbar=True)
        self.lease.raise_if_lost()
        return to_simplified(extract_text(results))


def broker_waiting():
    base = os.environ.get("LOCAL_GPU_BROKER_URL") or "http://127.0.0.1:32100"
    try:
        with urllib.request.urlopen(base.rstrip("/") + "/_gpu_broker/status", timeout=.2) as response:
            state = json.load(response)
        return bool(state.get("waiting_ollama_requests") or state.get("ollama_session")
                    or state.get("active_ollama_requests"))
    except (OSError, ValueError, HTTPException):
        return True


def phrases(session, stop, rate, read, changed):
    """Reblock variable-sized mixer packets into complete 20 ms VAD frames."""
    import soxr
    settings = session.settings
    segmenter = PauseSegmenter(settings)
    width = rate // 50
    pending = np.empty(0, np.float32)
    last_packet = checked = time.monotonic()
    elapsed = 0

    def feed(block):
        nonlocal elapsed
        frame = soxr.resample(block, rate, 16000) if rate != 16000 else block.copy()
        session.record(frame, last_packet, stop)
        completed = segmenter.feed(frame)
        if segmenter.speech_flags and segmenter.speech_flags[-1]:
            session.last_voice = last_packet
        elapsed = elapsed + 1 if segmenter.blocks and not completed else 0
        for audio in completed:
            # A quiet cut can leave up to a second for the next phrase.
            yield audio, segmenter.samples // 320, True
        if elapsed >= 30 and segmenter.voiced_samples >= settings.min_speech_ms * 16:
            elapsed = 0
            yield np.concatenate(segmenter.blocks), 0, False

    while not stop.is_set():
        now = time.monotonic()
        if now - checked >= 1:
            if changed():
                break
            checked = now
        packet = read()
        if now < session.muted_until:
            break  # close WASAPI and discard queued loopback packets
        if packet is not None:
            last_packet = now
            pending = np.concatenate((pending, packet))
        elif now - last_packet >= settings.silence_ms / 1000 and (pending.size or segmenter.blocks):
            # WASAPI may stop delivering packets altogether when playback stops.
            pending = np.pad(pending, (0, width - pending.size))
            yield from feed(pending)
            pending = np.empty(0, np.float32)
            tail = segmenter.flush()
            elapsed = 0
            if tail is not None:
                yield tail, 0, True
            continue
        else:
            stop.wait(.008)
            continue
        while pending.size >= width:
            yield from feed(pending[:width])
            pending = pending[width:]
    tail = segmenter.flush()
    if tail is not None and not stop.is_set():
        yield tail, 0, True


class Session:
    """Keep CPU weights across pauses, but isolate each stream and its results."""
    def __init__(self):
        self.settings = replace(DictationSettings.load(), engine="sensevoice", language="auto",
                                hotwords="", silence_ms=350, max_chunk_sec=3.5)
        self.quit = threading.Event()
        self._result_lock = threading.Lock()
        self.worker = threading.Thread(target=self.recognize)
        self.pending = deque()
        self.last_voice, self.preview = 0, ""
        self.loading_since = None
        self.frames = deque(maxlen=120 * 50)
        self.end, self.last_packet, self.spans = 0, None, {}
        self.playing, self.muted_until = None, 0

    def record(self, frame, stamp, stop):
        with self._result_lock:
            if stop.is_set():
                return
            # The mixer sends no packets in silence. Keep separate bursts apart.
            if self.last_packet is not None and stamp - self.last_packet > self.settings.silence_ms / 1000:
                gap = min(self.frames.maxlen, round((stamp - self.last_packet) * 50) - 1)
                self.frames.extend(repeat(np.zeros(320, np.float32), gap))
                self.end += gap
            self.last_packet = stamp
            self.frames.append(frame)
            self.end += 1

    def available(self, stamp):
        span = self.spans.get(stamp)
        return span is not None and time.monotonic() - stamp < 120 and span[1] > self.end - len(self.frames)

    def clip(self, stamp):
        with self._result_lock:
            if not self.available(stamp):
                return None
            start, end = self.spans[stamp]
            first = self.end - len(self.frames)
            return np.concatenate(list(islice(self.frames, max(0, start-first-100), end-first+100)))

    def stop_replay(self):
        if self.playing is not None:
            try:
                try:
                    self.stream.abort()
                finally:
                    self.stream.close()
            except Exception:
                self.audio_status = "回听中断，请检查播放设备"
            self.playing = self.stream = None
            self.muted_until = time.monotonic() + .3

    def poll_replay(self):
        # WASAPI can go silent indefinitely without pushing old frames out.
        with self._result_lock:
            if self.last_packet is not None:
                idle = int((time.monotonic() - self.last_packet) * 50)
                while self.frames and len(self.frames) + idle > self.frames.maxlen:
                    self.frames.popleft()
        if self.playing is not None:
            try:
                if self.stream.active:
                    return int(time.monotonic() - self.started)
            except Exception:
                self.audio_status = "回听中断，请检查播放设备"
            self.stop_replay()

    def replay(self, stamp):
        import sounddevice as sd
        import soxr
        previous = self.playing
        self.stop_replay()
        if stamp == previous:
            return
        audio = self.clip(stamp)
        if audio is None:
            return
        self.muted_until = float("inf")
        try:
            # Shared WASAPI outputs can refuse a 16 kHz stream even when MME accepts it.
            rate = int(sd.query_devices(kind="output")["default_samplerate"])
            if rate != 16000:
                audio = soxr.resample(audio, 16000, rate)
            sd.play(audio, rate, latency="low")
            self.stream = sd.get_stream()
            self.playing, self.started = stamp, time.monotonic()
        except Exception:
            self.muted_until = time.monotonic() + .3
            self.audio_status = "无法回听，请检查播放设备"

    def start(self):
        self.stop, self.cancel = threading.Event(), threading.Event()
        self.results = deque()
        self.audio_status, self.model_status = "正在连接播放设备…", ""
        threading.Thread(target=self.capture, args=(self.stop, self.cancel), daemon=True).start()
        if not self.worker.is_alive():
            self.worker.start()

    def pause(self):
        # Seal the queue before the window takes its final batch.
        with self._result_lock:
            self.stop.set()
            self.frames.clear()
            self.spans.clear()
            self.pending.clear()
            self.preview = ""
            self.end, self.last_packet = 0, None
        self.stop_replay()
        # Give an in-flight phrase time to park and return the lease normally.
        timer = threading.Timer(1.5, self.cancel.set)
        timer.daemon = True
        timer.start()

    def close(self):
        self.quit.set()
        self.pause()

    def capture(self, stop, cancel):
        while not stop.is_set():
            if self.muted_until and time.monotonic() < self.muted_until:
                stop.wait(.02)
                continue
            try:
                with loopback() as (_, rate, _, read, changed):
                    self.audio_status = ""
                    for audio, retained, final in phrases(self, stop, rate, read, changed):
                        self.submit(audio, retained, final, stop, cancel)
            except OSError:
                if not stop.is_set():
                    self.audio_status, self.preview = "正在重新连接播放设备…", ""
                stop.wait(1)

    def submit(self, audio, retained, final, stop, cancel):
        with self._result_lock:
            if stop.is_set():
                return
            now = time.monotonic()
            stamp = now - retained / 50
            if final:
                self.spans = {s: span for s, span in self.spans.items() if self.available(s)}
                end = self.end - retained
                self.spans[stamp] = end - len(audio) // 320, end
            # At most one draft, always the newest revision of this phrase.
            if self.pending and not self.pending[-1][-1]:
                self.pending.pop()
            self.pending.append((stamp, audio, stop, cancel, final))
            self._expire(now)

    def _expire(self, now):
        while self.pending and now - self.pending[0][0] > MAX_LAG:
            self.pending.popleft()
            self.preview = ""

    def recognize(self):
        api = _WinApi()
        engine = ProcessDictationEngine(self.settings, desktop=True, cancel_event=self.quit,
                                         worker_target=_caption_worker)
        resident = None
        yield_event = 0
        last = checked = time.monotonic()
        waiting = False
        prepare = not engine.is_ready
        try:
            while not self.quit.is_set():
                now = time.monotonic()
                with self._result_lock:
                    self._expire(now)
                    job = self.pending[0] if self.pending else None
                busy = api.available and api.named_mutex_exists(DICTATION_BUSY)
                if (resident or waiting) and now - checked >= .25 and not busy and not self.stop.is_set():
                    waiting = broker_waiting()
                    checked = now
                requested = yield_event and api.event_is_signaled(yield_event)
                if resident and (resident.is_set() or busy or waiting or requested
                                 or now - self.last_voice >= PARK_AFTER):
                    try:
                        engine.park()
                    except Exception:
                        logging.exception("Failed to park caption model")
                        engine.dispose()
                    resident = None
                    if yield_event:
                        api.close_handle(yield_event)
                    yield_event = 0
                    if requested:
                        self.quit.wait(.4)  # give the waiting ASR caller the next acquire
                    continue
                if busy or waiting or self.stop.is_set() or (not job and not prepare):
                    if busy or waiting:
                        self.model_status = "听写中，等待识别…" if busy else "等待识别…"
                        self.preview = ""
                    elif not job:
                        self.model_status = ""
                    if engine.is_ready and now - last >= self.settings.idle_unload_seconds:
                        engine.dispose()
                    self.quit.wait(.04)
                    continue
                if not engine.is_ready:
                    prepare = False
                    self.model_status = ""
                    self.loading_since = time.monotonic()
                    engine.cancel_event = self.quit
                    try:
                        engine.load()
                        last = time.monotonic()
                    except DictationWorkerCancelled:
                        break
                    except Exception:
                        self.model_status = "字幕模型加载失败，等待重试…"
                        logging.exception("Caption model failed to load")
                        self.quit.wait(2)
                    finally:
                        self.loading_since = None
                    continue  # reselect after cold load, never catch up on old drafts
                stamp, audio, stop, cancel, final = job
                if stop.is_set() or time.monotonic() - stamp > MAX_LAG:
                    continue
                try:
                    engine.cancel_event = cancel
                    if not resident:
                        self.model_status = "正在识别…"
                        if api.available:
                            yield_event = api.create_quit_event(CAPTION_YIELD)
                    text = engine.transcribe_ready(audio, timeout=10)
                    resident = stop
                except GpuBrokerConflict:
                    self.model_status = "等待识别…"
                    stop.wait(.2)
                    continue
                except DictationWorkerCancelled:
                    continue
                except Exception:
                    self.model_status = "这段未能识别，等待下一段…"
                    logging.exception("Caption recognition failed")
                    stop.wait(1)
                    text = None
                finally:
                    if yield_event and not resident:
                        api.close_handle(yield_event)
                        yield_event = 0
                last = time.monotonic()
                with self._result_lock:
                    if self.pending and self.pending[0] is job:
                        self.pending.popleft()
                    if stop.is_set():
                        continue
                    if text is None or last - stamp > MAX_LAG:
                        self.preview = ""
                        continue
                    self.model_status = ""
                    self.preview = "" if final else " ".join(text.splitlines())
                    if final and text:
                        self.results.append((stamp, text))
        finally:
            try:
                if resident:
                    engine.park()
            finally:
                if yield_event:
                    api.close_handle(yield_event)
                engine.dispose()
