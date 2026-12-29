"""In-memory loopback, rolling SenseVoice recognition and sentence replay."""
from collections import deque
from dataclasses import replace
from itertools import islice, repeat
import logging
import threading
import time

import numpy as np

from .config import project_root
from .dictation import DictationSettings, PauseSegmenter
from .text_normalizer import to_simplified
from .wasapi_loopback import loopback

MAX_LAG = 2.5
DRAFT_CADENCE_FRAMES = 20  # 400 ms at 20 ms/frame
MUTED_STATUS = "系统已静音"
MODEL_DIR = project_root() / "models" / "sherpa-onnx" / "sense-voice-zh-en-ja-ko-yue-2024-07-17"


class CaptionEngine:
    """In-process CPU-only recognizer (no torch, no GPU lease, no 3rd-process spawn)."""

    def __init__(self, settings):
        self.sample_rate = settings.sample_rate
        self.wrapper = None

    @property
    def is_ready(self):
        return self.wrapper is not None

    def load(self, *, desktop=False):
        if self.wrapper is not None:
            return
        model, tokens = MODEL_DIR / "model.int8.onnx", MODEL_DIR / "tokens.txt"
        if not model.is_file() or not tokens.is_file():
            raise FileNotFoundError("缺少字幕模型，请运行 scripts/download-models.ps1 -Engine caption")
        from sherpa_onnx import OfflineRecognizer
        self.wrapper = OfflineRecognizer.from_sense_voice(
            model=str(model), tokens=str(tokens), provider="cpu", num_threads=4,
            language="auto", use_itn=True)

    def activate(self):
        self.load()

    def park(self):
        """Weights are already in RAM."""

    def transcribe(self, audio):
        self.load()
        stream = self.wrapper.create_stream()
        stream.accept_waveform(self.sample_rate, audio)
        self.wrapper.decode_stream(stream)
        return to_simplified(stream.result.text)

    def dispose(self):
        self.wrapper = None


def _check_muted(session, read):
    muted_fn = getattr(read, "is_muted", None)
    if not callable(muted_fn):
        return
    state = muted_fn()
    if state is True:
        session.audio_status = MUTED_STATUS
    elif state is False and session.audio_status == MUTED_STATUS:
        session.audio_status = ""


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
        elapsed = elapsed + 1 if segmenter.blocks and not completed else 0
        for audio in completed:
            # A quiet cut can leave up to a second for the next phrase.
            yield audio, segmenter.samples // 320, True
        if elapsed >= DRAFT_CADENCE_FRAMES and segmenter.voiced_samples >= settings.min_speech_ms * 16:
            elapsed = 0
            yield np.concatenate(segmenter.blocks), 0, False

    _check_muted(session, read)

    while not stop.is_set():
        now = time.monotonic()
        if now - checked >= 1:
            if changed():
                break
            _check_muted(session, read)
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
    """Keep CPU weights in-process across pauses, isolating each stream and its results."""

    def __init__(self, *, engine_factory=None):
        self.settings = replace(DictationSettings.load(), engine="sensevoice", language="auto",
                                hotwords="", silence_ms=350, max_chunk_sec=3.5)
        self._engine_factory = engine_factory
        self.quit = threading.Event()
        self._result_lock = threading.Lock()
        self.worker = threading.Thread(target=self.recognize, name="caption-asr", daemon=True)
        self.pending = deque()
        self.results = deque()
        self.preview = ""
        self.audio_status = ""
        self.model_status = ""
        self.skipped_samples = 0
        self.loading_since = None
        self.frames = deque(maxlen=120 * 50)
        self.end, self.last_packet, self.spans = 0, None, {}
        self.playing, self.muted_until = None, 0
        self.stop, self.cancel = threading.Event(), threading.Event()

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
            return np.concatenate(list(islice(self.frames, max(0, start - first - 100), end - first + 100)))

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
        return None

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
        if not self.worker.is_alive():
            self.worker.start()
        threading.Thread(target=self.capture, args=(self.stop, self.cancel),
                         name="caption-capture", daemon=True).start()

    def pause(self):
        # Seal the queue before the bridge drains its final batch.
        with self._result_lock:
            self.stop.set()
            self.frames.clear()
            self.spans.clear()
            self.pending.clear()
            self.preview = ""
            self.end, self.last_packet = 0, None
        self.stop_replay()
        # Allow an in-flight CPU decode to wrap up before flagging cancel.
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
            except OSError as exc:
                logging.warning("Caption audio loopback interrupted: %s", exc)
                if not stop.is_set():
                    self.audio_status, self.preview = "正在重新连接播放设备…", ""
                stop.wait(1)
            except ModuleNotFoundError as exc:
                logging.exception("Caption audio dependency missing")
                if not stop.is_set():
                    self.audio_status = f"缺少音频依赖 {exc.name or ''}，请安装依赖".strip()
                    self.preview = ""
                stop.wait(2)
            except Exception:
                logging.exception("Caption audio capture failed")
                if not stop.is_set():
                    self.audio_status, self.preview = "播放设备采集异常，正在重试…", ""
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
            stamp, audio, _, _, final = self.pending.popleft()
            # Only VAD-confirmed phrases are lost. Drafts overlap their final.
            if final:
                self.spans.pop(stamp, None)
                audible = np.flatnonzero(audio)  # Exclude silent padding at both ends.
                if audible.size:
                    self.skipped_samples += int(audible[-1] - audible[0]) + 1
            self.preview = ""

    def recognize(self):
        factory = self._engine_factory or CaptionEngine
        engine = factory(self.settings)
        last = time.monotonic()
        prepare = not engine.is_ready
        first_decode = True
        try:
            while not self.quit.is_set():
                now = time.monotonic()
                with self._result_lock:
                    self._expire(now)
                    job = self.pending[0] if self.pending else None
                if self.stop.is_set() or (not job and not prepare):
                    if engine.is_ready and now - last >= self.settings.idle_unload_seconds:
                        engine.dispose()
                    self.quit.wait(.04)
                    continue
                if not engine.is_ready:
                    prepare = False
                    self.model_status = ""
                    self.loading_since = time.monotonic()
                    try:
                        engine.load()
                        first_decode = True
                        last = time.monotonic()
                    except Exception:
                        self.model_status = "无法加载字幕，请检查 sherpa-onnx 和字幕模型文件"
                        logging.exception("Caption model failed to load")
                        self.quit.wait(2)
                    finally:
                        self.loading_since = None
                    continue  # reselect after cold load, never catch up on old drafts
                stamp, audio, stop, cancel, final = job
                if stop.is_set() or cancel.is_set() or time.monotonic() - stamp > MAX_LAG:
                    with self._result_lock:
                        if self.pending and self.pending[0] is job:
                            self.pending.popleft()
                    continue
                try:
                    if first_decode:
                        self.model_status = "正在识别…"
                        first_decode = False
                    text = engine.transcribe(audio)
                except Exception:
                    self.model_status = "这段未能识别，等待下一段…"
                    logging.exception("Caption recognition failed")
                    stop.wait(1)
                    text = None
                with self._result_lock:
                    last = time.monotonic()
                    # An in-flight final may also have expired in submit().
                    self._expire(last)
                    if self.pending and self.pending[0] is job:
                        self.pending.popleft()
                    if stop.is_set() or cancel.is_set():
                        continue
                    if text is not None:
                        self.model_status = ""
                    if text is None or last - stamp > MAX_LAG:
                        self.preview = ""
                        continue
                    self.preview = "" if final else " ".join(text.splitlines())
                    if final and text:
                        self.results.append((stamp, text))
        finally:
            engine.dispose()
