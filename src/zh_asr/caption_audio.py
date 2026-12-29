"""In-memory system audio → short speech segments → supervised local Qwen."""
from collections import deque
from dataclasses import replace
import logging
import threading
import time

import numpy as np

from .dictation import DictationSettings, PauseSegmenter, resample_audio
from .dictation_worker import DictationWorkerCancelled, ProcessDictationEngine
from .gpu_broker import GpuBrokerConflict
from .wasapi_loopback import loopback


def phrases(settings, stop, rate, read, changed):
    """Reblock variable-sized mixer packets into complete 20 ms VAD frames."""
    segmenter = PauseSegmenter(settings)
    width = rate // 50
    pending = np.empty(0, np.float32)
    last_packet = checked = time.monotonic()
    while not stop.is_set():
        now = time.monotonic()
        if now - checked >= 1:
            if changed():
                break
            checked = now
        packet = read()
        if packet is not None:
            last_packet = now
            pending = np.concatenate((pending, packet))
        elif now - last_packet >= settings.silence_ms / 1000 and (pending.size or segmenter.blocks):
            # WASAPI may stop delivering packets altogether when playback stops.
            pending = np.pad(pending, (0, width - pending.size))
            yield from segmenter.feed(resample_audio(pending, rate, 16000))
            pending = np.empty(0, np.float32)
            tail = segmenter.flush()
            if tail is not None:
                yield tail
            continue
        else:
            stop.wait(.008)
            continue
        while pending.size >= width:
            yield from segmenter.feed(resample_audio(pending[:width], rate, 16000))
            pending = pending[width:]
    tail = segmenter.flush()
    if tail is not None and not stop.is_set():
        yield tail


class Session:
    """Keep CPU weights across pauses, but isolate each stream and its results."""
    def __init__(self):
        self.settings = replace(DictationSettings.load(), language="auto", hotwords="",
                                silence_ms=400, max_chunk_sec=4)
        self.quit = threading.Event()
        self._result_lock = threading.Lock()
        self.worker = threading.Thread(target=self.recognize)
        self.pending = deque(maxlen=300)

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
        # Give an in-flight phrase time to park and return the lease normally.
        timer = threading.Timer(1.5, self.cancel.set)
        timer.daemon = True
        timer.start()

    def close(self):
        self.quit.set()
        self.pause()

    def capture(self, stop, cancel):
        resample_audio(np.zeros(480), 48000, 16000)  # import scipy before opening the stream
        while not stop.is_set():
            try:
                with loopback() as (_, rate, _, read, changed):
                    self.audio_status = ""
                    for audio in phrases(self.settings, stop, rate, read, changed):
                        self.pending.append((time.monotonic(), audio, stop, cancel))
            except OSError:
                self.audio_status = "正在重新连接播放设备…"
                stop.wait(1)

    def recognize(self):
        engine = ProcessDictationEngine(self.settings, desktop=True, cancel_event=self.quit)
        last = time.monotonic()
        try:
            while not self.quit.is_set():
                if not self.pending:
                    if engine.is_ready and time.monotonic() - last >= self.settings.idle_unload_seconds:
                        engine.dispose()
                    self.quit.wait(.05)
                    continue
                stamp, audio, stop, cancel = self.pending.popleft()
                while not stop.is_set() and time.monotonic() - stamp <= 180:
                    try:
                        if not engine.is_ready:
                            self.model_status = "正在准备字幕…"
                            engine.cancel_event = self.quit
                            engine.load()
                            last = time.monotonic()
                            continue
                        engine.cancel_event = cancel
                        text = engine.transcribe(audio)
                    except GpuBrokerConflict:
                        self.model_status = "等待识别…"
                        stop.wait(.5)
                        continue
                    except DictationWorkerCancelled:
                        break
                    except Exception:
                        self.model_status = "这段未能识别，等待下一段…"
                        stop.wait(2)
                        break
                    with self._result_lock:
                        if not stop.is_set():
                            self.model_status = ""
                            if text:
                                self.results.append((stamp, text))
                    # Always yield to dictation. Cleanup must never retry a delivered phrase.
                    try:
                        engine.park()
                    except Exception:
                        try:
                            engine.dispose()
                        except Exception:
                            logging.exception("Failed to dispose caption worker after GPU cleanup")
                    last = time.monotonic()
                    break
                else:
                    self.model_status = ""
        finally:
            engine.dispose()
