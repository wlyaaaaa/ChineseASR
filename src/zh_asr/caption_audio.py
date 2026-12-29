"""In-memory system audio → short speech segments → supervised local Qwen."""
from collections import deque
from dataclasses import replace
from itertools import islice, repeat
import logging
import threading
import time

import numpy as np

from .dictation import DictationSettings, PauseSegmenter, resample_audio
from .dictation_worker import DictationWorkerCancelled, ProcessDictationEngine
from .gpu_broker import GpuBrokerConflict
from .wasapi_loopback import loopback


def phrases(session, stop, rate, read, changed):
    """Reblock variable-sized mixer packets into complete 20 ms VAD frames."""
    settings = session.settings
    segmenter = PauseSegmenter(settings)
    width = rate // 50
    pending = np.empty(0, np.float32)
    last_packet = checked = time.monotonic()

    def feed(block):
        frame = resample_audio(block, rate, 16000)
        session.record(frame, last_packet, stop)
        for audio in segmenter.feed(frame):
            # A quiet cut can leave up to a second for the next phrase.
            yield audio, segmenter.samples // 320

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
            if tail is not None:
                yield tail, 0
            continue
        else:
            stop.wait(.008)
            continue
        while pending.size >= width:
            yield from feed(pending[:width])
            pending = pending[width:]
    tail = segmenter.flush()
    if tail is not None and not stop.is_set():
        yield tail, 0


class Session:
    """Keep CPU weights across pauses, but isolate each stream and its results."""
    def __init__(self):
        self.settings = replace(DictationSettings.load(), language="auto", hotwords="",
                                silence_ms=400, max_chunk_sec=4)
        self.quit = threading.Event()
        self._result_lock = threading.Lock()
        self.worker = threading.Thread(target=self.recognize)
        self.pending = deque(maxlen=300)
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
            self.stream.abort()
            self.stream.close()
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
        previous = self.playing
        self.stop_replay()
        if stamp == previous:
            return
        audio = self.clip(stamp)
        if audio is None:
            return
        self.muted_until = float("inf")
        try:
            sd.play(audio, 16000, latency="low")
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
        resample_audio(np.zeros(480), 48000, 16000)  # import scipy before opening the stream
        while not stop.is_set():
            if self.muted_until and time.monotonic() < self.muted_until:
                stop.wait(.02)
                continue
            try:
                with loopback() as (_, rate, _, read, changed):
                    self.audio_status = ""
                    for audio, retained in phrases(self, stop, rate, read, changed):
                        stamp = time.monotonic() - retained / 50
                        with self._result_lock:
                            if stop.is_set():
                                return
                            self.spans = {s: span for s, span in self.spans.items() if self.available(s)}
                            end = self.end - retained
                            self.spans[stamp] = end - len(audio) // 320, end
                            self.pending.append((stamp, audio, stop, cancel))
            except OSError:
                self.audio_status = "正在重新连接播放设备…"
                stop.wait(1)

    def recognize(self):
        engine = ProcessDictationEngine(self.settings, desktop=True, cancel_event=self.quit)
        last = time.monotonic()
        try:
            while not self.quit.is_set():
                try:
                    stamp, audio, stop, cancel = self.pending.popleft()
                except IndexError:
                    if engine.is_ready and time.monotonic() - last >= self.settings.idle_unload_seconds:
                        engine.dispose()
                    self.quit.wait(.05)
                    continue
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
