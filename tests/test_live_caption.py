from collections import deque
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from zh_asr import caption_audio, live_caption as live
from zh_asr.dictation import DictationSettings, QwenDictationEngine
from zh_asr.dictation_windows import WindowsHost, _DisplayMonitor
from zh_asr.gpu_broker import GpuBrokerConflict


class CaptionTests(unittest.TestCase):
    def panel(self):
        panel = live.CaptionWindow.__new__(live.CaptionWindow)
        panel.paint, panel.root, panel.reset_timer = Mock(), Mock(), None
        panel.session, panel.running, panel.history = caption_audio.Session(), False, live.History()
        return panel

    def test_copy_before_next_tick_includes_pending_lines_by_capture_time_once(self):
        panel = self.panel()
        panel.running = True
        panel.session.results = deque([(19.9, "过期"), (20, "甲"), (199, "乙\n丙")])
        with patch.object(live.time, "monotonic", return_value=200):
            panel.copy()
            self.assertFalse(panel.session.results)
            panel.root.clipboard_append.assert_called_once_with("甲\n乙 丙")
            panel.copy()
        self.assertEqual(list(panel.history), [(20, "甲"), (199, "乙 丙")])

    def test_success_is_delivered_before_park_failure_and_next_phrase_reloads(self):
        session = caption_audio.Session()
        stamp = time.monotonic()
        def capture(stop, cancel):
            for phrase in ("甲", "乙"):
                session.pending.append((stamp, phrase, stop, cancel))
        session.capture = capture
        engine = Mock(is_ready=True)
        engine.transcribe.side_effect = lambda phrase: phrase
        engine.dispose.side_effect = lambda: setattr(engine, "is_ready", False)
        engine.load.side_effect = lambda: setattr(engine, "is_ready", True)
        snapshots, parked = [], threading.Event()
        def park():
            snapshots.append(list(session.results))
            if len(snapshots) == 1:
                raise TimeoutError("park")
            parked.set()
        engine.park.side_effect = park
        with patch.object(caption_audio, "ProcessDictationEngine", return_value=engine):
            try:
                session.start()
                self.assertTrue(parked.wait(5))
                engine.dispose.assert_called_once()
                engine.load.assert_called_once()
                self.assertEqual(engine.transcribe.call_count, 2)
                self.assertEqual(snapshots, [[(stamp, "甲")], [(stamp, "甲"), (stamp, "乙")]])
                self.assertEqual(session.model_status, "")
            finally:
                session.close()
                session.worker.join(3)

    def test_only_explicit_copy_writes_recent_capture_times_in_order(self):
        clipboard = Mock()
        items = live.History([(19.9, "过期"), (20, "甲"), (130, "乙"), (198, "丙")])
        clipboard.clipboard_clear.assert_not_called()
        with patch.object(live.time, "monotonic", return_value=200):
            self.assertEqual(items.copy(clipboard), "已复制")
        self.assertEqual(len(items), 3)
        clipboard.clipboard_append.assert_called_once_with("甲\n乙\n丙")
        with patch.object(live.time, "monotonic", return_value=379):
            self.assertEqual(items.copy(clipboard), "暂无字幕")
        clipboard.clipboard_clear.assert_called_once()
        self.assertFalse(items)

    def test_close_saves_only_geometry_and_size_and_handles_unplugged_display(self):
        screen = _DisplayMonitor("a", "work", 0, 0, 1920, 1040, True)
        secondary = _DisplayMonitor("b", "second", -1600, 0, 1600, 900)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "window.json"
            panel = live.CaptionWindow.__new__(live.CaptionWindow)
            panel.session, panel.root, panel.size = Mock(), Mock(), 23
            panel.geometry = lambda: (-940, 50, 800, 260)
            panel.history = live.History([(120, "正文")])
            with patch.object(live, "PREFS", path):
                panel.close()
            panel.session.close.assert_called_once()
            self.assertEqual(live.placement(path, [screen, secondary]), (-940, 50, 800, 260, 23))
            self.assertEqual(live.placement(path, [screen]), (1088, 748, 800, 260, 23))
            self.assertNotIn("正文", path.read_text(encoding="utf-8"))

    def test_loopback_packets_are_resampled_and_silence_is_not_submitted(self):
        for rate in (44100, 192000):
            t = np.arange(rate) / rate
            voice = sum(.03 / h * np.sin(2*np.pi*120*h*t) for h in (1, 2, 3))
            for audible in (True, False):
                signal = np.concatenate((voice * audible, np.zeros(rate)))
                packets = deque(np.array_split(signal.astype(np.float32), 173))
                stop = threading.Event()
                def read():
                    if packets:
                        return packets.popleft()
                    stop.set()
                session = caption_audio.Session()
                clips = [audio for audio, _ in caption_audio.phrases(session, stop, rate, read, lambda: False)]
                self.assertEqual(len(clips), int(audible))
                if audible:
                    self.assertLessEqual(len(clips[0]), 32000)
                    self.assertGreaterEqual(len(clips[0]), 16000)
                    self.assertEqual(len(clips[0]) % 320, 0)

    def test_replay_keeps_120_seconds_and_crops_two_second_handles_at_both_ends(self):
        session, stop = caption_audio.Session(), threading.Event()
        audio = np.arange(6100 * 320, dtype=np.float32)
        for frame in audio.reshape(-1, 320):
            session.record(frame, 1, stop)
        self.assertEqual(len(session.frames), 6000)
        now = time.monotonic()
        session.spans = {now-4: (0, 100), now-3: (90, 150), now-2: (430, 531),
                         now-1: (6000, 6100), now-121: (1, 250)}
        self.assertIsNone(session.clip(now-4))
        self.assertIsNone(session.clip(now-121))
        np.testing.assert_array_equal(session.clip(now-3), audio[100*320:250*320])
        np.testing.assert_array_equal(session.clip(now-2), audio[330*320:631*320])
        np.testing.assert_array_equal(session.clip(now-1), audio[5900*320:])
        with patch.object(caption_audio.time, "monotonic", return_value=121):
            session.poll_replay()
        self.assertFalse(session.frames)

    def test_capture_window_accounts_for_the_quiet_cut_before_the_four_second_limit(self):
        session, stop = caption_audio.Session(), threading.Event()
        signal = np.ones((255, 320), np.float32)
        signal[158] *= .01
        def read():
            if not session.pending:
                return signal.ravel()
            stop.set()
        @contextmanager
        def stream():
            yield "speaker", 16000, 1, read, lambda: False
        with patch.object(caption_audio, "loopback", stream), patch(
                "zh_asr.dictation.VoiceActivityDetector.is_speech", return_value=True):
            session.capture(stop, threading.Event())
        stamp, audio, *_ = session.pending[0]
        self.assertEqual(session.spans[stamp], (0, 159))
        np.testing.assert_array_equal(session.clip(stamp)[:len(audio)], audio)

    def replay_session(self):
        s = caption_audio.Session()
        s.stop, s.cancel = threading.Event(), threading.Event()
        now = time.monotonic()
        for frame in range(300):
            s.record(np.full(320, frame, np.float32), now, s.stop)
        s.spans = {now-2: (0, 50), now-1: (200, 300)}
        return s

    def test_pause_and_close_stop_output_and_drop_audio_even_with_late_writes(self):
        for action in ("pause", "close"):
            s, sd = self.replay_session(), Mock()
            stamp = next(iter(s.spans))
            with patch.dict("sys.modules", sounddevice=sd):
                s.replay(stamp)
                getattr(s, action)()
                s.record(np.ones(320, np.float32), time.monotonic(), s.stop)
            self.assertFalse(s.frames)
            self.assertIsNone(s.clip(stamp))
            self.assertIsNone(s.playing)
            sd.get_stream.return_value.abort.assert_called_once()
            sd.get_stream.return_value.close.assert_called_once()

    def test_playback_device_failure_does_not_leave_capture_muted(self):
        s, sd = self.replay_session(), Mock()
        sd.play.side_effect = OSError("output disconnected")
        with patch.dict("sys.modules", sounddevice=sd):
            s.replay(next(iter(s.spans)))
        self.assertIsNone(s.playing)
        self.assertLessEqual(s.muted_until, time.monotonic() + .3)

    def test_replay_discards_mixer_packets_and_reopens_only_after_tail_guard(self):
        s, sd = self.replay_session(), Mock()
        stamp = next(iter(s.spans))
        clock = Mock()
        now = time.monotonic()
        clock.monotonic.side_effect = lambda: now
        @contextmanager
        def stream():
            self.assertGreaterEqual(now, ended + .3)
            s.stop.set()
            yield "speaker", 16000, 1, Mock(), lambda: False
        def wait(seconds):
            nonlocal now
            now += seconds
        packets = deque([np.ones(16000, np.float32), np.zeros(16000, np.float32)])
        def read():
            if not packets:
                s.stop.set()
                return
            if len(packets) == 2:
                s.replay(stamp)
            return packets.popleft()
        with patch.dict("sys.modules", sounddevice=sd), patch.object(caption_audio, "time", clock), \
                patch.object(caption_audio, "loopback", stream), patch.object(s.stop, "wait", wait):
            self.assertFalse(list(caption_audio.phrases(s, s.stop, 16000, read, lambda: False)))
            self.assertEqual(len(s.frames), 300)
            self.assertFalse(s.stop.is_set())
            now += 5
            ended = now
            sd.get_stream.return_value.active = False
            self.assertIsNone(s.poll_replay())
            s.capture(s.stop, s.cancel)
            self.assertLess(now, ended + .33)
            self.assertFalse(s.pending)

    def test_click_switch_stop_and_auto_finish_update_only_the_active_row(self):
        panel, sd = self.panel(), Mock()
        panel.session = s = self.replay_session()
        first, second = s.spans
        panel.history.extend([(first, "甲"), (second, "乙")])
        panel.body, panel.highlight, panel.follow = Mock(), Mock(), True
        panel.replay_view = None
        panel.size, panel.font = 21, Mock()
        panel.body.winfo_height.return_value = 72
        panel.body.winfo_width.return_value = 648
        panel.body.winfo_y.return_value = 58
        panel.body.index.side_effect = lambda index: "1.0" if int(index.split(",")[1]) < 36 else "2.0"
        panel.body.dlineinfo.side_effect = lambda i: (0, 0 if i == "1.0" else 36, 20, 36, 26)
        panel.body.get.side_effect = lambda i, _: "甲" if i == "1.0" else "乙"
        panel.highlight.bbox.return_value = (8, 0, 30, 30)
        with patch.dict("sys.modules", sounddevice=sd):
            panel.listen(SimpleNamespace(widget=panel.body, y=1))
            self.assertEqual(s.playing, first)
            panel.body.config.assert_called_with(cursor="hand2")
            panel.highlight.place.assert_called_with(x=24, y=58, width=664, height=36)
            panel.listen(SimpleNamespace(widget=panel.body, y=40))
            self.assertEqual(s.playing, second)
            np.testing.assert_array_equal(sd.play.call_args.args[0], s.clip(second))
            self.assertEqual(sd.play.call_args.args[1], 16000)
            panel.highlight.place.assert_called_with(x=24, y=94, width=664, height=36)
            panel.listen(SimpleNamespace(widget=panel.highlight))
            self.assertIsNone(s.playing)
            panel.highlight.place_forget.assert_called_once()
            panel.listen(SimpleNamespace(widget=panel.body, y=1))
            sd.get_stream.return_value.active = False
            panel.draw_replay()
            self.assertIsNone(s.playing)
            self.assertEqual(panel.highlight.place_forget.call_count, 2)

    def test_endpoint_switch_closes_previous_stream_and_reopens(self):
        session = caption_audio.Session()
        stop = threading.Event()
        opened, closed = [], []
        @contextmanager
        def device():
            index = len(opened)
            opened.append(index)
            try:
                if index:
                    stop.set()
                yield "speaker", 48000, 2, Mock(), lambda: True
            finally:
                closed.append(index)
        clock = Mock()
        clock.monotonic.side_effect = range(0, 12, 2)
        with patch.object(caption_audio, "loopback", device), patch.object(caption_audio, "time", clock):
            session.capture(stop, threading.Event())
        self.assertEqual(opened, [0, 1])
        self.assertEqual(closed, opened)

    def test_pause_discards_inflight_and_releases_stream_and_worker_then_resume(self):
        closed, in_flight, finish = threading.Event(), threading.Event(), threading.Event()
        engine = Mock()
        parked = threading.Event()
        engine.park.side_effect = parked.set
        def recognize(_):
            in_flight.set()
            finish.wait(3)
            return "上一轮"
        engine.transcribe.side_effect = recognize
        @contextmanager
        def stream():
            try:
                yield "speaker", 48000, 2, None, None
            finally:
                closed.set()
        def one(settings, stop, *args):
            yield np.ones(16000, np.float32), 0
            stop.wait(3)
        panel = self.panel()
        with patch.object(caption_audio, "loopback", stream), patch.object(caption_audio, "phrases", one), \
                patch.object(caption_audio, "ProcessDictationEngine", return_value=engine) as factory:
            try:
                panel.toggle()
                self.assertTrue(in_flight.wait(5))
                stamp = time.monotonic()
                panel.session.results.extend([(stamp-181, "过期"), (stamp, "已完成")])
                panel.toggle()
                self.assertEqual(list(panel.history), [(stamp, "已完成")])
                panel.copy()
                panel.root.clipboard_append.assert_called_once_with("已完成")
                self.assertTrue(closed.wait(1))
                self.assertFalse(panel.session.results)
                engine.transcribe.side_effect = [GpuBrokerConflict("dictation active"), "本轮"]
                panel.toggle()
                finish.set()
                self.assertTrue(parked.wait(1))
                deadline = time.monotonic() + 3
                while not panel.session.results and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertEqual([text for _, text in panel.session.results], ["本轮"])
                panel.copy()
                panel.root.clipboard_append.assert_called_with("已完成\n本轮")
            finally:
                finish.set()
                panel.session.close()
                panel.session.worker.join(3)
            factory.assert_called_once()
            self.assertEqual(engine.park.call_count, 2)
            engine.dispose.assert_called_once()

    def test_caption_language_does_not_override_dictation_settings(self):
        with patch("zh_asr.adapters.get_adapter") as adapter, patch("zh_asr.pipeline.prepare_model_env"):
            for settings, expected in [(caption_audio.Session().settings, "auto"),
                                       (DictationSettings.load(), "Chinese")]:
                QwenDictationEngine(settings).load()
                self.assertEqual(adapter.return_value.build_model.call_args.args[0].language, expected)
        self.assertEqual(DictationSettings.load().idle_unload_seconds, 1200)

    @unittest.skipUnless(os.name == "nt", "Windows tray")
    def test_tray_runs_separate_pythonw_without_dictation_events(self):
        host = WindowsHost(Mock(), Mock(), Mock())
        with patch("subprocess.Popen") as launch:
            icon = host._build_pystray_icon()
            item = next(item for item in icon.menu.items if item.text == "实时字幕")
            item(icon)
            command = launch.call_args.args[0]
            self.assertEqual(Path(command[0]).name, "pythonw.exe")
            self.assertEqual(command[1:], ["-m", "zh_asr.live_caption"])
            self.assertTrue(host._events.empty())
