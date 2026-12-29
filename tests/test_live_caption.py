from collections import deque
from contextlib import contextmanager
from dataclasses import replace
import json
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


class CaptionTests(unittest.TestCase):
    def panel(self):
        panel = live.CaptionWindow.__new__(live.CaptionWindow)
        panel.switch = Mock()
        panel.paint, panel.root, panel.reset_timer = Mock(), Mock(), None
        panel.session, panel.running, panel.history = caption_audio.Session(), False, live.History()
        panel.skip_notice, panel.skip_seen, panel.skip_until = "", 0, 0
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

    def test_drafts_coalesce_and_backlog_expires_by_capture_time(self):
        s = caption_audio.Session()
        stop, cancel = threading.Event(), threading.Event()
        audio = np.ones(9600)
        with patch.object(caption_audio.time, "monotonic", return_value=10) as now:
            s.submit(audio, 0, True, stop, cancel)
            now.return_value = 12.4
            s.submit(audio, 0, False, stop, cancel)
            self.assertEqual(len(s.pending), 2)
            now.return_value = 12.6
            s.submit(audio, 0, False, stop, cancel)
            self.assertEqual([job[0] for job in s.pending], [12.6])
            self.assertNotIn(12.6, s.spans)
            s.submit(audio, 0, True, stop, cancel)
            self.assertEqual(len(s.pending), 1)
            self.assertIn(12.6, s.spans)

    def test_expired_speech_is_reported_once_outside_copy_and_replay(self):
        panel = self.panel()
        panel.running = True
        s = panel.session
        s.stop, s.cancel, s.results = threading.Event(), threading.Event(), deque()
        audio = np.ones(16000, np.float32)
        engine = Mock(is_ready=False)
        def submit(samples, final=True):
            s.submit(samples, 0, final, s.stop, s.cancel)
        def load():
            now.return_value = 9.31
            engine.is_ready = True
            submit(audio)
        def decode(*args, **kwargs):
            now.return_value += 3
            s.quit.set()
            return "太迟"
        engine.load.side_effect, engine.transcribe_ready.side_effect = load, decode
        with patch.object(caption_audio.time, "monotonic", return_value=-3) as now, \
                patch.object(caption_audio, "ProcessDictationEngine", return_value=engine):
            submit(audio, False)
            now.return_value = 0
            s._expire(0)
            submit(np.zeros_like(audio))
            now.return_value = 1
            submit(np.pad(audio, (3200, 5760)))
            s.recognize()
            engine.transcribe_ready.assert_called_once()
            self.assertFalse(s.spans)
            self.assertFalse(s.results)
            panel.update_skip_notice(13)
            self.assertIn("跳过", panel.skip_notice)
            self.assertIn("2.0秒", panel.skip_notice)
            s.results.append((13, "新一句"))
            panel.copy()
            panel.root.clipboard_append.assert_called_once_with("新一句")
            self.assertEqual(list(panel.history), [(13, "新一句")])
            panel.update_skip_notice(22)
            self.assertFalse(panel.skip_notice)

    @unittest.skipUnless(os.name == "nt", "Windows named events")
    def test_toggle_waits_for_close_event_after_mutex(self):
        api, name = live._WinApi(), rf"Local\CaptionTest.{os.getpid()}"
        host = live.CaptionSwitch(api, name)
        self.assertTrue(host.owner.acquire())
        self.addCleanup(host.owner.release)
        self.addCleanup(host.close)
        def publish(_):
            host.event = api.create_quit_event(host.name)
        with patch.object(live.time, "sleep", side_effect=publish) as wait:
            self.assertFalse(live.CaptionSwitch(api, name).toggle())
        wait.assert_called_once()
        self.assertTrue(host.close(if_requested=True))

    @unittest.skipUnless(os.name == "nt", "Windows named events")
    def test_two_toggles_before_poll_cancel_and_next_press_can_reopen(self):
        api, name = live._WinApi(), rf"Local\CaptionTest.{os.getpid()}"
        host = live.CaptionSwitch(api, name)
        self.addCleanup(host.close)
        self.assertTrue(host.toggle())
        for _ in range(2):
            self.assertFalse(live.CaptionSwitch(api, name).toggle())
        self.assertFalse(host.close(if_requested=True))
        self.assertFalse(live.CaptionSwitch(api, name).toggle())
        self.assertTrue(host.close(if_requested=True))
        self.assertTrue(host.toggle())
        self.assertFalse(host.close(if_requested=True))

    def test_draft_replaced_then_finalized_once_even_during_dictation(self):
        s, engine = caption_audio.Session(), Mock(is_ready=True)
        s.capture = lambda *_: None
        engine.transcribe_ready.side_effect = lambda audio, **_: audio

        def wait(predicate):
            end = time.monotonic() + 3
            while not predicate() and time.monotonic() < end:
                time.sleep(.01)
            self.assertTrue(predicate())

        def send(text, final):
            s.submit(text, 0, final, s.stop, s.cancel)

        with patch.object(caption_audio, "ProcessDictationEngine", return_value=engine), \
                patch("zh_asr.dictation_windows._WinApi.named_mutex_exists", return_value=True) as busy, \
                patch("urllib.request.urlopen") as request:
            try:
                s.start()
                for draft in ["今天", "今天天气"]:
                    send(draft, False)
                    wait(lambda: s.preview == draft)
                    self.assertFalse(s.results)
                for i, final in enumerate(["今天天气好", "明天呢"], 1):
                    send(final, True)
                    wait(lambda: len(s.results) == i)
                    self.assertFalse(s.preview)
                self.assertEqual([text for _, text in s.results], ["今天天气好", "明天呢"])
                engine.park.assert_not_called()
                busy.assert_not_called()
                request.assert_not_called()
            finally:
                s.close()
                s.worker.join(3)
            engine.dispose.assert_called_once()

    def test_cpu_caption_worker_decodes_separate_streams_without_torch_or_gpu_lease(self):
        sherpa = Mock()
        build = sherpa.OfflineRecognizer.from_sense_voice
        model = build.return_value
        first, second = Mock(), Mock()
        model.create_stream.side_effect = [first, second]
        first.result.text, second.result.text = "開會時間是9點。", "聽寫"
        audio = np.zeros(9600, np.float32)
        with patch.dict("sys.modules", sherpa_onnx=sherpa, torch=None, funasr=None), \
                patch("zh_asr.gpu_broker.GpuBrokerLease.__enter__") as lease, \
                patch.object(Path, "is_file", return_value=True):
            engine = caption_audio.CaptionEngine(caption_audio.Session().settings)
            engine.load(desktop=True)
            engine.activate()
            self.assertEqual(engine.transcribe(audio), "开会时间是9点。")
            engine.park()
            self.assertEqual(engine.transcribe(audio), "听写")
            engine.dispose()
            engine.dispose()
        lease.assert_not_called()
        self.assertIsNone(engine.wrapper)
        build.assert_called_once_with(model=str(caption_audio.MODEL_DIR / "model.int8.onnx"),
                                      tokens=str(caption_audio.MODEL_DIR / "tokens.txt"),
                                      provider="cpu", num_threads=4, language="auto", use_itn=True)
        for stream in (first, second):
            stream.accept_waveform.assert_called_once_with(16000, audio)
            model.decode_stream.assert_any_call(stream)

    def test_missing_caption_files_give_a_repair_command_before_native_load(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(caption_audio, "MODEL_DIR", Path(directory)), \
                patch.dict("sys.modules", sherpa_onnx=None):
            engine = caption_audio.CaptionEngine(caption_audio.Session().settings)
            for name in ("tokens.txt", "model.int8.onnx"):
                path = Path(directory) / name
                path.touch()
                with self.assertRaisesRegex(FileNotFoundError, "download-models.*caption"):
                    engine.load()
                path.unlink()

    def test_idle_unload_does_not_retry_delivered_text_and_next_phrase_reloads(self):
        s, engine = caption_audio.Session(), Mock(is_ready=True)
        s.settings = replace(s.settings, idle_unload_seconds=.1)
        engine.transcribe_ready.return_value = "已完成"
        engine.dispose.side_effect = lambda: setattr(engine, "is_ready", False)
        engine.load.side_effect = lambda: setattr(engine, "is_ready", True)
        def capture(stop, cancel):
            s.submit("已完成", 0, True, stop, cancel)
        s.capture = capture
        with patch.object(caption_audio, "ProcessDictationEngine", return_value=engine):
            try:
                s.start()
                end = time.monotonic() + 3
                while not engine.dispose.called and time.monotonic() < end:
                    time.sleep(.01)
                engine.dispose.assert_called_once()
                engine.transcribe_ready.assert_called_once()
                self.assertEqual([x[1] for x in s.results], ["已完成"])
                engine.transcribe_ready.return_value = "下一句"
                s.submit("下一句", 0, True, s.stop, s.cancel)
                while len(s.results) < 2 and time.monotonic() < end:
                    time.sleep(.01)
                engine.load.assert_called_once()
                self.assertEqual([x[1] for x in s.results], ["已完成", "下一句"])
            finally:
                s.close()
                s.worker.join(3)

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
            panel = self.panel()
            panel.session, panel.size = Mock(), 23
            panel.defaults = live.defaults(screen)
            panel.geometry = lambda: (-940, 50, 800, 260)
            panel.history = live.History([(120, "正文")])
            with patch.object(live, "PREFS", path):
                panel.close()
            panel.session.close.assert_called_once()
            panel.switch.close.assert_called_once()
            self.assertEqual(live.placement(path, [screen, secondary]), (-940, 50, 800, 260, 23))
            self.assertEqual(live.placement(path, [screen]), (560, 684, 800, 260, 23))
            self.assertNotIn("正文", path.read_text(encoding="utf-8"))

    def test_unversioned_geometry_migrates_to_primary_and_scales(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "caption.json"
            path.write_text("[1778,1336,1070,372,21]")
            primary = _DisplayMonitor("a", "main", 0, 0, 2880, 1740, True)
            laptop = _DisplayMonitor("b", "1080p", -1920, 0, 1920, 1080)
            self.assertEqual(live.placement(path, [laptop, primary]), (792, 1404, 1296, 240, 28))
            panel = self.panel()
            panel.session = Mock()
            panel.defaults = live.defaults(primary)
            panel.size = 28
            panel.geometry = lambda: panel.defaults[:4]
            with patch.object(live, "PREFS", path):
                panel.close()
            self.assertEqual(json.loads(path.read_text())["v"], 2)
            self.assertEqual(live.placement(path, [laptop]), (-1392, 744, 864, 240, 21))

    def test_control_zoom_keys_and_wheel_do_not_scroll(self):
        panel = self.panel()
        panel.font, panel.fit, panel.body = Mock(), Mock(), Mock()
        panel.defaults = (792, 1404, 1296, 240, 28)
        panel.size = 28
        panel.size_timer = None
        for key, expected in [("minus", 26), ("equal", 28), ("plus", 30),
                              ("KP_Add", 32), ("KP_Subtract", 30), ("0", 28)]:
            self.assertEqual(panel.key_zoom(SimpleNamespace(keysym=key, keycode=0)), "break")
            self.assertEqual(panel.size, expected)
        self.assertEqual(panel.scroll(SimpleNamespace(state=4, delta=-120)), "break")
        self.assertEqual(panel.size, 26)
        panel.body.yview_scroll.assert_not_called()
        panel.zoom(50)
        self.assertEqual(panel.size, 56)
        panel.zoom(-60)
        self.assertEqual(panel.size, 16)
        for code, expected in [(107, 18), (109, 16), (187, 18), (189, 16), (48, 28)]:
            panel.key_zoom(SimpleNamespace(keycode=code))
            self.assertEqual(panel.size, expected)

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
                updates = list(caption_audio.phrases(session, stop, rate, read, lambda: False))
                clips = [audio for audio, _, final in updates if final]
                if audible:
                    self.assertFalse(updates[0][2])
                    self.assertEqual(len(updates[0][0]), 9600)
                    self.assertTrue(updates[-1][2])
                else:
                    self.assertFalse(updates)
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

    def test_capture_window_accounts_for_the_quiet_cut_before_the_phrase_limit(self):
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
            sd.query_devices.return_value = {"default_samplerate": 48000}
            stamp = next(iter(s.spans))
            with patch.dict("sys.modules", sounddevice=sd):
                s.replay(stamp)
                getattr(s, action)()
                s.record(np.ones(320, np.float32), time.monotonic(), s.stop)
            self.assertFalse(s.frames)
            self.assertIsNone(s.clip(stamp))
            self.assertIsNone(s.playing)
            self.assertEqual(sd.play.call_args.args[1], 48000)
            self.assertEqual(len(sd.play.call_args.args[0]), 150 * 320 * 3)
            sd.get_stream.return_value.abort.assert_called_once()
            sd.get_stream.return_value.close.assert_called_once()

    def test_playback_device_failure_does_not_leave_capture_muted(self):
        s, sd = self.replay_session(), Mock()
        sd.query_devices.return_value = {"default_samplerate": 16000}
        sd.play.side_effect = OSError("output disconnected")
        with patch.dict("sys.modules", sounddevice=sd):
            s.replay(next(iter(s.spans)))
        self.assertIsNone(s.playing)
        self.assertLessEqual(s.muted_until, time.monotonic() + .3)

    def test_replay_discards_mixer_packets_and_reopens_only_after_tail_guard(self):
        s, sd = self.replay_session(), Mock()
        sd.query_devices.return_value = {"default_samplerate": 16000}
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
        sd.query_devices.return_value = {"default_samplerate": 16000}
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
        def recognize(_, **kwargs):
            in_flight.set()
            finish.wait(3)
            return "上一轮"
        engine.transcribe_ready.side_effect = recognize
        @contextmanager
        def stream():
            try:
                yield "speaker", 48000, 2, None, None
            finally:
                closed.set()
        def one(settings, stop, *args):
            yield np.ones(16000, np.float32), 0, True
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
                engine.transcribe_ready.side_effect = ["本轮"]
                panel.toggle()
                finish.set()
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
            engine.park.assert_not_called()
            engine.dispose.assert_called_once()

    def test_caption_model_does_not_override_dictation_settings(self):
        settings = caption_audio.Session().settings
        self.assertEqual((settings.engine, settings.language, settings.max_chunk_sec), ("sensevoice", "auto", 3.5))
        with patch("zh_asr.adapters.get_adapter") as adapter, patch("zh_asr.pipeline.prepare_model_env"):
            QwenDictationEngine(DictationSettings.load()).load()
            spec = adapter.return_value.build_model.call_args.args[0]
            self.assertEqual((spec.name, spec.language), ("qwen3-asr-1.7b", "Chinese"))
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
