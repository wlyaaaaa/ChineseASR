from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from zh_asr import caption_audio, live_caption as live, wasapi_loopback as wasapi
from zh_asr.config import project_root
from zh_asr.dictation import DictationSettings, QwenDictationEngine
from zh_asr.dictation_windows import WindowsHost


class _CapturingStringIO(io.StringIO):
    def __init__(self):
        super().__init__()
        self.captured = ""

    def close(self):
        if not self.closed:
            self.captured = self.getvalue()
        super().close()


class _FakeOverlayProcess:
    """In-memory fake subprocess for deterministic JSONL bridge tests."""

    def __init__(self, inbound_lines):
        self.stdout = io.StringIO("\n".join(inbound_lines) + ("\n" if inbound_lines else ""))
        self.stdin = _CapturingStringIO()
        self._code = None

    def poll(self):
        return self._code

    def wait(self, timeout=None):
        self._code = 0
        return 0

    def terminate(self):
        self._code = 0

    def kill(self):
        self._code = 0

    def sent_messages(self):
        raw = self.stdin.captured if self.stdin.closed else self.stdin.getvalue()
        return [json.loads(line) for line in raw.splitlines() if line.strip()]


class CaptionTests(unittest.TestCase):
    def bridge(self, *, session=None):
        sent = []
        sess = session or caption_audio.Session()
        br = live.CaptionBridge(Mock(), sess, send_fn=sent.append)
        br.running = False
        return br, sent

    def test_copy_before_next_tick_includes_pending_lines_by_capture_time_once(self):
        br, sent = self.bridge()
        br.running = True
        br.session.results = deque([(19.9, "过期"), (20, "甲"), (199, "乙\n丙")])
        with patch.object(live.time, "monotonic", return_value=200):
            br.handle_command({"cmd": "copy_3min"}, now=200)
            self.assertFalse(br.session.results)
            self.assertEqual(sent[-1], {"type": "copy_result", "notice": "已复制", "text": "甲\n乙 丙"})
            br.handle_command({"cmd": "copy_3min"}, now=200)
        self.assertEqual([(s, t) for _, s, t in br.history], [(20, "甲"), (199, "乙 丙")])
        self.assertEqual(sent[-1], {"type": "copy_result", "notice": "已复制", "text": "甲\n乙 丙"})

    def test_drafts_coalesce_and_backlog_expires_by_capture_time(self):
        s = caption_audio.Session()
        stop, cancel = threading.Event(), threading.Event()
        audio = np.ones(6400, np.float32)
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
        br, sent = self.bridge()
        br.running = True
        s = br.session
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

        engine.load.side_effect, engine.transcribe.side_effect = load, decode
        with patch.object(caption_audio.time, "monotonic", return_value=-3) as now, \
                patch.object(caption_audio, "CaptionEngine", return_value=engine):
            submit(audio, False)
            now.return_value = 0
            s._expire(0)
            submit(np.zeros_like(audio))
            now.return_value = 1
            submit(np.pad(audio, (3200, 5760)))
            s.recognize()
            engine.transcribe.assert_called_once()
            self.assertFalse(s.spans)
            self.assertFalse(s.results)
            br.update_skip_notice(13)
            self.assertIn("跳过", br.skip_notice)
            self.assertIn("2.0秒", br.skip_notice)
            s.results.append((13, "新一句"))
            br.handle_command({"cmd": "copy_3min"}, now=13)
            self.assertEqual(sent[-1], {"type": "copy_result", "notice": "已复制", "text": "新一句"})
            self.assertEqual([(st, tx) for _, st, tx in br.history], [(13, "新一句")])
            br.update_skip_notice(22)
            self.assertFalse(br.skip_notice)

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

    def test_draft_replaced_then_finalized_in_process_without_spawn_or_dictation_lock(self):
        engine = Mock(is_ready=True)
        engine.transcribe.side_effect = lambda audio: audio
        s = caption_audio.Session(engine_factory=lambda _: engine)
        s.capture = lambda *_: None

        def wait(predicate):
            end = time.monotonic() + 3
            while not predicate() and time.monotonic() < end:
                time.sleep(.01)
            self.assertTrue(predicate())

        def send(text, final):
            s.submit(text, 0, final, s.stop, s.cancel)

        with patch("zh_asr.dictation_windows._WinApi.named_mutex_exists", return_value=True) as busy, \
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
        audio = np.zeros(6400, np.float32)
        with patch.dict("sys.modules", sherpa_onnx=sherpa, torch=None, funasr=None), \
                patch("zh_asr.gpu_broker.GpuBrokerLease.__enter__") as lease, \
                patch.object(Path, "is_file", return_value=True):
            engine = caption_audio.CaptionEngine(caption_audio.Session().settings)
            self.assertFalse(engine.is_ready)
            engine.load(desktop=True)
            self.assertTrue(engine.is_ready)
            engine.activate()
            self.assertEqual(engine.transcribe(audio), "开会时间是9点。")
            engine.park()
            self.assertEqual(engine.transcribe(audio), "听写")
            engine.dispose()
            engine.dispose()
        lease.assert_not_called()
        self.assertIsNone(engine.wrapper)
        self.assertFalse(engine.is_ready)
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
        engine = Mock(is_ready=True)
        engine.transcribe.return_value = "已完成"
        engine.dispose.side_effect = lambda: setattr(engine, "is_ready", False)
        engine.load.side_effect = lambda: setattr(engine, "is_ready", True)
        s = caption_audio.Session(engine_factory=lambda _: engine)
        s.settings = replace(s.settings, idle_unload_seconds=.1)

        def capture(stop, cancel):
            s.submit("已完成", 0, True, stop, cancel)

        s.capture = capture
        try:
            s.start()
            end = time.monotonic() + 3
            while not engine.dispose.called and time.monotonic() < end:
                time.sleep(.01)
            engine.dispose.assert_called_once()
            engine.transcribe.assert_called_once()
            self.assertEqual([x[1] for x in s.results], ["已完成"])
            engine.transcribe.return_value = "下一句"
            s.submit("下一句", 0, True, s.stop, s.cancel)
            while len(s.results) < 2 and time.monotonic() < end:
                time.sleep(.01)
            engine.load.assert_called_once()
            self.assertEqual([x[1] for x in s.results], ["已完成", "下一句"])
        finally:
            s.close()
            s.worker.join(3)

    def test_only_explicit_copy_returns_recent_capture_times_in_order(self):
        items = live.History([(1, 19.9, "过期"), (2, 20, "甲"), (3, 130, "乙"), (4, 198, "丙")])
        self.assertEqual(items.copy_text(200), ("已复制", "甲\n乙\n丙"))
        self.assertEqual(len(items), 3)
        self.assertEqual(items.copy_text(379), ("暂无字幕", ""))
        self.assertFalse(items)

    def test_loopback_packets_resampled_at_400ms_cadence_and_silence_ignored(self):
        for rate in (44100, 192000):
            t = np.arange(rate) / rate
            voice = sum(.03 / h * np.sin(2 * np.pi * 120 * h * t) for h in (1, 2, 3))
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
                    # 20 frames * 320 samples/frame = 6400 samples (400 ms draft cadence)
                    self.assertEqual(len(updates[0][0]), 6400)
                    self.assertTrue(updates[-1][2])
                else:
                    self.assertFalse(updates)
                self.assertEqual(len(clips), int(audible))
                if audible:
                    self.assertLessEqual(len(clips[0]), 32000)
                    self.assertGreaterEqual(len(clips[0]), 16000)
                    self.assertEqual(len(clips[0]) % 320, 0)

    def test_wasapi_init_com_tolerates_rpc_e_changed_mode_without_co_uninitialize(self):
        fake_ole = Mock()
        fake_ole.CoInitializeEx.return_value = wasapi.RPC_E_CHANGED_MODE
        with patch.object(wasapi.c, "windll", Mock(ole32=fake_ole)):
            with ExitStack() as stack:
                wasapi._init_com(stack)
            fake_ole.CoUninitialize.assert_not_called()

        # S_OK registers CoUninitialize
        fake_ole2 = Mock()
        fake_ole2.CoInitializeEx.return_value = 0
        with patch.object(wasapi.c, "windll", Mock(ole32=fake_ole2)):
            with ExitStack() as stack:
                wasapi._init_com(stack)
            fake_ole2.CoUninitialize.assert_called_once()

        # Other negative HRESULT raises OSError
        fake_ole3 = Mock()
        fake_ole3.CoInitializeEx.return_value = -2147024882  # E_OUTOFMEMORY
        with patch.object(wasapi.c, "windll", Mock(ole32=fake_ole3)):
            with self.assertRaises(OSError):
                with ExitStack() as stack:
                    wasapi._init_com(stack)

    def test_wasapi_decode_mix_samples_supports_float32_pcm16_pcm24_pcm32(self):
        # Float32 stereo -> mono average
        f32 = struct.pack("<ffff", 0.5, -0.5, 0.25, 0.75)
        out_f32 = wasapi.decode_mix_samples(f32, 2, 2, wasapi.WAVE_FORMAT_IEEE_FLOAT, 32)
        np.testing.assert_allclose(out_f32, [0.0, 0.5], atol=1e-6)

        # PCM16 stereo: [16384, 16384] -> 0.5, [-32768, 0] -> -0.5
        pcm16 = struct.pack("<hhhh", 16384, 16384, -32768, 0)
        out_16 = wasapi.decode_mix_samples(pcm16, 2, 2, wasapi.WAVE_FORMAT_PCM, 16)
        np.testing.assert_allclose(out_16, [0.5, -0.5], atol=1e-4)

        # PCM24 mono: +0.5 (4194304 = 0x400000) and -1.0 (-8388608 = 0x800000)
        pcm24 = bytes([0x00, 0x00, 0x40, 0x00, 0x00, 0x80])
        out_24 = wasapi.decode_mix_samples(pcm24, 2, 1, wasapi.WAVE_FORMAT_PCM, 24)
        np.testing.assert_allclose(out_24, [0.5, -1.0], atol=1e-6)

        # PCM32 mono: +0.5 and -0.5
        pcm32 = struct.pack("<ii", 1 << 30, -(1 << 30))
        out_32 = wasapi.decode_mix_samples(pcm32, 2, 1, wasapi.WAVE_FORMAT_PCM, 32)
        np.testing.assert_allclose(out_32, [0.5, -0.5], atol=1e-6)

        # Unsupported format raises OSError
        with self.assertRaises(OSError):
            wasapi.decode_mix_samples(b"\x00\x00", 1, 1, 6, 8)

    def test_capture_catches_non_oserror_logs_and_recovers(self):
        session = caption_audio.Session()
        stop = threading.Event()
        attempts = 0
        statuses = []

        @contextmanager
        def flaky_loopback():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("unexpected COM glitch")
            stop.set()
            yield "speaker", 16000, 1, lambda: None, lambda: False

        def record_wait(seconds):
            statuses.append(session.audio_status)

        with patch.object(caption_audio, "loopback", flaky_loopback), \
                patch.object(stop, "wait", side_effect=record_wait), \
                patch.object(caption_audio.logging, "exception") as log_exc:
            session.capture(stop, threading.Event())

        self.assertEqual(attempts, 2)
        self.assertEqual(statuses, ["播放设备采集异常，正在重试…"])
        log_exc.assert_called_once()

    def test_muted_endpoint_surfaces_status_and_clears_when_unmuted(self):
        session = caption_audio.Session()
        stop = threading.Event()
        muted_flag = [True]
        calls = [0]

        def read():
            calls[0] += 1
            if calls[0] == 1:
                self.assertEqual(session.audio_status, "系统已静音")
                muted_flag[0] = False
                return None
            stop.set()
            return None

        read.is_muted = lambda: muted_flag[0]
        clock = Mock()
        clock.monotonic.side_effect = [0.0, 0.0, 1.5, 1.5, 3.0, 3.0]
        with patch.object(caption_audio, "time", clock):
            list(caption_audio.phrases(session, stop, 16000, read, lambda: False))
        self.assertEqual(session.audio_status, "")

    def test_requirements_dictation_includes_soxr(self):
        text = (project_root() / "requirements-dictation.txt").read_text(encoding="utf-8")
        self.assertTrue(any(line.strip().lower().startswith("soxr") for line in text.splitlines()))

    def test_replay_keeps_120_seconds_and_crops_two_second_handles_at_both_ends(self):
        session, stop = caption_audio.Session(), threading.Event()
        audio = np.arange(6100 * 320, dtype=np.float32)
        for frame in audio.reshape(-1, 320):
            session.record(frame, 1, stop)
        self.assertEqual(len(session.frames), 6000)
        now = time.monotonic()
        session.spans = {now - 4: (0, 100), now - 3: (90, 150), now - 2: (430, 531),
                         now - 1: (6000, 6100), now - 121: (1, 250)}
        self.assertIsNone(session.clip(now - 4))
        self.assertIsNone(session.clip(now - 121))
        np.testing.assert_array_equal(session.clip(now - 3), audio[100 * 320:250 * 320])
        np.testing.assert_array_equal(session.clip(now - 2), audio[330 * 320:631 * 320])
        np.testing.assert_array_equal(session.clip(now - 1), audio[5900 * 320:])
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
        s.spans = {now - 2: (0, 50), now - 1: (200, 300)}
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

    def test_bridge_jsonl_replay_switch_stop_and_auto_finish(self):
        s = self.replay_session()
        first, second = list(s.spans.keys())
        s.results = deque([(first, "甲"), (second, "乙")])
        br, sent = self.bridge(session=s)
        br.running = True
        sd = Mock()
        sd.query_devices.return_value = {"default_samplerate": 16000}

        with patch.dict("sys.modules", sounddevice=sd):
            state = br.push_state(force=True)
            self.assertEqual([i["text"] for i in state["items"]], ["甲", "乙"])
            self.assertTrue(all(i["replayable"] for i in state["items"]))
            first_id, second_id = state["items"][0]["id"], state["items"][1]["id"]

            # Click first sentence -> starts replay
            br.handle_command({"cmd": "replay", "id": first_id})
            self.assertEqual(s.playing, first)
            self.assertEqual(sent[-1]["replaying_id"], first_id)

            # Click second sentence -> switches replay
            br.handle_command({"cmd": "replay", "id": second_id})
            self.assertEqual(s.playing, second)
            self.assertEqual(sent[-1]["replaying_id"], second_id)
            np.testing.assert_array_equal(sd.play.call_args.args[0], s.clip(second))

            # Explicit stop_replay -> stops cleanly
            br.handle_command({"cmd": "stop_replay"})
            self.assertIsNone(s.playing)
            self.assertIsNone(sent[-1]["replaying_id"])

            # Start again and auto-finish when audio stream stops
            br.handle_command({"cmd": "replay", "id": first_id})
            self.assertEqual(s.playing, first)
            sd.get_stream.return_value.active = False
            br.push_state()
            self.assertIsNone(s.playing)
            self.assertIsNone(sent[-1]["replaying_id"])

    def test_bridge_run_handles_jsonl_commands_and_closes_cleanly(self):
        s = self.replay_session()
        stamp = next(iter(s.spans))
        s.results = deque([(stamp, "第一句")])
        switch = Mock()
        switch.close_requested.return_value = False
        proc = _FakeOverlayProcess([
            json.dumps({"cmd": "ready"}),
            json.dumps({"cmd": "copy_3min"}),
            json.dumps({"cmd": "close"}),
        ])
        br = live.CaptionBridge(switch, s, poll_interval=0.01)
        br.run(process=proc)

        outbound = proc.sent_messages()
        types = [m["type"] for m in outbound]
        self.assertIn("state", types)
        self.assertIn("copy_result", types)
        copy_msg = next(m for m in outbound if m["type"] == "copy_result")
        self.assertEqual(copy_msg["notice"], "已复制")
        self.assertEqual(copy_msg["text"], "第一句")
        self.assertTrue(s.quit.is_set())
        switch.close.assert_called_once_with()

    def test_bridge_close_waits_for_overlay_exit_before_releasing_switch(self):
        order = []
        session = caption_audio.Session()
        orig_session_close = session.close

        def tracked_session_close():
            order.append("session.close")
            orig_session_close()

        session.close = tracked_session_close
        switch = Mock()
        switch.close_requested.side_effect = [False, True]
        switch.close.side_effect = lambda: order.append("switch.close")

        proc = _FakeOverlayProcess([])
        orig_wait = proc.wait

        def tracked_wait(timeout=None):
            order.append("proc.wait")
            return orig_wait(timeout=timeout)

        proc.wait = tracked_wait
        br = live.CaptionBridge(switch, session, poll_interval=0.01)
        br.run(process=proc)

        self.assertEqual(order, ["session.close", "proc.wait", "switch.close"])

    @unittest.skipUnless(os.name == "nt" and live.OVERLAY_EXE.is_file(), "Built WPF overlay required")
    def test_real_overlay_headless_protocol_round_trip(self):
        import subprocess
        s = self.replay_session()
        stamp = next(iter(s.spans))
        s.results = deque([(stamp, "跨进程协议验证")])
        sd = Mock()
        sd.query_devices.return_value = {"default_samplerate": 16000}
        sd.get_stream.return_value = Mock(active=True)
        proc = subprocess.Popen(
            [str(live.OVERLAY_EXE), "--headless-protocol-test"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            ready = json.loads(proc.stdout.readline())
            self.assertEqual(ready, {"cmd": "ready"})

            def emit(payload):
                proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                proc.stdin.flush()

            br = live.CaptionBridge(Mock(), s, send_fn=emit)
            br.running = True
            with patch.dict("sys.modules", sounddevice=sd):
                state = br.push_state(force=True)
                item_id = state["items"][0]["id"]
                emit({"test_action": "copy_3min"})
                copy_cmd = json.loads(proc.stdout.readline())
                self.assertEqual(copy_cmd, {"cmd": "copy_3min"})
                br.handle_command(copy_cmd)

                emit({"test_action": "replay", "id": item_id})
                replay_cmd = json.loads(proc.stdout.readline())
                self.assertEqual(replay_cmd, {"cmd": "replay", "id": item_id})
                br.handle_command(replay_cmd)

                emit({"test_action": "dump"})
                dump = json.loads(proc.stdout.readline())
                self.assertEqual(dump["cmd"], "state_dump")
                self.assertEqual(dump["snapshot"]["theme"], "light")
                self.assertEqual(dump["snapshot"]["opacity"], 85)
                self.assertFalse(dump["snapshot"]["stroke"])
                self.assertEqual(dump["snapshot"]["copy_notice"], "已复制")
                self.assertEqual(dump["snapshot"]["replaying_id"], item_id)

                emit({"test_action": "stop_replay"})
                stop_cmd = json.loads(proc.stdout.readline())
                br.handle_command(stop_cmd)
                self.assertIsNone(s.playing)

                emit({"test_action": "close"})
                close_cmd = json.loads(proc.stdout.readline())
                self.assertFalse(br.handle_command(close_cmd))
            proc.stdin.close()
            self.assertEqual(proc.wait(timeout=5), 0)
        finally:
            s.close()
            for stream in (proc.stdin, proc.stdout):
                if stream is not None and not stream.closed:
                    stream.close()
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=3)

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

    def test_pause_discards_inflight_and_releases_stream_then_resume(self):
        closed, in_flight, finish = threading.Event(), threading.Event(), threading.Event()
        engine = Mock(is_ready=True)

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

        def one(session, stop, *args):
            yield np.ones(16000, np.float32), 0, True
            stop.wait(3)

        s = caption_audio.Session(engine_factory=lambda _: engine)
        br, sent = self.bridge(session=s)
        with patch.object(caption_audio, "loopback", stream), patch.object(caption_audio, "phrases", one):
            try:
                br.handle_command({"cmd": "resume"})
                self.assertTrue(in_flight.wait(5))
                stamp = time.monotonic()
                br.session.results.extend([(stamp - 181, "过期"), (stamp, "已完成")])
                br.handle_command({"cmd": "pause"}, now=stamp)
                self.assertEqual([(st, tx) for _, st, tx in br.history], [(stamp, "已完成")])
                br.handle_command({"cmd": "copy_3min"}, now=stamp)
                self.assertEqual(sent[-1], {"type": "copy_result", "notice": "已复制", "text": "已完成"})
                self.assertTrue(closed.wait(1))
                self.assertFalse(br.session.results)
                engine.transcribe.side_effect = ["本轮"]
                br.handle_command({"cmd": "resume"})
                finish.set()
                deadline = time.monotonic() + 3
                while not br.session.results and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertEqual([text for _, text in br.session.results], ["本轮"])
                br.handle_command({"cmd": "copy_3min"}, now=time.monotonic())
                self.assertEqual(sent[-1]["text"], "已完成\n本轮")
            finally:
                finish.set()
                br.session.close()
                br.session.worker.join(3)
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
