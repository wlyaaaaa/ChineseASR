from __future__ import annotations

import os
import queue
import threading
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path
import json

import numpy as np

from zh_asr.dictation import (
    DictationController, DictationSettings, PauseSegmenter, QwenDictationEngine, Recording, main,
    resample_audio,
)
from zh_asr.gpu_broker import GpuBrokerConflict, GpuBrokerLease
from zh_asr.dictation_windows import InsertionResult


class FakeHost:
    def __init__(self, results=()):
        self.results = iter(results)
        self.current_target = "original-focus"
        self.attempts = []
        self.insertions = []
        self.messages = []
        self.states = []
        self.last_text = ""
        self.visible = False
        self.callbacks = queue.Queue()
        self.busy = False

    def insert_text(self, text, *, cancelled=None):
        self.attempts.append(text)
        result = next(self.results, InsertionResult.INSERTED)
        if result is InsertionResult.INSERTED:
            self.insertions.append((text, self.current_target))
        return result

    def show(self, status, detail="", **kwargs):
        self.messages.append((status, detail))
        self.states.append((status, kwargs))

    def set_last_text(self, text):
        self.last_text = text

    def open_panel(self):
        self.visible = True

    @property
    def panel_visible(self):
        return self.visible

    def hide_panel(self):
        self.visible = False

    def set_busy(self, value):
        self.busy = value

    def post_to_ui(self, callback):
        self.callbacks.put(callback)

    def pump(self):
        while not self.callbacks.empty():
            self.callbacks.get_nowait()()


class FakeEngine:
    def __init__(self, texts):
        self.texts = iter(texts)
        self.before_return = lambda: None

    def activate(self):
        pass

    def transcribe(self, audio):
        self.before_return()
        return next(self.texts)


def recording_with_chunks(count=2):
    recording = Recording(queue.Queue(), threading.Event(), threading.Event())
    for _ in range(count):
        recording.chunks.put(np.ones(1600, dtype=np.float32))
    recording.chunks.put(None)
    recording.stopped.set()
    return recording


class DictationTests(unittest.TestCase):
    def test_delivery_history_keeps_a_gap_and_resets_without_replaying(self):
        host = FakeHost([InsertionResult.INSERTED, InsertionResult.TEMPORARILY_UNAVAILABLE,
                         InsertionResult.INSERTED])
        controller = DictationController(host, DictationSettings(), FakeEngine(["甲", "乙二", "丙"]))
        recording = controller.recording = recording_with_chunks(3)
        controller._recognize(recording)
        snapshot = controller.deliveries
        self.assertEqual([(d.start, d.end, d.status) for d in snapshot],
                         [(0, 1, "delivered"), (1, 3, "undelivered"), (3, 4, "delivered")])
        self.assertEqual(host.last_text, "甲乙二丙")
        self.assertEqual([text for text, _ in host.insertions], ["甲", "丙"])
        self.assertEqual(host.attempts, ["甲", "乙二", "丙"])
        with self.assertRaises(AttributeError):
            snapshot[1].status = "delivered"
        recording.capture_finished.set()
        recording.recognition_finished.set()
        controller._recording_finished(recording)
        self.assertEqual(controller.deliveries, snapshot)
        with patch.object(controller, "_schedule_microphone_open_timeout"):
            controller.toggle()
        self.assertEqual(controller.deliveries, ())
        self.assertEqual(host.last_text, "甲乙二丙")

    def test_first_phrase_clock_includes_capture_before_open_returns_and_stop_tail(self):
        for tail in (False, True):
            with patch("zh_asr.dictation.time") as clock, self.assertLogs("zh_asr.dictation", "INFO") as logs:
                clock.monotonic_ns.side_effect = [n * 1_000_000 for n in (11, 31, 51, 81)]
                host = FakeHost()
                controller = DictationController(host, DictationSettings(), FakeEngine(["私密正文", "后句"]))
                with patch.object(controller, "_schedule_microphone_open_timeout"):
                    controller.toggle_visibility(1_000_000)
                recording = controller.recording
                audio = np.ones((1600, 1), dtype=np.float32)
                recording.segmenter = SimpleNamespace(
                    feed=lambda samples: [] if tail else [samples, samples],
                    flush=lambda: audio[:, 0] if tail else None)
                controller._audio_callback(recording, audio, None)
                controller.stop()
                controller._recognize(recording)
            lines = [r.getMessage() for r in logs.records if "first_phrase" in r.msg]
            self.assertEqual(len(lines), 1)
            fields = dict(item.split("=") for item in lines[0].split()[2:])
            self.assertEqual([int(fields[k]) for k in ("trigger_ns", "capture_ns", "first_chunk_ns",
                                                       "model_ready_ns", "delivered_ns")],
                             [n * 1_000_000 for n in (1, 11, 31, 51, 81)])
            self.assertEqual([float(fields[k]) for k in ("open_ms", "segment_ms", "model_wait_ms",
                                                         "recognize_and_send_ms", "total_ms")],
                             [10, 20, 20, 30, 80])
            for text in ("私密正文", "后句"):
                self.assertNotIn(text, str(logs.output))
                self.assertNotIn(text, repr(controller.deliveries))

    def test_early_model_and_uncertain_first_send_do_not_claim_later_success(self):
        host = FakeHost([InsertionResult.FAILED, InsertionResult.INSERTED])
        controller = DictationController(host, DictationSettings(), FakeEngine(["疑句", "下一句"]))
        recording = recording_with_chunks()
        recording.trigger_ns, recording.capture_ns, recording.first_chunk_ns = 0, 10_000_000, 60_000_000
        with patch("zh_asr.dictation.time") as clock, self.assertLogs("zh_asr.dictation", "INFO") as logs:
            clock.monotonic_ns.side_effect = [30_000_000, 90_000_000]
            controller._recognize(recording)
        self.assertEqual([d.status for d in recording.deliveries], ["uncertain", "delivered"])
        line, = [r.getMessage() for r in logs.records if "first_phrase" in r.msg]
        self.assertIn("model_ready_ns=30000000 attempt_end_ns=90000000", line)
        self.assertIn("model_wait_ms=0.000", line)
        self.assertIn("recognize_and_send_ms=30.000", line)
        self.assertNotIn("delivered_ns", line)
        self.assertNotIn("疑句", str(logs.output))

    def test_interrupted_send_keeps_uncertain_range_without_logging_exception_text(self):
        host = FakeHost()
        engine = FakeEngine(["不可记录"])
        engine.load = engine.park = engine.dispose = lambda: None
        controller = DictationController(host, DictationSettings(), engine)
        recording = recording_with_chunks(1)
        controller.commands.put(recording)
        controller.commands.put(None)
        with patch.object(host, "insert_text", side_effect=RuntimeError("不可记录")), \
                self.assertLogs("zh_asr.dictation", "INFO") as logs:
            controller._worker()
        self.assertEqual(recording.deliveries[0].status, "uncertain")
        self.assertEqual(host.last_text, "不可记录")
        self.assertNotIn("不可记录", str(logs.output))

    def test_idle_worker_loads_only_for_recordings_and_reloads_after_expiry(self):
        host = FakeHost()
        engine = FakeEngine(["一", "二", "三"])
        released = threading.Event()
        calls = []
        engine.load = lambda: calls.append("load")
        engine.park = lambda: calls.append("park")
        engine.dispose = released.set
        controller = DictationController(host, DictationSettings(idle_unload_seconds=0.5), engine)
        controller.worker.start()
        try:
            for index in range(3):
                recording = recording_with_chunks(1)
                controller.commands.put(recording)
                self.assertTrue(recording.recognition_finished.wait(3))
                if index == 1:
                    self.assertTrue(released.wait(3))
            self.assertEqual(calls, ["load", "park", "park", "load", "park"])
            self.assertEqual([text for text, _ in host.insertions], ["一", "二", "三"])
        finally:
            controller.commands.put(None)
            controller.worker.join(3)

    @unittest.skipUnless(os.name == "nt", "Windows file change tracking")
    def test_weight_cache_rechecks_config_and_same_size_edit_with_restored_mtime(self):
        from zh_asr.dictation_cache import verify_weight
        from zh_asr.qwen_identity import _sha256_file
        with TemporaryDirectory() as directory:
            root = Path(directory)
            weight = root / "sample.safetensors"
            weight.write_bytes(b"good")
            expected = _sha256_file(weight)
            def check(config, digest=_sha256_file):
                return verify_weight(weight, expected, root, config, digest)
            self.assertEqual(check("a"), expected)
            self.assertEqual(check("a", lambda _: self.fail("unnecessary rehash")), expected)
            self.assertNotEqual(check("b", lambda _: "changed"), expected)
            stat = weight.stat()
            weight.write_bytes(b"edit")
            os.utime(weight, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            self.assertNotEqual(check("a"), expected)

    def test_capture_does_not_claim_ready_while_model_is_still_loading(self):
        host = FakeHost()
        controller = DictationController(host, DictationSettings(), FakeEngine([]))
        recording = Recording(queue.Queue(), threading.Event(), threading.Event())
        controller.recording = recording
        controller._capture_started(recording)
        self.assertEqual(host.messages[-1][0], "正在准备模型")
        controller.model_ready = True
        controller._capture_started(recording)
        self.assertEqual(host.messages[-1][0], "正在聆听")

    def test_start_command_reports_whether_an_existing_host_received_it(self):
        with patch("zh_asr.dictation_windows.request_existing_start", return_value=True):
            self.assertEqual(0, main(["--start"]))
        with patch("zh_asr.dictation_windows.request_existing_start", return_value=False):
            self.assertEqual(1, main(["--start"]))

    def test_monitor_targets_survive_microphone_preference(self):
        with TemporaryDirectory() as directory:
            config = Path(directory) / "dictation.yaml"
            config.write_text("panel_monitor_ids: [PHLC34B, MTT1337]\n", encoding="utf-8")
            preferences = Path(directory) / "preferences.json"
            preferences.write_text('{"input_device": "example microphone"}', encoding="utf-8")
            with patch("zh_asr.dictation.preferences_path", return_value=preferences):
                settings = DictationSettings.load(config).with_preferences()
            self.assertEqual(settings.panel_monitor_ids, ["PHLC34B", "MTT1337"])
            self.assertEqual(settings.input_device, "example microphone")

    def test_native_8khz_phrase_is_resampled_to_model_rate(self):
        source = np.linspace(-0.5, 0.5, 160, dtype=np.float32)
        converted = resample_audio(source, 8000, 16000)
        self.assertEqual(converted.dtype, np.float32)
        self.assertEqual(len(converted), 320)
        self.assertTrue(np.isfinite(converted).all())

    def test_invalid_monitor_target_configuration_is_rejected(self):
        with TemporaryDirectory() as directory:
            config = Path(directory) / "dictation.yaml"
            for value in ("PHLC34B", [], [None], [" "]):
                with self.subTest(value=value):
                    config.write_text(json.dumps({"panel_monitor_ids": value}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "panel_monitor_ids"):
                        DictationSettings.load(config)

    @staticmethod
    def assembly_segmenter(settings=None):
        # These tests check sample preservation and boundaries, not acoustics.
        detector = SimpleNamespace(is_speech=lambda frame: bool(np.any(frame)))
        return PauseSegmenter(settings or DictationSettings(), detector=detector)

    def test_hide_immediately_pauses_without_waiting_or_discarding_the_tail(self):
        host = FakeHost()
        controller = DictationController(host, DictationSettings(), FakeEngine([]))
        controller.toggle()
        recording = controller.recording
        controller.hide()
        self.assertFalse(host.visible)
        self.assertTrue(recording.stopped.is_set())
        self.assertFalse(recording.cancelled.is_set())
        self.assertFalse(controller.quit_event.is_set())
        self.assertEqual(controller.audio_commands.qsize(), 2)

    def test_hotkey_toggles_visibility_while_button_only_toggles_recording(self):
        host = FakeHost()
        controller = DictationController(host, DictationSettings(), FakeEngine([]))
        controller.toggle_visibility()
        first = controller.recording
        self.assertTrue(host.visible)
        self.assertFalse(first.stopped.is_set())
        controller.toggle()
        self.assertTrue(host.visible)
        self.assertTrue(first.stopped.is_set())
        controller.toggle_visibility()
        self.assertFalse(host.visible)
        self.assertFalse(controller.pending_start)
        controller.toggle_visibility()
        self.assertTrue(host.visible)
        self.assertTrue(controller.pending_start)
        first.capture_finished.set()
        first.recognition_finished.set()
        controller._recording_finished(first)
        self.assertIsNot(controller.recording, first)
        self.assertFalse(controller.recording.stopped.is_set())

    def test_cancel_during_open_closes_late_stream_without_starting_transcription(self):
        entered, release = threading.Event(), threading.Event()
        closed = []
        def open_late(*args, **kwargs):
            entered.set()
            release.wait(2)
            return SimpleNamespace(stop=lambda: closed.append("stop"), close=lambda: closed.append("close"))
        host = FakeHost()
        controller = DictationController(host, DictationSettings(), FakeEngine([]))
        with patch("zh_asr.dictation_audio.open_microphone", side_effect=open_late):
            controller.audio_worker.start()
            controller.toggle()
            self.assertTrue(entered.wait(1))
            controller.hide()
            release.set()
            controller.audio_commands.put(None)
            controller.audio_worker.join(2)
        host.pump()
        self.assertEqual(closed, ["stop", "close"])
        self.assertTrue(controller.commands.empty())
        self.assertIsNone(controller.recording)
        self.assertFalse(host.visible)

    def test_open_timeout_keeps_late_stream_out_of_recognition_and_closes_it(self):
        entered, release = threading.Event(), threading.Event()
        closed = []

        def open_late(*args, **kwargs):
            entered.set()
            release.wait(2)
            return SimpleNamespace(stop=lambda: closed.append("stop"), close=lambda: closed.append("close"))

        host = FakeHost()
        controller = DictationController(host, DictationSettings(), FakeEngine([]))
        with patch.object(controller, "_schedule_microphone_open_timeout"), patch(
            "zh_asr.dictation_audio.open_microphone", side_effect=open_late
        ):
            controller.audio_worker.start()
            controller.toggle()
            recording = controller.recording
            self.assertTrue(entered.wait(1))
            controller._microphone_open_timed_out(recording)
            release.set()
            controller.audio_commands.put(None)
            controller.audio_worker.join(2)

        host.pump()
        self.assertTrue(recording.open_timed_out)
        self.assertTrue(recording.cancelled.is_set())
        self.assertFalse(recording.submitted)
        self.assertEqual(["stop", "close"], closed)
        self.assertTrue(any(status == "麦克风打开超时" for status, _detail in host.messages))

    def test_stale_callback_failure_never_stops_following_recording(self):
        host = FakeHost()
        controller = DictationController(host, DictationSettings(), FakeEngine([]))
        first = Recording(queue.Queue(), threading.Event(), threading.Event())
        first.segmenter = SimpleNamespace(feed=lambda _samples: (_ for _ in ()).throw(ValueError("bad frame")))
        following = Recording(queue.Queue(), threading.Event(), threading.Event())
        controller.recording = first

        controller._audio_callback(first, np.ones((320, 1), dtype=np.float32), None)
        controller.recording = following
        host.pump()

        self.assertTrue(first.cancelled.is_set())
        self.assertFalse(following.stopped.is_set())
        self.assertFalse(following.cancelled.is_set())

    def test_current_callback_failure_queues_close_without_flushing_broken_segmenter(self):
        class BrokenSegmenter:
            def feed(self, _samples):
                raise ValueError("bad frame")

            def flush(self):
                raise AssertionError("cancel must not flush a failed callback")

        host = FakeHost()
        controller = DictationController(host, DictationSettings(), FakeEngine([]))
        recording = Recording(queue.Queue(), threading.Event(), threading.Event())
        recording.segmenter = BrokenSegmenter()
        controller.recording = recording

        controller._audio_callback(recording, np.ones((320, 1), dtype=np.float32), None)
        host.pump()

        self.assertTrue(recording.cancelled.is_set())
        self.assertTrue(recording.stopped.is_set())
        self.assertEqual(("close", recording), controller.audio_commands.get_nowait())

    def test_microphone_selection_is_saved_and_applies_to_next_session(self):
        host = FakeHost()
        settings = DictationSettings(input_device="DJI Mic Mini")
        controller = DictationController(host, settings, FakeEngine([]))
        controller.toggle()
        recording = controller.recording
        with TemporaryDirectory() as directory:
            path = Path(directory) / "preferences.json"
            with patch("zh_asr.dictation.preferences_path", return_value=path):
                controller.select_microphone("UGREEN Camera Audio")
                self.assertEqual(json.loads(path.read_text())["input_device"], "UGREEN Camera Audio")
                self.assertEqual(settings.with_preferences().input_device, "UGREEN Camera Audio")
                path.write_text("{bad json")
                self.assertEqual(settings.with_preferences().input_device, "DJI Mic Mini")
        self.assertEqual(recording.settings.input_device, "DJI Mic Mini")
        self.assertTrue(recording.stopped.is_set())
        self.assertEqual(controller.settings.input_device, "UGREEN Camera Audio")

    def test_silence_does_not_trigger_model(self):
        segmenter = PauseSegmenter(DictationSettings())
        for _ in range(150):
            self.assertEqual(segmenter.feed(np.zeros(320)), [])
        self.assertIsNone(segmenter.flush())

    def test_pause_keeps_preroll_and_quiet_word_ending(self):
        segmenter = self.assembly_segmenter()
        for _ in range(10):
            segmenter.feed(np.zeros(320))
        for _ in range(20):
            self.assertEqual(segmenter.feed(np.full(320, 0.03)), [])
        emitted = []
        for _ in range(30):
            emitted.extend(segmenter.feed(np.zeros(320)))
        self.assertEqual(len(emitted), 1)
        self.assertEqual(len(emitted[0]), 60 * 320)
        self.assertEqual(np.count_nonzero(emitted[0]), 20 * 320)
        self.assertIsNone(segmenter.flush())

    def test_long_continuous_speech_and_final_tail_have_no_sample_gap(self):
        settings = DictationSettings(max_chunk_sec=3)
        segmenter = self.assembly_segmenter(settings)
        emitted = []
        for _ in range(174):
            emitted.extend(segmenter.feed(np.full(320, 0.03)))
        emitted.append(segmenter.flush())
        self.assertEqual(sum(len(chunk) for chunk in emitted), 174 * 320)

    def test_short_noise_burst_is_not_submitted(self):
        segmenter = self.assembly_segmenter()
        for _ in range(3):
            self.assertEqual(segmenter.feed(np.full(320, 0.03)), [])
        for _ in range(40):
            self.assertEqual(segmenter.feed(np.zeros(320)), [])
        self.assertIsNone(segmenter.flush())

    def test_silent_input_never_loads_or_calls_the_model(self):
        engine = QwenDictationEngine(DictationSettings(hotwords="Codex, API"))
        with patch.object(engine, "activate") as activate, patch.object(engine, "_infer") as infer:
            noise = np.random.default_rng(0).normal(0, 0.01, 32000)
            for audio in (np.zeros(0), np.zeros(16000), np.full(16000, 0.01), noise):
                self.assertEqual(engine.transcribe(audio), "")
        activate.assert_not_called()
        infer.assert_not_called()
        self.assertIsNone(engine.wrapper)

    def test_warmup_runs_inference_despite_the_silence_gate(self):
        engine = QwenDictationEngine(DictationSettings())
        engine.wrapper = SimpleNamespace(model=SimpleNamespace(max_new_tokens=384))
        with patch.object(engine, "activate"), patch.object(engine, "_infer") as infer:
            engine.warmup()
        infer.assert_called_once()
        self.assertEqual(engine.wrapper.model.max_new_tokens, 384)

    def test_empty_recognition_does_not_insert_any_text(self):
        host = FakeHost()
        controller = DictationController(host, DictationSettings(), FakeEngine(["", ""]))
        controller._recognize(recording_with_chunks())
        self.assertEqual(host.insertions, [])
        self.assertEqual(host.last_text, "")

    def test_ollama_conflicts_without_owner_show_model_wait_and_resume(self):
        for reason in ("ollama_session_active", "ollama_request_active"):
            with self.subTest(reason=reason):
                host = FakeHost()
                engine = FakeEngine(["继续听写。"])
                recording = recording_with_chunks(1)
                lease = GpuBrokerLease(
                    "chineseasr", renew_interval_seconds=0,
                    transport=lambda action, payload: {"ok": False, "reason": reason},
                )
                with self.assertRaises(GpuBrokerConflict) as rejected:
                    lease.__enter__()
                controller = DictationController(host, DictationSettings(), engine)
                with patch.object(engine, "activate", side_effect=[rejected.exception, None]) as activate, \
                        patch.object(recording.cancelled, "wait"):
                    controller._recognize(recording)
                waits = [detail for status, detail in host.messages if status == "等待 GPU"]
                self.assertEqual(len(waits), 1)
                self.assertIn("本地大语言模型", waits[0])
                self.assertNotIn("unknown", waits[0])
                self.assertEqual(activate.call_count, 2)
                self.assertEqual(host.insertions, [("继续听写。", "original-focus")])

    def test_gpu_wait_keeps_other_owners_distinct_and_can_be_cancelled(self):
        for owner, label in (("chineseasr-cli", "文件转写任务"),
                             ("chineseasr", "另一段听写"),
                             ("unknown", "其他 GPU 任务")):
            with self.subTest(owner=owner):
                host = FakeHost()
                engine = FakeEngine(["不应输入。"])
                recording = recording_with_chunks(1)
                controller = DictationController(host, DictationSettings(), engine)
                conflict = GpuBrokerConflict("busy", owner=owner, reason="gpu_lease_active")
                with patch.object(engine, "activate", side_effect=conflict) as activate, \
                        patch.object(recording.cancelled, "wait", side_effect=lambda _: recording.cancelled.set()):
                    controller._recognize(recording)
                waits = [detail for status, detail in host.messages if status == "等待 GPU"]
                self.assertEqual(len(waits), 1)
                self.assertIn(label, waits[0])
                self.assertNotIn("本地大语言模型", waits[0])
                activate.assert_called_once()
                self.assertEqual(host.insertions, [])

    def test_focus_change_during_recognition_follows_new_input_without_stopping(self):
        host = FakeHost()
        host.open_panel()
        engine = FakeEngine(["原来这句。", "换到新框。"])
        targets = iter(["original-focus", "new-focus"])
        engine.before_return = lambda: setattr(host, "current_target", next(targets))
        controller = DictationController(host, DictationSettings(), engine)
        recording = recording_with_chunks()
        recording.stopped.clear()
        controller.recording = recording
        controller._recognize(recording)
        self.assertEqual(host.insertions, [("原来这句。", "original-focus"), ("换到新框。", "new-focus")])
        self.assertTrue(host.visible)
        self.assertFalse(recording.stopped.is_set())
        self.assertIs(controller.recording, recording)
        self.assertFalse(any(state.get("error") for _, state in host.states))

    def test_temporary_unavailability_keeps_text_and_next_phrase_recovers_without_replay(self):
        host = FakeHost([InsertionResult.TEMPORARILY_UNAVAILABLE, InsertionResult.INSERTED])
        host.open_panel()
        controller = DictationController(host, DictationSettings(), FakeEngine(["留待复制。", "继续输入。 "]))
        recording = recording_with_chunks()
        recording.stopped.clear()
        controller._recognize(recording)
        self.assertEqual(host.attempts, ["留待复制。", "继续输入。 "])
        self.assertEqual(host.insertions, [("继续输入。 ", "original-focus")])
        self.assertEqual(host.last_text, "留待复制。继续输入。 ")
        self.assertIn(("等待输入位置", {"recording": True}), host.states)
        self.assertFalse(any(state.get("error") for _, state in host.states))
        self.assertTrue(host.visible)
        self.assertFalse(recording.stopped.is_set())

    def test_actual_insertion_failure_is_red_but_does_not_block_next_phrase(self):
        host = FakeHost([InsertionResult.FAILED, InsertionResult.INSERTED])
        controller = DictationController(host, DictationSettings(), FakeEngine(["保留文字。", "恢复输入。 "]))
        recording = recording_with_chunks()
        recording.stopped.clear()
        controller._recognize(recording)
        self.assertEqual(host.attempts, ["保留文字。", "恢复输入。 "])
        self.assertEqual(host.insertions, [("恢复输入。 ", "original-focus")])
        self.assertEqual(host.last_text, "保留文字。恢复输入。 ")
        self.assertIn(("文字输入失败", {"error": True, "recording": True}), host.states)
        self.assertFalse(host.states[-1][1].get("error"))

    def test_paused_unavailable_result_is_neutral_but_actual_failure_remains_red(self):
        for result in (InsertionResult.TEMPORARILY_UNAVAILABLE, InsertionResult.FAILED):
            with self.subTest(result=result):
                host = FakeHost([result])
                controller = DictationController(host, DictationSettings(), FakeEngine(["最近文字。 "]))
                controller._recognize(recording_with_chunks(1))
                self.assertEqual(host.last_text, "最近文字。 ")
                self.assertEqual(host.messages[-1][0], "已暂停")
                self.assertEqual(bool(host.states[-1][1].get("error")), result is InsertionResult.FAILED)

    def test_cancel_during_inference_never_inserts_late_text(self):
        host = FakeHost()
        engine = FakeEngine(["不应输入"])
        recording = recording_with_chunks(1)
        engine.before_return = recording.cancelled.set
        controller = DictationController(host, DictationSettings(), engine)
        controller._recognize(recording)
        self.assertEqual(host.insertions, [])

    def test_chinese_english_and_negation_pass_through_without_rewriting(self):
        text = "不要替换 Qwen，仅更新 API。"
        host = FakeHost()
        controller = DictationController(host, DictationSettings(), FakeEngine([text]))
        controller._recognize(recording_with_chunks(1))
        self.assertEqual(host.insertions, [(text, "original-focus")])


if __name__ == "__main__":
    unittest.main()
