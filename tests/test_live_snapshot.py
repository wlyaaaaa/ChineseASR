from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from zh_asr.live_snapshot import dictation_history


class DictationHistoryTests(unittest.TestCase):
    def setUp(self):
        self.log = Path(self.enterContext(TemporaryDirectory())) / "runtime.log"

    def write(self, path, *events):
        path.write_text("\n".join(f"2026-11-29 00:10:00,{i:03} INFO {event}"
                                  for i, event in enumerate(events)), encoding="utf-8")

    def test_readable_log_without_use_is_distinct_from_missing_log(self):
        self.assertIsNone(dictation_history(self.log))
        self.write(self.log, "ready engine=qwen3-asr-1.7b; idle weights in RAM")
        self.assertIn("还没有启动听写", dictation_history(self.log)["text"])

    def test_legacy_return_and_disconnected_pair_are_counted_across_rotation(self):
        self.write(self.log.with_suffix(".log.1"), "dictation model operation=transcribe seconds=0.360")
        self.write(self.log, "ready", "microphone open requested device='DJI Mic Mini'",
                   r"microphone open attempt endpoint='bthhfenum.sys' host='Windows WDM-KS'",
                   "microphone open failed", "microphone capture closing cancelled=True samples=0 chunks=0")
        row = dictation_history(self.log)
        self.assertEqual(row["samples"], 1)
        self.assertIn("那时的日志不记有没有出字", row["text"])
        self.assertIn("之后启动听写 1 次", row["text"])
        self.assertIn("DJI Mic Mini 没连上", row["text"])
        self.assertNotIn("bthhfenum", row["text"])

    def test_empty_return_and_failed_insert_do_not_advance_confirmed_text(self):
        self.write(self.log, "dictation text inserted", "microphone open requested device='private device name'",
                   "microphone capture started sample_rate=16000",
                   "dictation model operation=transcribe seconds=0.002 chars=0",
                   "dictation model operation=transcribe seconds=0.123 chars=4", "dictation text insertion failed")
        row = dictation_history(self.log)
        self.assertIn("最近出字", row["text"])
        self.assertIn("之后启动听写 1 次", row["text"])
        self.assertIn("没能打进输入框", row["text"])
        self.assertNotIn("private device name", row["text"])
