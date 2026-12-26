from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import uuid
import wave
import yaml

from cloud_fixture import CUTOFF, write_cloud_config, write_local_review
from zh_asr.cloud_review import (auto_cloud_status, finalize_cloud_result,
    prepare_cloud_request, CloudReviewError, _split_prepared_wav,
    load_cloud_config, pause_cloud)
from zh_asr.transcript_readback import _inspect_cloud_result_candidate


ROOT = Path(__file__).resolve().parents[1]


def _wav(path: Path, *, stereo: bool = False, frames: int = 1600) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2 if stereo else 1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        if stereo:
            handle.writeframes(((0).to_bytes(2, "little", signed=True) +
                                (12000).to_bytes(2, "little", signed=True)) * frames)
        else:
            handle.writeframes(b"\x00\x00" * frames)


class CloudPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.config_path = write_cloud_config(self.base)
        self.root = self.base / "outputs" / "cloud-jobs"
        self.root.mkdir(parents=True)
        self.audio = self.base / "voice.wav"
        _wav(self.audio)
        self.local = self.base / "local"
        self.local.mkdir()
        (self.local / "quality.review.json").write_text('{"needs_review":true}', encoding="utf-8")

    def intent(self, **changes) -> Path:
        job_id = str(uuid.uuid4())
        payload = {"schema": "zh_asr.cloud_review_intent.v1", "job_id": job_id,
            "purpose": "quality_review", "cloud_upload_authorized": True,
            "automatic_review": True, "audio_path": str(self.audio),
            "local_out_dir": str(self.local), "hotwords": {},
            "chunk_sec": 180, "overlap_sec": 1}
        payload.update(changes)
        if payload.get("local_out_dir"):
            source = hashlib.sha256(Path(payload["audio_path"]).read_bytes()).hexdigest()
            write_local_review(self.local, source, payload.get("channel_index"))
        path = self.root / (job_id + ".intent.json")
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def test_prepared_chunks_and_protocol_are_in_root_and_configurable(self) -> None:
        intent = self.intent(model_profile="message", hotwords={"田家庵": 3})
        prepared = prepare_cloud_request(intent, self.root, self.config_path)
        self.assertEqual("ready", prepared["status"])
        self.assertEqual("websocket", prepared["protocol"])
        request = json.loads(Path(prepared["request_path"]).read_text(encoding="utf-8"))
        self.assertEqual("qwen-audio-3.1-asr-flash-message", request["model"])
        self.assertEqual({"田家庵": 3}, request["parameters"]["vocabulary"])
        self.assertEqual("pcm", request["parameters"]["format"])
        self.assertEqual(CUTOFF.isoformat(), request["send_before_utc"])
        self.assertTrue(all(Path(item["path"]).resolve().is_relative_to(self.root.resolve())
                            for item in request["chunks"]))
        self.assertEqual(1, len(request["chunks"]))

    def test_cloud_first_transcribes_without_local_job_and_reads_back(self) -> None:
        intent = self.intent(purpose="transcription", cloud_first=True,
                             local_out_dir=None, model_profile="short")
        ready = prepare_cloud_request(intent, self.root, self.config_path)
        request = json.loads(Path(ready["request_path"]).read_text(encoding="utf-8"))
        self.assertEqual("transcription", request["purpose"])
        self.assertFalse(request["important_only"])
        self.assertTrue(request["automatic_review"])
        self.assertTrue(request["cloud_first"])
        self.assertEqual(CUTOFF.isoformat(), request["send_before_utc"])
        binding = request["chunks"][0]
        provider = self.root / (ready["job_id"] + ".provider.json")
        provider.write_text(json.dumps({"schema": "zh_asr.dashscope_transport_result.v1",
            "job_id": ready["job_id"], "status": "succeeded", "model": request["model"],
            "protocol": request["protocol"], "credential_result": "Success",
            "cloud_upload_performed": True, "source_audio_sha256": request["source_audio_sha256"],
            "chunks": [{**binding, "provider_request_id": "fixture-request",
                "raw_response": {"output": {"text": "直接转写"}}}]}), encoding="utf-8")
        final = finalize_cloud_result(intent, self.root, provider_path=provider, config_path=self.config_path)
        self.assertEqual("chineseasr.qwen-audio3-transcription-result.v1", final["schema"])
        self.assertEqual("直接转写", final["text"])
        self.assertEqual("", final["local_text"])
        candidate, matched, rejected = _inspect_cloud_result_candidate(
            Path(final["result_path"]), request["source_audio_sha256"])
        self.assertTrue(matched)
        self.assertEqual("", rejected)
        self.assertEqual("transcription", candidate["artifact"]["mode"])

    def test_cloud_first_respects_expiry_manual_and_provider_stops(self) -> None:
        config = load_cloud_config(self.config_path)
        for reason in ("free_period_expired", "manual_pause", "free_quota_exhausted"):
            with self.subTest(reason=reason):
                state = self.root / (reason + ".state.json")
                if reason != "free_period_expired":
                    pause_cloud(state, config, reason=reason, provider_error=reason, model="fixture")
                intent = self.intent(purpose="transcription", cloud_first=True, local_out_dir=None)
                now = CUTOFF if reason == "free_period_expired" else CUTOFF - timedelta(seconds=1)
                result = prepare_cloud_request(intent, self.root, self.config_path, state_path=state, now=now)
                self.assertEqual("skipped", result["status"])
                self.assertEqual(reason, result["pause_reason"])
                self.assertFalse(result["cloud_upload_performed"])
                self.assertFalse(list(self.root.glob("*.pending.json")))

    def test_cloud_first_important_keeps_evidence_purpose_without_local_result(self) -> None:
        intent = self.intent(purpose="important_evidence", importance="important",
                             cloud_first=True, local_out_dir=None)
        self.assertEqual("ready", prepare_cloud_request(intent, self.root, self.config_path)["status"])
        final = finalize_cloud_result(intent, self.root, broker_error="fixture", config_path=self.config_path)
        self.assertEqual("chineseasr.qwen-audio3-important-result.v1", final["schema"])
        self.assertTrue(final["important_only"])
        legacy = self.intent(purpose="important_evidence", importance="important")
        self.assertEqual("ready", prepare_cloud_request(legacy, self.root, self.config_path)["status"])
        with self.assertRaises(CloudReviewError):
            prepare_cloud_request(self.intent(local_out_dir=None), self.root, self.config_path)

    def test_cloud_first_script_accepts_no_local_result_and_rejects_quality_purpose(self) -> None:
        scripts = self.base / "scripts"
        scripts.mkdir()
        script = scripts / "asr-professional-cloud.ps1"
        source = (ROOT / "scripts" / script.name).read_text(encoding="utf-8")
        python_assignment = "$python = Join-Path $PSScriptRoot '..\\.venv\\Scripts\\python.exe'"
        self.assertIn(python_assignment, source)
        script.write_text(source.replace(python_assignment,
            "$python = '" + sys.executable.replace("'", "''") + "'"), encoding="utf-8")
        access_calls = scripts / "access.calls.jsonl"
        # Keep real PowerShell validation; no real privacy or credential provider is loaded.
        (scripts / "cloud-review-pipeline.py").write_text(
            "import json, sys\nfrom pathlib import Path\n"
            "assert sys.argv[1:] == ['check-access'], sys.argv[1:]\n"
            "with Path(__file__).with_name('access.calls.jsonl').open('a', encoding='utf-8') as log:\n"
            "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "print('{\"status\":\"pass\"}')\n", encoding="utf-8")
        for flags, expected in ((["-CloudFirst"], "audio_file_missing"),
                (["-CloudFirst", "-Important"], "audio_file_missing"),
                (["-CloudFirst", "-QualityReview"], "cloud_use_purpose_ambiguous")):
            result = subprocess.run(["pwsh", "-NoProfile", "-NonInteractive", "-File",
                str(script), "-Audio", str(self.base / "missing.wav"), *flags, "-Json"],
                capture_output=True, text=True, encoding="utf-8", timeout=30,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.assertEqual(2, result.returncode, result.stdout + result.stderr)
            self.assertEqual(expected, json.loads(result.stdout)["error_code"])
        self.assertEqual([["check-access"], ["check-access"]],
                         [json.loads(line) for line in access_calls.read_text("utf-8").splitlines()])
        self.assertEqual([], list(self.root.iterdir()))

    def test_automatic_expiry_skips_and_writes_plain_reason(self) -> None:
        intent = self.intent()
        result = prepare_cloud_request(intent, self.root, self.config_path,
            now=CUTOFF)
        self.assertEqual("skipped", result["status"])
        self.assertEqual("free_period_expired", result["pause_reason"])
        self.assertFalse(list(self.root.glob("*.pending.json")))
        sidecar = json.loads((self.local / "cloud.review.json").read_text(encoding="utf-8"))
        self.assertEqual("免费期已到期，云端未跑", sidecar["message"])
        self.assertFalse(sidecar["cloud_upload_performed"])

    def test_explicit_expired_upload_is_allowed_and_marked_billable(self) -> None:
        intent = self.intent(automatic_review=False, model_profile="short")
        result = prepare_cloud_request(intent, self.root, self.config_path,
            now=CUTOFF + timedelta(hours=1))
        self.assertEqual("ready", result["status"])
        self.assertIn("可能计费", result["billing_warning"])
        request = json.loads(Path(result["request_path"]).read_text(encoding="utf-8"))
        self.assertIsNone(request["send_before_utc"])
        self.assertIn("可能计费", request["billing_warning"])
        projected = finalize_cloud_result(intent, self.root,
            broker_error="fixture_broker_unavailable", config_path=self.config_path)
        self.assertIn("可能计费", projected["billing_warning"])
        self.assertIn("可能计费", json.loads((self.local / "cloud.review.json").read_text(
            encoding="utf-8"))["billing_warning"])

    def test_selected_channel_is_prepared_before_secret_worker(self) -> None:
        stereo = self.base / "stereo.wav"
        _wav(stereo, stereo=True)
        intent = self.intent(audio_path=str(stereo), channel_index=1)
        prepared = prepare_cloud_request(intent, self.root, self.config_path)
        request = json.loads(Path(prepared["request_path"]).read_text(encoding="utf-8"))
        with wave.open(request["chunks"][0]["path"], "rb") as chunk:
            self.assertEqual(1, chunk.getnchannels())
            value = int.from_bytes(chunk.readframes(1)[:2], "little", signed=True)
        self.assertEqual(12000, value)
        self.assertEqual(1, request["selected_channel"])

    def test_chunks_are_balanced_within_requested_and_provider_limits(self) -> None:
        _wav(self.audio, frames=16000 * 12 + 1600)
        requested = _split_prepared_wav(self.audio, self.base / "requested",
            chunk_sec=12, overlap_sec=1, max_chunk_sec=18)
        self.assertEqual([(0, 6550), (5550, 12100)],
                         [(c["start_ms"], c["end_ms"]) for c in requested])
        bounded = _split_prepared_wav(self.audio, self.base / "bounded",
            chunk_sec=18, overlap_sec=1, max_chunk_sec=12)
        self.assertEqual([(c["start_ms"], c["end_ms"]) for c in requested],
                         [(c["start_ms"], c["end_ms"]) for c in bounded])
        _wav(self.audio, frames=16000 * 120 + 1600)
        overlapped = _split_prepared_wav(self.audio, self.base / "overlapped",
            chunk_sec=120, overlap_sec=119, max_chunk_sec=120)
        self.assertEqual(2, len(overlapped))

    def test_important_recording_has_no_tiny_tail_or_over_limit_chunk(self) -> None:
        total = 16000 * 2143 + 1664
        _wav(self.audio, frames=total)
        chunks = _split_prepared_wav(self.audio, self.base / "balanced",
            chunk_sec=120, overlap_sec=1, max_chunk_sec=120)
        self.assertEqual(19, len(chunks))
        self.assertEqual((0, 2143104), (chunks[0]["start_ms"], chunks[-1]["end_ms"]))
        lengths = []
        for chunk in chunks:
            with wave.open(chunk["path"], "rb") as reader:
                lengths.append(reader.getnframes())
        self.assertTrue(all(5 * 16000 <= length <= 120 * 16000 for length in lengths))
        self.assertLessEqual(max(lengths) - min(lengths), 1)
        self.assertEqual(total, sum(lengths) - 18 * 16000)
        self.assertTrue(all(left["end_ms"] - right["start_ms"] == 1000
                            for left, right in zip(chunks, chunks[1:])))

    def test_resume_keeps_original_request_and_parameter_changes_start_new_job(self) -> None:
        original = self.intent()
        ready = prepare_cloud_request(original, self.root, self.config_path)
        pending = Path(ready["request_path"])
        payload = pending.read_bytes()
        pending.replace(pending.with_name(ready["job_id"] + ".unclaimed.json"))
        retry = self.intent()
        resumed = prepare_cloud_request(retry, self.root, self.config_path)
        self.assertEqual(ready["job_id"], resumed["job_id"])
        self.assertEqual(payload, Path(resumed["request_path"]).read_bytes())
        self.assertFalse(retry.exists())
        changed = self.intent(overlap_sec=0)
        fresh = prepare_cloud_request(changed, self.root, self.config_path)
        self.assertNotEqual(ready["job_id"], fresh["job_id"])
        with self.assertRaisesRegex(CloudReviewError, "resume_job_not_compatible"):
            prepare_cloud_request(changed, self.root, self.config_path, resume_job_id=ready["job_id"])

    def test_vendor_no_words_preserves_other_chunks_and_failed_intermediates(self) -> None:
        _wav(self.audio, frames=16000 * 14)
        intent = self.intent(chunk_sec=8, overlap_sec=1)
        ready = prepare_cloud_request(intent, self.root, self.config_path)
        document = json.loads(intent.read_text(encoding="utf-8"))
        provider = self.root / (ready["job_id"] + ".provider.json")
        body = {"schema": "passwordcenter.vendor-result.v1", "vendor": "qwen",
            "request_sha256": document["vendor_request_sha256"], "status": "failed",
            "credential_result": "Scope-Error", "error_code": "http_400",
            "provider_error_message": "ASR_RESPONSE_HAVE_NO_WORDS", "new_requests": 2,
            "results": [{"id": "1", "http_status": 200,
                         "raw_response": {"output": {"text": "已有文字"}}}]}
        pending = Path(ready["request_path"])
        pending.replace(pending.with_name(ready["job_id"] + ".unclaimed.json"))
        body["provider_error_message"] = "network_failure"
        provider.write_text(json.dumps(body), encoding="utf-8")
        failed = finalize_cloud_result(intent, self.root, provider_path=provider, config_path=self.config_path)
        work = self.root / (ready["job_id"] + ".work")
        self.assertEqual("failed", failed["status"])
        self.assertTrue(work.is_dir())
        body["provider_error_message"] = "ASR_RESPONSE_HAVE_NO_WORDS"
        provider.write_text(json.dumps(body), encoding="utf-8")
        final = finalize_cloud_result(intent, self.root, provider_path=provider, config_path=self.config_path)
        self.assertEqual("succeeded", final["status"])
        self.assertEqual("已有文字", final["text"])
        self.assertEqual("no_speech", final["chunks"][-1]["status"])
        self.assertEqual("Success", final["credential_result"])
        self.assertFalse(work.exists())
        self.assertTrue(self.audio.is_file())
        self.assertEqual("已有文字", (self.root / (ready["job_id"] + ".transcript.txt")).read_text(encoding="utf-8").strip())
        self.audio.unlink()
        restored = finalize_cloud_result(intent, self.root, provider_path=provider, config_path=self.config_path)
        self.assertEqual("已有文字", restored["text"])

    def test_explicit_resume_after_expiry_updates_warning_without_changing_request(self) -> None:
        intent = self.intent(automatic_review=False, model_profile="short")
        ready = prepare_cloud_request(intent, self.root, self.config_path,
            now=CUTOFF - timedelta(days=1))
        payload = Path(ready["request_path"]).read_bytes()
        retry = self.intent(automatic_review=False, model_profile="short")
        resumed = prepare_cloud_request(retry, self.root, self.config_path,
            now=CUTOFF + timedelta(days=1))
        self.assertEqual(ready["job_id"], resumed["job_id"])
        self.assertEqual(payload, Path(resumed["request_path"]).read_bytes())
        result = finalize_cloud_result(intent, self.root,
            broker_error="fixture_broker_unavailable", config_path=self.config_path)
        self.assertIn("可能计费", result["billing_warning"])

    def test_model_replacement_capabilities_come_from_config(self) -> None:
        document = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        short = document["cloud_review"]["models"]["short"]
        short["id"] = "future-provider-model_1.0"
        short["speaker_dialect_exclusive"] = False
        temporary_config = self.base / "replacement.yaml"
        temporary_config.write_text(yaml.safe_dump(document, allow_unicode=True), encoding="utf-8")
        intent = self.intent(model_profile="short", speaker_diarization=True, keep_dialect=True)
        ready = prepare_cloud_request(intent, self.root, temporary_config)
        request = json.loads(Path(ready["request_path"]).read_text(encoding="utf-8"))
        self.assertEqual("future-provider-model_1.0", request["model"])
        self.assertTrue(request["parameters"]["speaker_diarization_enabled"])
        self.assertTrue(request["parameters"]["keep_dialect"])

    def test_finalizer_keeps_raw_provider_result_and_parallel_comparison(self) -> None:
        (self.local / "one.strict.audit.json").write_text(json.dumps({
            "final_text": "[疑似]开发区", "primary_text": "开发区",
            "secondary_text": "高新区", "needs_review": True}, ensure_ascii=False), encoding="utf-8")
        intent = self.intent()
        ready = prepare_cloud_request(intent, self.root, self.config_path)
        request = json.loads(Path(ready["request_path"]).read_text(encoding="utf-8"))
        item = request["chunks"][0]
        provider = self.root / (request["job_id"] + ".provider.json")
        provider.write_text(json.dumps({"schema": "zh_asr.dashscope_transport_result.v1",
            "job_id": request["job_id"], "status": "succeeded", "model": request["model"],
            "protocol": "http", "credential_result": "Success",
            "cloud_upload_performed": True, "source_audio_sha256": request["source_audio_sha256"],
            "chunks": [{"index": 1, "start_ms": item["start_ms"],
                "end_ms": item["end_ms"], "audio_sha256": item["audio_sha256"],
                "provider_request_id": "fixture-request",
                "http_status": 200,
                "raw_response": {"output": {"text": "高新区"}},
                "usage": {"total_tokens": 7}}]}, ensure_ascii=False), encoding="utf-8")
        result = finalize_cloud_result(intent, self.root, provider_path=provider,
                                       config_path=self.config_path)
        self.assertEqual("succeeded", result["status"])
        self.assertEqual("高新区", result["text"])
        self.assertEqual(200, result["http_status"])
        self.assertEqual(200, result["chunks"][0]["http_status"])
        self.assertEqual("fixture-request", result["provider_request_id"])
        self.assertEqual(7, result["chunks"][0]["usage"]["total_tokens"])
        self.assertTrue(result["disagreement"])
        self.assertTrue((self.local / "cloud.review.json").is_file())
        candidate, matched, rejected = _inspect_cloud_result_candidate(
            self.root / (request["job_id"] + ".result.json"), request["source_audio_sha256"])
        self.assertTrue(matched)
        self.assertEqual("", rejected)
        self.assertEqual(request["model"], candidate["engine"])

    def test_generic_single_chunk_preserves_real_http_receipt(self) -> None:
        intent = self.intent()
        ready = prepare_cloud_request(intent, self.root, self.config_path)
        document = json.loads(intent.read_text(encoding="utf-8"))
        provider = self.root / (ready["job_id"] + ".provider.json")
        provider.write_text(json.dumps({"schema": "passwordcenter.vendor-result.v1",
            "vendor": "qwen", "request_sha256": document["vendor_request_sha256"],
            "status": "succeeded", "credential_result": "Success", "new_requests": 1,
            "results": [{"id": "1", "http_status": 200, "provider_request_id": "actual-request",
                         "raw_response": {"output": {"text": "正文"}}}]}), encoding="utf-8")
        def assert_current_completion(result, before):
            completed = datetime.fromisoformat(result["completed_utc"])
            self.assertIsNotNone(completed.utcoffset())
            self.assertGreaterEqual(completed, before)
            self.assertLessEqual(completed, datetime.now().astimezone())
        before = datetime.now().astimezone()
        result = finalize_cloud_result(intent, self.root, provider_path=provider, config_path=self.config_path)
        self.assertEqual(200, result["http_status"])
        self.assertEqual("actual-request", result["provider_request_id"])
        self.assertEqual(200, result["chunks"][0]["http_status"])
        self.assertEqual("actual-request", result["chunks"][0]["provider_request_id"])
        self.assertFalse(result["outcome_unknown"])
        assert_current_completion(result, before)
        body = json.loads(provider.read_text("utf-8"))
        for completed in (None, "", "2026-11-06T10:11:12+00:00"):
            body["completed_utc"] = completed
            provider.write_text(json.dumps(body), encoding="utf-8")
            before = datetime.now().astimezone()
            result = finalize_cloud_result(intent, self.root, provider_path=provider, config_path=self.config_path)
            if completed: self.assertEqual(result["completed_utc"], completed)
            else: assert_current_completion(result, before)

    def test_multi_chunk_diagnostics_do_not_invent_job_transport_scalars(self) -> None:
        _wav(self.audio, frames=16000 * 12)
        intent = self.intent(chunk_sec=6, overlap_sec=0)
        ready = prepare_cloud_request(intent, self.root, self.config_path)
        document = json.loads(intent.read_text(encoding="utf-8"))
        diagnostic = {"phase": "http_read", "exception_class": "TimeoutError",
                      "reason_class": None, "errno": None, "winerror": None,
                      "elapsed_seconds": 2.5}
        first = {"error_code": "network_failure", "credential_result": "Network-Failure",
                 "transport_diagnostic": diagnostic}
        provider = self.root / (ready["job_id"] + ".provider.json")
        for second_status in (500, None):
            chunks = [{"id": "1", "http_status": 200, "provider_request_id": "first-id",
                       "raw_response": {"output": {"text": "第一段"}}},
                      {"id": "2", "provider_request_id": "second-id",
                       "transport_diagnostic": diagnostic, "first_failure": first}]
            if second_status is not None:
                chunks[1]["http_status"] = second_status
            provider.write_text(json.dumps({"schema": "passwordcenter.vendor-result.v1",
                "vendor": "qwen", "request_sha256": document["vendor_request_sha256"],
                "status": "failed", "error_code": "previous_outcome_unknown", "outcome_unknown": True,
                "http_status": 200, "provider_request_id": "not-a-job-id",
                "transport_diagnostic": diagnostic, "first_failure": first,
                "results": chunks}), encoding="utf-8")
            result = finalize_cloud_result(intent, self.root, provider_path=provider, config_path=self.config_path)
            self.assertIsNone(result["http_status"])
            self.assertIsNone(result["provider_request_id"])
            self.assertTrue(result["outcome_unknown"])
            self.assertEqual([200, second_status], [chunk["http_status"] for chunk in result["chunks"]])
            self.assertEqual(["first-id", "second-id"], [c["provider_request_id"] for c in result["chunks"]])
            self.assertEqual(first, result["first_failure"])
            self.assertEqual(diagnostic, result["transport_diagnostic"])
            self.assertIsNone(result["chunks"][0]["first_failure"])
            self.assertEqual(first, result["chunks"][1]["first_failure"])
            self.assertEqual(diagnostic, result["chunks"][1]["transport_diagnostic"])

    def test_finalizer_fails_when_all_provider_chunks_lack_text(self) -> None:
        _wav(self.audio, frames=16000 * 12)
        for profile in ("short", "message"):
            intent = self.intent(model_profile=profile, chunk_sec=6, overlap_sec=0)
            ready = prepare_cloud_request(intent, self.root, self.config_path)
            document = json.loads(intent.read_text(encoding="utf-8"))
            provider = self.root / (ready["job_id"] + ".provider.json")
            chunks = [{**binding, "id": str(binding["index"]), "http_status": 200,
                "raw_response": {"output": {"text": " \n"} if binding["index"] == 1
                    else {"changed_text": "响应结构已变化"}},
                "raw_events": [{"header": {"event": "task-finished"}}]}
                for binding in document["chunk_bindings"]]
            for generic in (False, True):
                with self.subTest(profile=profile, generic=generic):
                    body = {"status": "succeeded", "credential_result": "Success",
                        "new_requests": 2, "cloud_upload_performed": True,
                        "model": document["model"], "protocol": document["protocol"],
                        "job_id": document["job_id"],
                        "source_audio_sha256": document["source_audio_sha256"]}
                    body.update({"schema": "passwordcenter.vendor-result.v1", "vendor": "qwen",
                        "request_sha256": document["vendor_request_sha256"], "results": chunks}
                        if generic else {"schema": "zh_asr.dashscope_transport_result.v1",
                                         "chunks": chunks})
                    provider.write_text(json.dumps(body), encoding="utf-8")
                    final = finalize_cloud_result(intent, self.root, provider_path=provider,
                                                  config_path=self.config_path)
                    self.assertEqual("failed", final["status"])
                    self.assertEqual("cloud_transcript_empty", final["error_code"])
                    sidecar = json.loads((self.local / "cloud.review.json").read_text(encoding="utf-8"))
                    self.assertEqual("failed", sidecar["status"])
                    self.assertEqual(final["error_code"], sidecar["error_code"])
                    self.assertTrue((self.root / (ready["job_id"] + ".work")).is_dir())
                    self.assertFalse((self.root / (ready["job_id"] + ".transcript.txt")).exists())

    def test_finalizer_pauses_on_provider_quota_error(self) -> None:
        intent = self.intent()
        ready = prepare_cloud_request(intent, self.root, self.config_path)
        request = json.loads(Path(ready["request_path"]).read_text(encoding="utf-8"))
        provider = self.root / (request["job_id"] + ".provider.json")
        provider.write_text(json.dumps({"schema": "zh_asr.dashscope_transport_result.v1",
            "job_id": request["job_id"], "status": "failed", "model": request["model"],
            "protocol": "http", "credential_result": "Permission-Denied",
            "cloud_upload_performed": True, "source_audio_sha256": request["source_audio_sha256"],
            "provider_error_code": "AllocationQuota.FreeTierOnly", "chunks": []}), encoding="utf-8")
        state = self.root / "auto-cloud-state.json"
        result = finalize_cloud_result(intent, self.root, provider_path=provider,
            state_path=state, config_path=self.config_path)
        self.assertEqual("free_quota_exhausted", result["pause_reason"])
        self.assertEqual("paused", auto_cloud_status(state,
            load_cloud_config(self.config_path))["status"])

    def test_finalizer_rejects_wrong_model_and_chunk_identity(self) -> None:
        intent = self.intent()
        ready = prepare_cloud_request(intent, self.root, self.config_path)
        request = json.loads(Path(ready["request_path"]).read_text(encoding="utf-8"))
        expected = request["chunks"][0]
        provider = self.root / (request["job_id"] + ".provider.json")
        body = {"schema": "zh_asr.dashscope_transport_result.v1",
            "job_id": request["job_id"], "status": "succeeded",
            "model": "wrong-model", "protocol": "http", "source_audio_sha256":
            request["source_audio_sha256"], "chunks": [{"index": 1,
            "start_ms": expected["start_ms"], "end_ms": expected["end_ms"],
            "audio_sha256": expected["audio_sha256"],
            "provider_request_id": "fake", "raw_response": {"output": {"text": "文本"}}}]}
        provider.write_text(json.dumps(body), encoding="utf-8")
        with self.assertRaises(CloudReviewError):
            finalize_cloud_result(intent, self.root, provider_path=provider, config_path=self.config_path)
        body["model"] = request["model"]
        body["chunks"][0]["audio_sha256"] = "0" * 64
        provider.write_text(json.dumps(body), encoding="utf-8")
        with self.assertRaises(CloudReviewError):
            finalize_cloud_result(intent, self.root, provider_path=provider, config_path=self.config_path)

    def test_websocket_raw_events_become_separate_local_candidate(self) -> None:
        intent = self.intent(model_profile="message")
        ready = prepare_cloud_request(intent, self.root, self.config_path)
        request = json.loads(Path(ready["request_path"]).read_text(encoding="utf-8"))
        chunk = request["chunks"][0]
        task_id = request["operations"][0]["event_bindings"][0]["value"]
        provider = self.root / (request["job_id"] + ".provider.json")
        provider.write_text(json.dumps({"schema": "passwordcenter.vendor-result.v1", "vendor": "qwen",
            "request_sha256": json.loads(intent.read_text("utf-8"))["vendor_request_sha256"],
            "status": "succeeded", "credential_result": "Success", "new_requests": 1,
            "results": [{"id": str(chunk["index"]),
                "raw_events": [{"header": {
                    "event": "result-generated", "task_id": task_id}, "payload": {"output": {"sentence": {
                    "sentence_id": 1, "sentence_end": True, "text": "第一句"}}}},
                    {"header": {"event": "task-finished", "task_id": task_id},
                     "payload": {"usage": {"total_tokens": 4}}}],
                "usage": {"total_tokens": 4}}]}, ensure_ascii=False), encoding="utf-8")
        original_provider = provider.read_bytes()
        self.audio.unlink()  # Retained responses recover without reading the source or sending again.
        final = finalize_cloud_result(intent, self.root, provider_path=provider, config_path=self.config_path)
        self.assertEqual("succeeded", final["status"])
        self.assertEqual("第一句", final["text"])
        self.assertEqual(4, final["chunks"][0]["usage"]["total_tokens"])
        self.assertEqual(task_id, final["chunks"][0]["provider_request_id"])
        self.assertEqual(original_provider, provider.read_bytes())
        candidate, matched, rejected = _inspect_cloud_result_candidate(Path(final["result_path"]), request["source_audio_sha256"])
        self.assertTrue(matched)
        self.assertEqual(rejected, "")
        self.assertIsNotNone(candidate)
        for defect in ("wrong_task", "no_task", "no_finish", "duplicate_finish"):
            body = json.loads(original_provider)
            events = body["results"][0]["raw_events"]
            if defect == "wrong_task": events[0]["header"]["task_id"] = "other"
            elif defect == "no_task": events[0]["header"].pop("task_id")
            elif defect == "no_finish": events.pop()
            else: events.append(events[-1])
            provider.write_text(json.dumps(body), encoding="utf-8")
            invalid = finalize_cloud_result(intent, self.root, provider_path=provider, config_path=self.config_path)
            candidate, _, rejected = _inspect_cloud_result_candidate(Path(invalid["result_path"]), request["source_audio_sha256"])
            self.assertIsNone(candidate, defect)
            self.assertEqual(rejected, "cloud_result_chunks_invalid", defect)

    def test_websocket_usage_prefers_final_task_and_sums_one_snapshot_per_chunk(self) -> None:
        _wav(self.audio, frames=16000 * 12)
        intent = self.intent(model_profile="message", chunk_sec=6, overlap_sec=0)
        ready = prepare_cloud_request(intent, self.root, self.config_path)
        request = json.loads(Path(ready["request_path"]).read_text(encoding="utf-8"))
        self.assertEqual(2, len(request["chunks"]))
        first_early = {"duration": 1, "input_tokens": 30,
            "output_tokens": 1, "total_tokens": 31}
        first_later = {"duration": 1, "input_tokens": 60,
            "output_tokens": 3, "total_tokens": 63}
        first_final = {"duration": 1, "input_tokens": 80,
            "output_tokens": 4, "total_tokens": 84}
        second_early = {"duration": 1, "input_tokens": 40,
            "output_tokens": 1, "total_tokens": 41}
        second_last = {"duration": 1, "input_tokens": 70,
            "output_tokens": 3, "total_tokens": 73}

        def record(binding, events):
            return {"index": binding["index"], "start_ms": binding["start_ms"],
                "end_ms": binding["end_ms"], "audio_sha256": binding["audio_sha256"],
                "provider_request_id": f"task-{binding['index']}",
                "usage": None, "raw_events": events}

        def generated(sentence, usage):
            return {"header": {"event": "result-generated"}, "payload": {
                "output": {"sentence": {"sentence_id": 1, "sentence_end": True,
                                         "text": sentence}}, "usage": usage}}

        chunks = [record(request["chunks"][0], [
            generated("第一段", first_early), generated("第一段", first_later),
            {"header": {"event": "task-finished"},
             "payload": {"usage": first_final}}]),
            record(request["chunks"][1], [
                generated("第二段", second_early), generated("第二段", second_last),
                {"header": {"event": "task-finished"}, "payload": {"usage": None}}])]
        provider = self.root / (request["job_id"] + ".provider.json")
        body = {"schema": "zh_asr.dashscope_transport_result.v1",
            "job_id": request["job_id"], "status": "succeeded", "model": request["model"],
            "protocol": "websocket", "credential_result": "Success",
            "cloud_upload_performed": True,
            "source_audio_sha256": request["source_audio_sha256"], "chunks": chunks}
        provider.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
        final = finalize_cloud_result(intent, self.root, provider_path=provider, config_path=self.config_path)
        self.assertEqual(first_final, final["chunks"][0]["usage"])
        self.assertEqual(second_last, final["chunks"][1]["usage"])
        self.assertEqual({"duration": 2, "input_tokens": 150,
                          "output_tokens": 7, "total_tokens": 157}, final["usage"])
        saved = json.loads((self.root / (request["job_id"] + ".result.json")).read_text(
            encoding="utf-8"))
        self.assertEqual(final["usage"], saved["usage"])

        for event in body["chunks"][1]["raw_events"]:
            event["payload"].pop("usage", None)
        provider.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
        incomplete = finalize_cloud_result(intent, self.root, provider_path=provider,
                                           config_path=self.config_path)
        self.assertIsNone(incomplete["chunks"][1]["usage"])
        self.assertIsNone(incomplete["usage"])

    def test_websocket_usage_from_task_finished_without_intermediate_usage(self) -> None:
        intent = self.intent(model_profile="message")
        ready = prepare_cloud_request(intent, self.root, self.config_path)
        request = json.loads(Path(ready["request_path"]).read_text(encoding="utf-8"))
        binding = request["chunks"][0]
        usage = {"duration": 1, "input_tokens": 42,
            "output_tokens": 2, "total_tokens": 44}
        provider = self.root / (request["job_id"] + ".provider.json")
        provider.write_text(json.dumps({"schema": "zh_asr.dashscope_transport_result.v1",
            "job_id": request["job_id"], "status": "succeeded", "model": request["model"],
            "protocol": "websocket", "credential_result": "Success",
            "cloud_upload_performed": True,
            "source_audio_sha256": request["source_audio_sha256"],
            "chunks": [{"index": binding["index"], "start_ms": binding["start_ms"],
                "end_ms": binding["end_ms"], "audio_sha256": binding["audio_sha256"],
                "usage": None, "raw_events": [
                    {"header": {"event": "result-generated"}, "payload": {
                        "output": {"sentence": {"sentence_id": 1,
                            "sentence_end": True, "text": "一句话"}}}},
                    {"header": {"event": "task-finished"},
                     "payload": {"usage": usage}}]}]}, ensure_ascii=False), encoding="utf-8")
        final = finalize_cloud_result(intent, self.root, provider_path=provider, config_path=self.config_path)
        self.assertEqual(usage, final["chunks"][0]["usage"])
        self.assertEqual(usage, final["usage"])

    def test_cli_handoff_marks_broker_failure_without_secret_or_upload(self) -> None:
        intent = self.intent()
        script = ROOT / "scripts" / "cloud-review-pipeline.py"
        bootstrap = ("import runpy,sys;from zh_asr import file_job;"
                     "file_job._access_open=lambda:True;"
                     "sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')")
        prepare = subprocess.run([sys.executable, "-c", bootstrap, str(script), "prepare", "--root",
            str(self.root), "--intent", str(intent), "--config", str(self.config_path)],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(0, prepare.returncode, prepare.stderr)
        self.assertEqual("ready", json.loads(prepare.stdout)["status"])
        final = subprocess.run([sys.executable, str(script), "finalize", "--root",
            str(self.root), "--intent", str(intent), "--config", str(self.config_path),
            "--broker-error", "secret_broker_target_failed"], cwd=ROOT,
            capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(0, final.returncode, final.stderr)
        value = json.loads(final.stdout)
        self.assertEqual("secret_broker_target_failed", value["error_code"])
        self.assertFalse(value["cloud_upload_performed"])
        self.assertEqual("failed", json.loads((self.local / "cloud.review.json").read_text(encoding="utf-8"))["status"])


if __name__ == "__main__":
    unittest.main()
