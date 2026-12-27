import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from zh_asr.transcript_readback import read_transcript_readback


class TranscriptReadbackTests(unittest.TestCase):
    def test_local_alignment_keeps_only_boundaries_between_words(self):
        from zh_asr.transcript_readback import _aligned_sentences, strip_audit_markers, text_sha256

        with tempfile.TemporaryDirectory() as tmp:
            path, digest = Path(tmp) / "clip.alignment.json", "a" * 64

            def read(original, tokens, merge=True, **changes):
                text = strip_audit_markers(original).strip()
                items = [dict(text=w, start_ms=i * 100, end_ms=i * 100 + 80) for i, w in enumerate(tokens)]
                data = dict(schema="zh_asr.forced_alignment.v1", status="succeeded", audio_sha256=digest,
                            text=text, text_sha256=text_sha256(text), exact_text_coverage=True,
                            duration_ms=800, model_identity="model", items=items)
                data.update(changes)
                path.write_text(json.dumps(data), encoding="utf-8")
                return _aligned_sentences(path, digest, [{"text": original}], {}, (800, "model"),
                                          merge_crossing_words=merge)

            text, words = "甲。乙丙，丁！戊己。庚。", ["甲", "乙", "丙丁戊", "己", "庚"]
            self.assertEqual([(s["text"], s["start_ms"], s["end_ms"], s["raw_path"]) for s in read(text, words)],
                             [("甲。", 0, 80, "$.items[0:1]"), ("乙丙，丁！戊己。", 100, 380, "$.items[1:4]"),
                              ("庚。", 400, 480, "$.items[4:5]")])
            self.assertIsNone(read(text, words, merge=False))
            self.assertIsNone(read(text, ["甲", "乙", "丙错戊", "己", "庚"]))
            self.assertIsNone(read("甲，乙丙。", [], items=[dict(text="甲乙", start_ms=20, end_ms=50),
                                                          dict(text="丙", start_ms=40, end_ms=60)]))
            self.assertEqual(read("。 ！？", []), [])
            self.assertEqual(read("[疑似]。", []), [])
            self.assertIsNone(read("[疑似]", []))
            self.assertIsNone(read("[疑似]甲。", []))
            self.assertIsNone(read("[疑似]。", [], text="[疑似]。"))
            self.assertIsNone(read("。", [], audio_sha256="b" * 64))
            self.assertIsNone(read("。", [], items={}))
            self.assertIsNone(read("甲。", []))

    def _write_bundle(
        self,
        root: Path,
        *,
        timestamped: bool = True,
        invalid_timing: bool = False,
        source_hash: str | None = None,
        quality_status: str | None = None,
        coverage_status: str | None = None,
        raw_payload=None,
    ) -> tuple[Path, str, Path, Path]:
        from zh_asr.audio_outcome import build_objective_result

        source = root / "source.mp3"
        source.write_bytes(b"synthetic source bytes")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        requested_hash = source_hash or digest
        raw = root / "sample.paraformer.raw.json"
        segment = {
            "start": -1 if invalid_timing else 100,
            "end": 0 if invalid_timing else 250,
            "spk": 0,
            "text": "第一句",
        }
        if timestamped:
            segment["timestamp"] = [[-1, 0]] if invalid_timing else [[100, 180], [180, 250]]
        if raw_payload is None:
            raw_payload = [{"sentence_info": [segment]}] if timestamped else [{"text": "全文转写"}]
        raw.write_text(json.dumps(raw_payload, ensure_ascii=False), encoding="utf-8")
        raw_hash = hashlib.sha256(raw.read_bytes()).hexdigest()
        objective = build_objective_result(
            audio_path=source,
            mode="quick",
            engines=["paraformer"],
            primary_text="第一句" if timestamped else "全文转写",
            primary_result=raw_payload,
            raw_artifacts=[
                {
                    "schema": "media.raw-artifact-ref.v1",
                    "role": "lexical_primary",
                    "engine": "paraformer",
                    "path": raw.name,
                    "size_bytes": raw.stat().st_size,
                    "sha256": raw_hash,
                }
            ],
        )
        if quality_status is not None:
            objective["quality"]["status"] = quality_status
        if coverage_status is not None:
            objective["coverage"] = {
                "status": coverage_status,
                "start_ms": 0,
                "end_ms": None,
                "intervals_ms": [],
                "excluded_ranges_ms": [],
                "overlap_ms": 0,
                "gap_ms": 250,
                "complete": False,
            }
        objective_path = root / "sample.paraformer.objective-result.json"
        objective_path.write_text(
            json.dumps(objective, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        snapshot = root / "jobs.json"
        snapshot.write_text(
            json.dumps(
                {
                    "schema": "agents.test-jobs.v1",
                    "jobs": [
                        {
                            "job_id": "job-1",
                            "status": "succeeded",
                            "request": {
                                "audio_sha256": requested_hash,
                                "mode": "quick",
                                "engine": "paraformer",
                                "audio": str(root / "missing-source-that-must-not-be-read.mp3"),
                            },
                            "outputs": {
                                "raw_json": str(raw),
                                "objective_result": str(objective_path),
                            },
                            "evidence_status": "not_applicable",
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return snapshot, digest, raw, objective_path

    def _write_batch_bundle(self, root: Path, *, timestamped=False):
        api, item = root / "api", root / "batch" / "run" / "item"
        api.mkdir()
        item.mkdir(parents=True)
        snapshot, digest, _, objective = self._write_bundle(
            api, timestamped=timestamped, quality_status="low_confidence", coverage_status="partial")
        final, review = item / "transcript.md", item / "quality.review.json"
        final.write_text("已有批量稿", encoding="utf-8")
        review.write_text(json.dumps({"status": "completed", "needs_review": True}), encoding="utf-8")
        audit = item / "strict.audit.json"
        audit.write_text(json.dumps({"status": "conflict", "needs_review": True, "evidence_status": "verified"}), encoding="utf-8")
        outputs = {key: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "size_bytes": path.stat().st_size}
                   for key, path in (("final", final), ("objective_result", objective), ("quality_review", review), ("audit_json", audit))}
        (item / "batch-item.json").write_text(json.dumps({"schema": "zh_asr.batch_item.v1",
            "identity": {"audio_sha256": digest, "engine": "paraformer"}, "outputs": outputs}), encoding="utf-8")
        return snapshot, digest, final, review

    def test_batch_discovery_retains_quality_and_reports_missing_timestamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshot, digest, final, review = self._write_batch_bundle(Path(tmp))
            snapshot.unlink()
            payload = read_transcript_readback(digest, snapshot)
            self.assertEqual(payload["artifact"]["transcript"]["path"], str(final))
            self.assertEqual(payload["quality"]["review"], {"status": "completed", "needs_review": True})
            self.assertEqual(payload["quality"]["audit"]["status"], "conflict")
            self.assertEqual(payload["quality"]["status"], "low_confidence")
            self.assertEqual(payload["coverage"]["status"], "partial")
            self.assertEqual(payload["gap"]["code"], "timestamps_unavailable")
            review.write_text("damaged", encoding="utf-8")
            payload = read_transcript_readback(digest, snapshot)
            self.assertEqual(payload["quality"]["review"]["status"], "unavailable")
            snapshot.write_text('{"jobs": []}', encoding="utf-8")
            final.write_text("changed", encoding="utf-8")
            self.assertEqual(read_transcript_readback(digest, snapshot)["gap"]["code"], "no_valid_transcript_artifact")
            self.assertEqual(read_transcript_readback("0" * 64, snapshot)["status"], "not_found")

    def test_single_and_batch_use_existing_priority_and_report_alternative(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshot, digest, final, _ = self._write_batch_bundle(Path(tmp), timestamped=True)
            batch = read_transcript_readback(digest, snapshot)
            self.assertEqual(batch["status"], "ok")
            self.assertEqual(batch["evidence_status"], "verified")
            job = json.loads(snapshot.read_bytes())["jobs"][0]
            job.update(evidence_status="verified", job_id="a-single")
            snapshot.write_text(json.dumps({"jobs": [job]}), encoding="utf-8")
            single = read_transcript_readback(digest, snapshot)
            self.assertEqual(single["artifact"]["job_id"], "a-single")
            self.assertEqual(single["lookup_scope"]["alternatives"][0]["transcript"]["path"], str(final))

    def _write_cloud_result(
        self,
        root: Path,
        source_hash: str,
        *,
        important_only: bool = False,
        chunks: list[dict[str, object]] | None = None,
    ) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        if chunks is None:
            chunks = [
                {
                    "index": 1,
                    "start_ms": 0,
                    "end_ms": 180_000,
                    "audio_sha256": "a" * 64,
                    "provider_request_id": "request-1",
                    "text": "服务台第一段。",
                },
                {
                    "index": 2,
                    "start_ms": 179_000,
                    "end_ms": 240_000,
                    "audio_sha256": "b" * 64,
                    "provider_request_id": "request-2",
                    "text": "服务台第二段。",
                },
            ]
        result = {
            "schema": "chineseasr.qwen-audio3-quality-review-result.v1",
            "job_id": "00000000-0000-4000-8000-000000000002",
            "model": "qwen-audio-3.0-asr-flash",
            "provider": "aliyun-bailian",
            "provider_endpoint": "https://example.invalid/cloud-asr",
            "purpose": "quality_review",
            "important_only": important_only,
            "status": "succeeded",
            "credential_result": "Success",
            "cloud_upload_performed": True,
            "source_audio_sha256": source_hash,
            "source_audio_bytes": 12_345,
            "chunks": chunks,
        }
        path = root / "cloud-job.result.json"
        path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return path

    def test_readback_returns_verified_hash_and_timestamped_segments(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshot, source_hash, raw, _objective = self._write_bundle(Path(tmp))
            payload = read_transcript_readback(source_hash, snapshot)
            expected_raw_hash = hashlib.sha256(raw.read_bytes()).hexdigest()

        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["source_audio_sha256"], source_hash)
        self.assertEqual(payload["segments"][0]["start_ms"], 100)
        self.assertEqual(payload["segments"][0]["end_ms"], 250)
        self.assertEqual(payload["segments"][0]["text"], "第一句")
        self.assertEqual(payload["segments"][0]["speaker"], 0)
        self.assertEqual(payload["segments"][0]["timestamp_granularity"], "sentence_with_subspans")
        self.assertEqual(
            payload["artifact"]["raw_json"]["sha256"],
            expected_raw_hash,
        )
        self.assertFalse(payload["lookup_scope"]["original_audio_read"])
        self.assertFalse(payload["lookup_scope"]["model_run"])

    def test_wrong_source_hash_returns_explicit_gap(self):
        from zh_asr.transcript_readback import read_transcript_readback

        with tempfile.TemporaryDirectory() as tmp:
            snapshot, _source_hash, _raw, _objective = self._write_bundle(Path(tmp))
            payload = read_transcript_readback("0" * 64, snapshot)

        self.assertEqual(payload["status"], "not_found")
        self.assertEqual(payload["gap"]["code"], "source_hash_not_in_jobs_snapshot")
        self.assertEqual(payload["segments"], [])

    def test_changed_raw_artifact_fails_hash_validation(self):
        from zh_asr.transcript_readback import read_transcript_readback

        with tempfile.TemporaryDirectory() as tmp:
            snapshot, source_hash, raw, _objective = self._write_bundle(Path(tmp))
            raw.write_text('{"sentence_info": [{"start": 100, "end": 250, "text": "被改写"}]}', encoding="utf-8")
            payload = read_transcript_readback(source_hash, snapshot)

        self.assertEqual(payload["status"], "gap")
        self.assertEqual(payload["gap"]["code"], "no_valid_transcript_artifact")
        self.assertEqual(payload["segments"], [])
        self.assertIn(
            "raw_artifact_sha256_mismatch",
            {item["reason"] for item in payload["lookup_scope"]["rejections"]},
        )

    def test_sentence_text_shifted_off_its_token_timestamps_is_rejected(self):
        from test_sentence_alignment import funasr_shifted_result
        from zh_asr.sentence_alignment import realign_sentence_info
        from zh_asr.transcript_readback import read_transcript_readback

        with tempfile.TemporaryDirectory() as tmp:
            shifted_root = Path(tmp) / "shifted"
            shifted_root.mkdir()
            snapshot, source_hash, _raw, _objective = self._write_bundle(
                shifted_root, raw_payload=funasr_shifted_result(raw_tokens=False)
            )
            shifted = read_transcript_readback(source_hash, snapshot)

            aligned_root = Path(tmp) / "aligned"
            aligned_root.mkdir()
            snapshot, source_hash, _raw, _objective = self._write_bundle(
                aligned_root, raw_payload=realign_sentence_info(funasr_shifted_result())
            )
            aligned = read_transcript_readback(source_hash, snapshot)

        self.assertEqual(shifted["status"], "gap")
        self.assertEqual(shifted["segments"], [])
        self.assertIn(
            "sentence_timestamps_misaligned",
            {item["reason"] for item in shifted["lookup_scope"]["rejections"]},
        )
        self.assertEqual(aligned["status"], "ok")
        self.assertEqual(
            [(item["start_ms"], item["text"]) for item in aligned["segments"]],
            [(0, "今天天气，"), (1000, "我们出去。"), (2000, "走走吧。")],
        )

    def test_missing_timestamps_returns_gap_without_guessing(self):
        from zh_asr.transcript_readback import read_transcript_readback

        with tempfile.TemporaryDirectory() as tmp:
            snapshot, source_hash, _raw, _objective = self._write_bundle(Path(tmp), timestamped=False)
            payload = read_transcript_readback(source_hash, snapshot)

        self.assertEqual(payload["status"], "gap")
        self.assertEqual(payload["gap"]["code"], "timestamps_unavailable")
        self.assertEqual(payload["segments"], [])
        self.assertEqual(payload["artifact"]["engine"], "paraformer")

    def test_invalid_timestamps_return_gap_without_normalizing_a_guess(self):
        from zh_asr.transcript_readback import read_transcript_readback

        with tempfile.TemporaryDirectory() as tmp:
            snapshot, source_hash, _raw, _objective = self._write_bundle(
                Path(tmp), invalid_timing=True
            )
            payload = read_transcript_readback(source_hash, snapshot)

        self.assertEqual(payload["status"], "gap")
        self.assertEqual(payload["gap"]["code"], "timestamps_unavailable")
        self.assertEqual(payload["segments"], [])

    def test_partial_coverage_and_low_confidence_are_preserved(self):
        from zh_asr.transcript_readback import read_transcript_readback

        with tempfile.TemporaryDirectory() as tmp:
            snapshot, source_hash, _raw, _objective = self._write_bundle(
                Path(tmp),
                quality_status="low_confidence",
                coverage_status="partial",
            )
            payload = read_transcript_readback(source_hash, snapshot)

        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["quality"]["status"], "low_confidence")
        self.assertEqual(payload["coverage"]["status"], "partial")
        self.assertFalse(payload["coverage"]["complete"])
        self.assertEqual(payload["coverage"]["gap_ms"], 250)

    def test_hash_bound_cloud_result_exposes_only_chunk_precision(self):
        from zh_asr.transcript_readback import read_transcript_readback

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_hash = hashlib.sha256(b"selected cloud source").hexdigest()
            snapshot = root / "jobs.json"
            snapshot.write_text(json.dumps({"jobs": []}), encoding="utf-8")
            cloud_root = root / "cloud-jobs"
            cloud_path = self._write_cloud_result(cloud_root, source_hash)
            cloud_hash = hashlib.sha256(cloud_path.read_bytes()).hexdigest()
            payload = read_transcript_readback(
                source_hash,
                snapshot,
                cloud_results_root=cloud_root,
            )

        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["artifact"]["job_id"], "00000000-0000-4000-8000-000000000002")
        self.assertEqual(payload["artifact"]["raw_json"]["sha256"], cloud_hash)
        self.assertEqual(payload["artifact"]["cloud_result"]["purpose"], "quality_review")
        self.assertFalse(payload["artifact"]["cloud_result"]["important_only"])
        self.assertEqual([item["timestamp_granularity"] for item in payload["segments"]], ["chunk", "chunk"])
        self.assertEqual([(item["start_ms"], item["end_ms"]) for item in payload["segments"]], [(0, 180_000), (179_000, 240_000)])
        self.assertEqual(payload["quality"]["status"], "unknown")
        self.assertFalse(payload["quality"]["accuracy_certified"])
        self.assertEqual(payload["coverage"]["status"], "partial")
        self.assertFalse(payload["coverage"]["complete"])
        self.assertEqual(payload["coverage"]["basis"], "cloud_chunk_ranges")
        self.assertEqual(
            payload["coverage"]["partial_reason"],
            "original_audio_duration_not_bound_by_cloud_result",
        )
        self.assertEqual(payload["coverage"]["overlap_ms"], 1_000)
        self.assertEqual(payload["lookup_scope"]["matching_cloud_results"], 1)
        self.assertFalse(payload["lookup_scope"]["original_audio_read"])
        self.assertFalse(payload["lookup_scope"]["model_run"])

    def test_successful_cloud_with_silent_chunk_keeps_full_transcript_reusable(self):
        from zh_asr.file_job import _reuse
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            digest = hashlib.sha256(b"selected cloud source").hexdigest()
            path = self._write_cloud_result(root / "outputs/cloud-jobs", digest)
            result = json.loads(path.read_bytes())
            result["chunks"][0]["text"] = ""
            result["chunks"][0].update(status="no_speech", provider_request_id=None)
            path.write_text(json.dumps(result), encoding="utf-8")
            reused = _reuse(digest, root)
            self.assertEqual((reused["status"], reused["timestamps"]), ("succeeded", "unavailable"))
            result["chunks"][1]["text"] = ""
            path.write_text(json.dumps(result), encoding="utf-8")
            self.assertEqual(_reuse(digest, root)["status"], "unavailable")

    def test_long_success_reuses_hash_bound_text_without_inventing_sentence_times(self):
        from zh_asr.audio_outcome import aggregate_objective_result
        from zh_asr.file_job import _reuse
        from zh_asr.strict_writer import write_strict_bundle
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "long.wav"
            source.write_bytes(b"synthetic selected long recording")
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            outputs = write_strict_bundle(audio_path=source, primary_engine="sensevoice",
                primary_result=[{"text": "完整录音转写"}], secondary_engine="paraformer",
                secondary_result=[{"text": "完整录音转写"}], out_dir=root / "chunk")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(dict(audio_sha256=digest, resolved_primary_engine="sensevoice",
                resolved_secondary_engine="paraformer", evidence_status=outputs["evidence_status"],
                chunks=[dict(chunk_id="chunk-1", status="succeeded", evidence_status=outputs["evidence_status"],
                    outputs={k: str(v) for k, v in outputs.items() if isinstance(v, Path)})])), encoding="utf-8")
            objective = root / "objective-result.json"
            objective.write_text(json.dumps(aggregate_objective_result(audio_path=source, mode="long-strict",
                engines=["sensevoice", "paraformer"], children=[json.loads(outputs["objective_result"].read_bytes())])), encoding="utf-8")
            snapshot = root / "outputs/api/jobs.json"
            snapshot.parent.mkdir(parents=True)
            snapshot.write_text(json.dumps({"jobs": [dict(job_id="long-job", status="succeeded",
                request=dict(mode="long-strict", audio_sha256=digest), outputs=dict(manifest=str(manifest),
                    transcript=str(outputs["final"]), objective_result=str(objective)))]}), encoding="utf-8")
            reused = _reuse(digest, root)
            self.assertEqual((reused["status"], reused["timestamps"]), ("succeeded", "unavailable"))
            self.assertEqual(reused["artifact"]["transcript"]["path"], str(outputs["final"]))
            outputs["primary_json"].write_text("damaged", encoding="utf-8")
            self.assertEqual(_reuse(digest, root)["status"], "unavailable")

    def test_file_job_keeps_validated_local_artifact_after_api_history_pruning(self):
        for timestamped in (True, False):
            with self.subTest(timestamped=timestamped):
                self._assert_file_job_survives_pruning(timestamped)

    def _assert_file_job_survives_pruning(self, timestamped):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            api = root / "outputs/api"
            api.mkdir(parents=True)
            snapshot, digest, raw, _ = self._write_bundle(api, timestamped=timestamped)
            final = api / "transcript.md"
            final.write_text("完整全文", encoding="utf-8")
            original = json.loads(snapshot.read_bytes())
            original["jobs"][0]["outputs"]["markdown"] = str(final)
            snapshot.write_text(json.dumps(original), encoding="utf-8")
            selected = read_transcript_readback(digest, snapshot)
            retained = api / "file-jobs" / (digest + ".json")
            retained.parent.mkdir()
            retained.write_text(json.dumps(dict(schema="zh_asr.file-job.v1", route="local",
                status="succeeded", source_audio_sha256=digest, job_id="job-1",
                artifact=selected["artifact"], evidence_status=selected["evidence_status"])), encoding="utf-8")
            snapshot.write_text('{"jobs": []}', encoding="utf-8")
            (api / "source.mp3").unlink()
            recovered = read_transcript_readback(digest, snapshot)
            self.assertEqual(recovered["status"], "ok" if timestamped else "gap")
            if not timestamped:
                self.assertEqual(recovered["gap"]["code"], "timestamps_unavailable")
            self.assertEqual(recovered["artifact"], selected["artifact"])
            self.assertTrue(recovered["lookup_scope"]["retained_file_job_found"])
            self.assertFalse(recovered["lookup_scope"]["original_audio_read"])
            from zh_asr.file_job import _reuse
            self.assertEqual(_reuse(digest, root)["status"], "succeeded")
            final.unlink()
            self.assertEqual(_reuse(digest, root)["status"], "unavailable")
            raw.write_text("damaged", encoding="utf-8")
            self.assertEqual(read_transcript_readback(digest, snapshot)["lookup_scope"]["valid_candidates"], 0)

    def test_cloud_quality_result_with_importance_label_is_rejected(self):
        from zh_asr.transcript_readback import read_transcript_readback

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_hash = hashlib.sha256(b"mislabeled cloud source").hexdigest()
            snapshot = root / "jobs.json"
            snapshot.write_text(json.dumps({"jobs": []}), encoding="utf-8")
            cloud_root = root / "cloud-jobs"
            self._write_cloud_result(cloud_root, source_hash, important_only=True)
            payload = read_transcript_readback(
                source_hash,
                snapshot,
                cloud_results_root=cloud_root,
            )

        self.assertEqual(payload["status"], "gap")
        self.assertEqual(payload["gap"]["code"], "no_valid_transcript_artifact")
        self.assertIn(
            "cloud_result_purpose_invalid",
            {item["reason"] for item in payload["lookup_scope"]["rejections"]},
        )

    def test_known_quality_local_result_is_preferred_over_cloud_result(self):
        from zh_asr.transcript_readback import read_transcript_readback

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot, source_hash, _raw, _objective = self._write_bundle(root)
            cloud_root = root / "cloud-jobs"
            self._write_cloud_result(cloud_root, source_hash)
            payload = read_transcript_readback(
                source_hash,
                snapshot,
                cloud_results_root=cloud_root,
            )

        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["artifact"]["job_id"], "job-1")
        self.assertNotEqual(payload["artifact"]["raw_artifact_role"], "cloud_result")

    def test_local_segment_precision_beats_same_quality_cloud_chunks(self):
        from zh_asr.transcript_readback import read_transcript_readback

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot, source_hash, _raw, _objective = self._write_bundle(
                root,
                raw_payload={
                    "segments": [{"start": 100, "end": 250, "text": "本地片段"}]
                },
                quality_status="unknown",
                coverage_status="partial",
            )
            cloud_root = root / "cloud-jobs"
            self._write_cloud_result(cloud_root, source_hash)
            payload = read_transcript_readback(
                source_hash,
                snapshot,
                cloud_results_root=cloud_root,
            )

        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["artifact"]["job_id"], "job-1")
        self.assertEqual(payload["segments"][0]["timestamp_granularity"], "segment")

    def test_duplicate_hash_prefers_quality_and_coverage_over_job_freshness(self):
        from zh_asr.audio_outcome import build_objective_result
        from zh_asr.transcript_readback import read_transcript_readback

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot, source_hash, _raw, _objective = self._write_bundle(
                root,
                quality_status="low_confidence",
                coverage_status="partial",
            )
            second = root / "second"
            second.mkdir()
            raw = second / "second.paraformer.raw.json"
            raw_payload = [
                {
                    "sentence_info": [
                        {"start": 300, "end": 420, "spk": 1, "text": "第二句"}
                    ]
                }
            ]
            raw.write_text(json.dumps(raw_payload, ensure_ascii=False), encoding="utf-8")
            raw_hash = hashlib.sha256(raw.read_bytes()).hexdigest()
            source = root / "source.mp3"
            objective = build_objective_result(
                audio_path=source,
                mode="quick",
                engines=["paraformer"],
                primary_text="第二句",
                primary_result=raw_payload,
                raw_artifacts=[
                    {
                        "schema": "media.raw-artifact-ref.v1",
                        "role": "lexical_primary",
                        "engine": "paraformer",
                        "path": raw.name,
                        "size_bytes": raw.stat().st_size,
                        "sha256": raw_hash,
                    }
                ],
            )
            objective["coverage"] = {
                "status": "complete",
                "start_ms": 0,
                "end_ms": 420,
                "intervals_ms": [],
                "excluded_ranges_ms": [],
                "overlap_ms": 0,
                "gap_ms": 0,
                "complete": True,
            }
            objective["quality"]["status"] = "sufficient"
            objective_path = second / "second.paraformer.objective-result.json"
            objective_path.write_text(
                json.dumps(objective, ensure_ascii=False), encoding="utf-8"
            )
            jobs = json.loads(snapshot.read_text(encoding="utf-8"))
            jobs["jobs"][0]["job_id"] = "job-new"
            jobs["jobs"].append(
                {
                    "job_id": "job-old",
                    "status": "succeeded",
                    "request": {
                        "audio_sha256": source_hash,
                        "mode": "quick",
                        "engine": "paraformer",
                        "audio": str(root / "another-missing-source.mp3"),
                    },
                    "outputs": {
                        "raw_json": str(raw),
                        "objective_result": str(objective_path),
                    },
                    "evidence_status": "verified",
                }
            )
            snapshot.write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf-8")
            payload = read_transcript_readback(source_hash, snapshot)

        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["artifact"]["job_id"], "job-old")
        self.assertEqual(payload["quality"]["status"], "sufficient")
        self.assertTrue(payload["coverage"]["complete"])
        self.assertEqual(payload["segments"][0]["text"], "第二句")

    def test_objective_source_hash_mismatch_is_rejected(self):
        from zh_asr.transcript_readback import read_transcript_readback

        with tempfile.TemporaryDirectory() as tmp:
            snapshot, source_hash, _raw, objective_path = self._write_bundle(Path(tmp))
            objective = json.loads(objective_path.read_text(encoding="utf-8"))
            objective["audio"]["raw_sha256"] = "1" * 64
            objective_path.write_text(json.dumps(objective, ensure_ascii=False), encoding="utf-8")
            payload = read_transcript_readback(source_hash, snapshot)

        self.assertEqual(payload["status"], "gap")
        self.assertIn(
            "objective_source_hash_mismatch",
            {item["reason"] for item in payload["lookup_scope"]["rejections"]},
        )

    def test_cli_exposes_json_readback_without_model_execution(self):
        from zh_asr.__main__ import main

        with tempfile.TemporaryDirectory() as tmp:
            snapshot, source_hash, _raw, _objective = self._write_bundle(Path(tmp))
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                returncode = main(
                    [
                        "transcript-readback",
                        "--audio-sha256",
                        source_hash,
                        "--jobs-snapshot",
                        str(snapshot),
                    ]
                )
            payload = json.loads(stdout.getvalue())

        self.assertEqual(returncode, 0)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["segments"][0]["start_ms"], 100)

    def test_artifact_identity_describes_the_bytes_actually_parsed(self):
        from zh_asr.result_writer import extract_segments
        from zh_asr.transcript_readback import read_transcript_readback

        with tempfile.TemporaryDirectory() as tmp:
            snapshot, source_hash, raw, objective = self._write_bundle(Path(tmp))
            before = {path: path.read_bytes() for path in (raw, objective)}

            def replace_artifacts_after_parse(value):
                for path, contents in before.items():
                    path.write_bytes(contents + b"\n ")
                return extract_segments(value)

            with mock.patch("zh_asr.transcript_readback.extract_segments", side_effect=replace_artifacts_after_parse):
                payload = read_transcript_readback(source_hash, snapshot)

        self.assertEqual(payload["status"], "ok")
        for key, path in (("raw_json", raw), ("objective_result", objective)):
            self.assertEqual(payload["artifact"][key]["sha256"], hashlib.sha256(before[path]).hexdigest())
            self.assertEqual(payload["artifact"][key]["size_bytes"], len(before[path]))

    def test_failed_execution_cannot_supply_successful_locations(self):
        from zh_asr.transcript_readback import read_transcript_readback

        with tempfile.TemporaryDirectory() as tmp:
            snapshot, source_hash, _raw, objective = self._write_bundle(Path(tmp))
            content = json.loads(objective.read_bytes())
            content["execution"]["status"] = "failed"
            objective.write_text(json.dumps(content), encoding="utf-8")
            payload = read_transcript_readback(source_hash, snapshot)

        self.assertEqual(payload["status"], "gap")
        self.assertEqual(payload["segments"], [])
        self.assertEqual(payload["lookup_scope"]["rejections"][0]["reason"], "objective_execution_not_completed")

    def test_pending_jobs_are_returned_without_truncating_rejection_count(self):
        from zh_asr.transcript_readback import read_transcript_readback

        with tempfile.TemporaryDirectory() as tmp:
            snapshot, source_hash, _raw, _objective = self._write_bundle(Path(tmp))
            job = json.loads(snapshot.read_bytes())["jobs"][0]
            snapshot.write_text(json.dumps({"jobs": [
                {**job, "job_id": f"pending-{i}", "status": "running"} for i in range(40)
            ]}), encoding="utf-8")
            payload = read_transcript_readback(source_hash, snapshot)

        self.assertEqual(payload["gap"]["code"], "job_execution_pending")
        self.assertEqual(payload["lookup_scope"]["pending_job_count"], 40)
        self.assertEqual(payload["lookup_scope"]["rejected_candidates"], 40)
        self.assertEqual(len(payload["lookup_scope"]["rejections"]), 32)
        self.assertEqual(payload["lookup_scope"]["pending_jobs"][0]["job_id"], "pending-0")

    def test_generic_segments_do_not_claim_sentence_precision(self):
        from zh_asr.transcript_readback import read_transcript_readback

        with tempfile.TemporaryDirectory() as tmp:
            snapshot, source_hash, _raw, _objective = self._write_bundle(Path(tmp), raw_payload={
                "segments": [{"start": 100, "end": 250, "text": "第一句"}]
            })
            payload = read_transcript_readback(source_hash, snapshot)

        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["segments"][0]["timestamp_granularity"], "segment")

    def test_contradictory_complete_flag_is_not_preferred_over_partial(self):
        from zh_asr.transcript_readback import read_transcript_readback

        with tempfile.TemporaryDirectory() as tmp:
            jobs = []
            for index, status in enumerate(("complete", "partial")):
                root = Path(tmp) / str(index)
                root.mkdir()
                snapshot, source_hash, _raw, _objective = self._write_bundle(root, coverage_status=status)
                job = json.loads(snapshot.read_bytes())["jobs"][0]
                jobs.append({**job, "job_id": status})
            snapshot.write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
            payload = read_transcript_readback(source_hash, snapshot)

        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["artifact"]["job_id"], "partial")


if __name__ == "__main__":
    unittest.main()
