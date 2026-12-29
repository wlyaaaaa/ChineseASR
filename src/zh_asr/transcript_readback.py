"""Read existing hash-bound ASR artifacts without running a model.

The readback route consumes the persisted local-job snapshot and retained
cloud-result artifacts.  It never opens the source audio.  This keeps the
media consumer independent from an ASR runtime while still allowing the owner
to verify that a returned transcript claims the requested source bytes.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Mapping

from .audio_outcome import validate_objective_result
from .result_writer import extract_segments, extract_text, text_sha256
from .sentence_alignment import sentence_alignment_failures
from .text_comparison import normalize_comparison, strip_audit_markers


READBACK_SCHEMA = "chinese-asr.transcript-readback.v1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)
_RAW_OUTPUT_KEYS = ("raw_json", "primary_raw_json", "secondary_raw_json")
_MAX_REJECTIONS = 32
_DEFAULT_CLOUD_RESULTS_ROOT = Path("outputs") / "cloud-jobs"
_CLOUD_RESULT_PURPOSES = {
    "chineseasr.qwen-audio3-important-result.v1": ("important_evidence", True),
    "chineseasr.qwen-audio3-quality-review-result.v1": ("quality_review", False),
    "chineseasr.qwen-audio3-transcription-result.v1": ("transcription", False),
}


def read_transcript_readback(
    audio_sha256: str,
    jobs_snapshot: Path | str = Path("outputs") / "api" / "jobs.json",
    cloud_results_root: Path | str = _DEFAULT_CLOUD_RESULTS_ROOT,
) -> dict[str, Any]:
    """Read the best existing transcript bundle for one source hash.

    The source hash is the only audio identity accepted by this API.  A
    matching job must carry the same hash in its request and in the objective
    sidecar.  A raw artifact is accepted only when the sidecar declares its
    path, size, and SHA-256 and those bytes still match.
    """

    try:
        requested_hash = _normalize_sha256(audio_sha256)
    except ValueError as exc:
        return _response(
            status="invalid_request",
            source_audio_sha256=str(audio_sha256 or ""),
            gap={"code": "invalid_audio_sha256", "message": str(exc)},
            lookup_scope={"original_audio_read": False, "model_run": False},
        )

    snapshot = Path(jobs_snapshot).expanduser().resolve()
    cloud_root = Path(cloud_results_root).expanduser().resolve()
    lookup_scope: dict[str, Any] = {
        "kind": "jobs_snapshot_and_cloud_result_artifacts",
        "jobs_snapshot": str(snapshot),
        "jobs_examined": 0,
        "matching_jobs": 0,
        "artifact_candidates_examined": 0,
        "cloud_results_root": str(cloud_root),
        "cloud_result_files_examined": 0,
        "matching_cloud_results": 0,
        "cloud_result_candidates_examined": 0,
        "valid_candidates": 0,
        "rejected_candidates": 0,
        "original_audio_read": False,
        "model_run": False,
    }

    try:
        payload = json.loads(snapshot.read_text(encoding="utf-8"))
    except FileNotFoundError:
        payload = {"jobs": []}
        lookup_scope["jobs_snapshot_gap"] = {
            "code": "jobs_snapshot_missing", "message": "The owner-managed jobs snapshot is unavailable."}
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        payload = {"jobs": []}
        lookup_scope["jobs_snapshot_gap"] = {
            "code": "jobs_snapshot_unreadable",
            "message": f"Could not read the owner-managed jobs snapshot: {type(exc).__name__}."}

    if not isinstance(payload, Mapping) or not isinstance(payload.get("jobs"), list):
        payload = {"jobs": []}
        lookup_scope["jobs_snapshot_gap"] = {
            "code": "jobs_snapshot_invalid", "message": "The owner-managed jobs snapshot has no jobs list."}

    jobs = list(payload["jobs"])
    retained = _read_file_job_snapshot(snapshot, requested_hash)
    lookup_scope["retained_file_job_found"] = retained is not None
    # A failed API finalization can coexist with a completed, verified local
    # bundle recovered under the same ID. Keep the failure and inspect both.
    if retained is not None and not any(
        job.get("job_id") == retained["job_id"] and job.get("status") != "failed"
        for job in jobs if isinstance(job, Mapping)
    ):
        jobs.append(retained)
    lookup_scope["jobs_examined"] = len(jobs)
    valid_candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    pending_jobs: list[dict[str, str]] = []

    for job in jobs:
        if not isinstance(job, Mapping):
            continue
        request = job.get("request")
        if not isinstance(request, Mapping):
            continue
        request_hash = str(request.get("audio_sha256") or "").strip().lower()
        if request_hash != requested_hash:
            continue
        lookup_scope["matching_jobs"] += 1

        job_id = str(job.get("job_id") or "")
        if request.get("channel_index") is not None:
            _record_rejection(rejected, job_id, "selected_channel_only")
            continue
        if job.get("status") not in (None, "succeeded"):
            if job.get("status") in {"queued", "pending", "running"}:
                pending_jobs.append({"job_id": job_id, "status": str(job["status"])})
            _record_rejection(rejected, job_id, "job_not_succeeded")
            continue

        outputs = job.get("outputs")
        if not isinstance(outputs, Mapping):
            _record_rejection(rejected, job_id, "job_outputs_missing")
            continue
        objective_value = outputs.get("objective_result")
        if not isinstance(objective_value, str) or not objective_value.strip():
            _record_rejection(rejected, job_id, "objective_result_missing")
            continue
        try:
            objective_path = _resolve_path(objective_value)
        except (OSError, RuntimeError, ValueError):
            _record_rejection(rejected, job_id, "objective_result_path_invalid")
            continue

        raw_values = _raw_output_values(outputs)
        if not raw_values:
            if request.get("mode") == "long-strict":
                candidate = _read_long_transcript(job, request_hash, objective_path)
                if candidate is not None:
                    root = objective_path.parent
                    if (_same_path(_resolve_path(outputs["manifest"]), root / "manifest.json")
                            and _same_path(_resolve_path(outputs["transcript"]), root / "transcript.md")):
                        try:
                            _long_text(objective_path, json.loads(objective_path.read_bytes()),
                                       request_hash, job, search=False, row=candidate)
                        except _INVALID_RECORD:
                            pass
                    valid_candidates.append(candidate)
                    continue
            _record_rejection(rejected, job_id, "raw_artifact_reference_missing")
            continue

        for output_key, raw_value in raw_values:
            lookup_scope["artifact_candidates_examined"] += 1
            candidate, reason = _inspect_candidate(
                job=job,
                request_hash=request_hash,
                output_key=output_key,
                raw_value=raw_value,
                objective_path=objective_path,
                transcript_path=outputs.get("final") or outputs.get("markdown") or outputs.get("transcript"),
            )
            if candidate is not None:
                candidate["artifact"].setdefault("transcript", {"path": None})
                valid_candidates.append(candidate)
            else:
                _record_rejection(rejected, job_id, reason, output_key)

    cloud_candidates, cloud_rejections, cloud_scope = _read_cloud_result_candidates(cloud_root, requested_hash)
    valid_candidates.extend(cloud_candidates)
    rejected.extend(cloud_rejections)
    lookup_scope.update(cloud_scope)
    batch_root = snapshot.parent.parent / "batch"
    valid_candidates.extend(_read_batch_candidates(batch_root, requested_hash, rejected))
    lookup_scope.update(kind="jobs_snapshot_cloud_and_batch_artifacts", batch_results_root=str(batch_root))
    if snapshot.parent.name == "api":
        valid_candidates.extend(_local_versions(snapshot, {requested_hash}, jobs, fallback=True))

    lookup_scope["valid_candidates"] = len(valid_candidates)
    lookup_scope["rejected_candidates"] = len(rejected)
    if rejected:
        lookup_scope["rejections"] = rejected[:_MAX_REJECTIONS]
    if pending_jobs:
        lookup_scope["pending_job_count"] = len(pending_jobs)
        lookup_scope["pending_jobs"] = pending_jobs[:_MAX_REJECTIONS]

    if not valid_candidates:
        if lookup_scope.get("jobs_snapshot_gap"):
            return _response(
                status="gap", source_audio_sha256=requested_hash,
                gap=lookup_scope["jobs_snapshot_gap"],
                lookup_scope=lookup_scope,
            )
        if (
            lookup_scope["matching_jobs"] == 0
            and lookup_scope["matching_cloud_results"] == 0
            and not rejected
        ):
            return _response(
                status="not_found",
                source_audio_sha256=requested_hash,
                gap={
                    "code": "source_hash_not_in_jobs_snapshot",
                    "message": "No retained local job or cloud result carries this source hash.",
                },
                lookup_scope=lookup_scope,
            )
        return _response(
            status="gap",
            source_audio_sha256=requested_hash,
            gap={
                "code": "job_execution_pending" if pending_jobs else "no_valid_transcript_artifact",
                "message": (
                    "A matching job is still pending; continue that job rather than submit another."
                    if pending_jobs else
                    "Matching jobs exist, but none has a completed transcript artifact passing the required checks; see rejections."
                ),
            },
            lookup_scope=lookup_scope,
        )

    selected = _select_candidate(valid_candidates)
    lookup_scope["alternatives"] = [c["artifact"] for c in valid_candidates if c is not selected]
    lookup_scope["selected_job_id"] = selected["job_id"]
    lookup_scope["selected_engine"] = selected["engine"]
    lookup_scope["segments_examined"] = selected["total_segments"]
    lookup_scope["segments_with_valid_timestamps"] = selected["timed_segments"]
    lookup_scope["segments_without_usable_timestamps"] = selected["total_segments"] - selected["timed_segments"]

    gap = None if selected["segments"] else {
        "code": "timestamps_unavailable", "message": "The matching transcript has no valid segment timestamps."}
    return _response(
        status="gap" if gap else "ok",
        gap=gap,
        source_audio_sha256=requested_hash,
        segments=selected["segments"],
        artifact=selected["artifact"],
        quality=selected["quality"],
        coverage=selected["coverage"],
        evidence_status=selected["evidence_status"],
        objective_outcome=selected["objective_outcome"],
        selection_reason=selected["selection_reason"],
        lookup_scope=lookup_scope,
    )


_INVALID_RECORD = (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, RuntimeError)


def read_transcript_versions(jobs_snapshot: Path | str, hashes=None, *, include_relistens=False) -> dict[str, list[dict]]:
    """Read complete retained texts; optionally append text-only AI relistens after ranking."""
    snapshot = Path(jobs_snapshot).resolve()
    wanted = None if hashes is None else {_normalize_sha256(h) for h in hashes}
    try:
        jobs = json.loads(snapshot.read_bytes())["jobs"]
    except _INVALID_RECORD:
        jobs = []
    versions = {}
    for version in _local_versions(snapshot, wanted, jobs):
        versions.setdefault(version["source_audio_sha256"], []).append(version)
    for path in snapshot.parent.parent.glob("cloud-jobs/*.result.json"):
        try:
            blob = path.read_bytes()
            digest = _normalize_sha256(json.loads(blob)["source_audio_sha256"])
            if wanted is not None and digest not in wanted:
                continue
            version, _, _ = _inspect_cloud_result_candidate(path, digest, blob)
            if version and version["text"] and not version["coverage"]["gap_ms"] and not version["coverage"]["start_ms"]:
                version["source_audio_sha256"] = digest
                versions.setdefault(digest, []).append(version)
        except _INVALID_RECORD:
            continue
    for rows in versions.values():
        rows.sort(key=_candidate_sort_key)
        if include_relistens:
            rows.extend(_relisten_texts(rows[:]))
    return versions


def _relisten_texts(rows):
    seen = set()
    for row in rows:
        artifact = row["artifact"]
        if not artifact.get("transcript") or artifact.get("unreviewed"):
            continue
        try:
            ref = artifact["transcript"]
            base = Path(ref["path"])
            path = base.with_suffix(".relisten.json")
            if path in seen or not path.is_file():
                continue
            payload = path.read_bytes()
            data = json.loads(payload.decode("utf-8"))
            if set(data) != {"schema", "source_audio_sha256", "base_transcript_sha256", "model",
                             "text", "text_sha256", "uncertainties", "notes"}:
                continue
            text, model = data["text"], data["model"]
            if (data["schema"] != "zh_asr.relisten.v1"
                    or data["source_audio_sha256"] != row["source_audio_sha256"]
                    or not isinstance(text, str) or not text.strip() or text_sha256(text) != data["text_sha256"]
                    or not isinstance(model, str) or not model.strip()
                    or not isinstance(data["notes"], str) or not isinstance(data["uncertainties"], list)
                    or not all(isinstance(item, str) for item in data["uncertainties"])):
                continue
            original = base.read_bytes()
            digest = hashlib.sha256(original).hexdigest()
            if digest != data["base_transcript_sha256"] or digest != ref.get("sha256", digest):
                continue
            seen.add(path)
            yield dict(source_audio_sha256=row["source_audio_sha256"], job_id=row["job_id"], engine=model,
                       text=text, segments=[], total_segments=0, timed_segments=0, evidence_status="unavailable",
                       objective_outcome="indeterminate", coverage={"status": "unknown"},
                       quality=dict(status="unknown", needs_review=True, lexical_truth_verified=False),
                       artifact=dict(mode="ai-relisten", model=model, job_id=row["job_id"],
                                     base_transcript=dict(path=str(base), sha256=digest, size_bytes=len(original)),
                                     relisten=dict(path=str(path), sha256=hashlib.sha256(payload).hexdigest(),
                                                   size_bytes=len(payload))),
                       selection_reason="AI relisten for text search only. No sentence times or speaker attribution.")
        except _INVALID_RECORD:
            continue


def _local_versions(snapshot, wanted, jobs, *, fallback=False):
    root = snapshot.parent.parent
    indexed = {}
    for job in jobs if isinstance(jobs, list) else []:
        try:
            indexed[_resolve_path(job["outputs"]["objective_result"])] = job
        except _INVALID_RECORD:
            continue
    for file in (snapshot.parent / "file-jobs").glob("*.json"):
        if _SHA256_RE.fullmatch(file.stem) and (wanted is None or file.stem in wanted):
            job = _read_file_job_snapshot(snapshot, file.stem, indexed)
            if job and job["outputs"].get("objective_result"):
                indexed[_resolve_path(job["outputs"]["objective_result"])] = job
    paths = set() if fallback else set(indexed)
    if snapshot.parent.name == "api":
        for pattern in ("api/*/*.objective-result.json", "api/*/objective-result.json",
                        "api/*/*/objective-result.json", "deferred-*/*/*.objective-result.json"):
            paths.update(root.glob(pattern))
        if not fallback:
            paths.update(root.glob("batch/*/batch-item.json"))
            paths.update(root.glob("batch/*/*/batch-item.json"))
    for path in sorted(paths):
        try:
            batch = path.name == "batch-item.json"
            obj = json.loads(path.read_bytes())
            digest = _normalize_sha256(obj["identity"]["audio_sha256"] if batch else obj["audio"]["raw_sha256"])
            if wanted is not None and digest not in wanted:
                continue
            if batch:
                item = _read_batch_candidates(path.parent, digest, [], paths=[path])[0]
                if item.get("text"):
                    yield {**item, "source_audio_sha256": digest}
                continue
            job = indexed.get(path)
            if job and (job.get("status") not in (None, "succeeded") or job["request"].get("channel_index") is not None
                        or _normalize_sha256(job["request"]["audio_sha256"]) != digest
                        or fallback and obj["request"]["mode"] != "strict"):
                continue
            job_info = job or {"job_id": str(path)}
            version = _local_text(path, obj, digest, job_info, fallback)
            if isinstance(version, list):
                for raw in version:
                    yield {**raw, "source_audio_sha256": digest}
            elif version and version["text"] and (not fallback or not job or version["segments"]):
                yield {**version, "source_audio_sha256": digest}
        except _INVALID_RECORD:
            continue


def _body(path):
    return path.read_text(encoding="utf-8").partition("\n## Transcript\n")[2].strip()


def _quick_path(objective_path):
    return objective_path.with_name(objective_path.name.removesuffix(".objective-result.json") + ".md")


def _quick_markdown(path, expected_text):
    data = path.read_bytes()
    header, marker, body = data.decode("utf-8").replace("\r\n", "\n").partition("\n## Transcript\n")
    if not marker or body.strip() != (expected_text or "_No speech text returned._"):
        raise ValueError("quick_transcript_mismatch")
    return header, dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))


def _local_text(path, obj, digest, job, fallback):
    if (obj["objective_outcome"] != "speech_transcribed" or obj["coverage"]["status"] != "complete"
            or obj["coverage"].get("gap_ms") or obj["coverage"].get("excluded_ranges_ms")):
        return
    mode = obj["request"]["mode"]
    if mode == "long-strict":
        return _long_text(path, obj, digest, job, search=not fallback)
    if mode not in ("quick", "strict") or obj["transcript_available"] is not True:
        return
    raw = next((r for r in obj["raw_artifacts"] if r["role"] == "lexical_primary"), None)
    source = dict(job=job, request_hash=digest, output_key="raw_json",
                  raw_value=str(path.parent / raw["path"]), objective_path=path)
    row, reason = _inspect_candidate(**source, allow_untimed=not fallback)
    # A shifted raw timeline is never usable. Only an independent alignment can replace it.
    shifted = reason == "sentence_timestamps_misaligned"
    if shifted and mode == "strict" and (path.parent / "quality/single.alignment.json").is_file():
        row, _ = _inspect_candidate(**source, allow_untimed=True)
    if not row:
        return
    if mode == "strict":
        from .audit import validate_strict_artifact_bundle
        receipt, data = _read_batch_record(obj["strict_receipt"], path.parent)
        records = json.loads(data)["artifacts"]
        files = {k: path.parent / r["path"] for k, r in records.items()}
        status, errors = validate_strict_artifact_bundle({**files, "receipt": receipt["path"]})
        if status not in ("verified", "provisional"):
            if not fallback and not job.get("artifact") and errors and all(
                    e["error"].endswith(" raw text does not match strict audit engine_evidence text") for e in errors):
                # Individual engine results remain independently bound. They cannot supply a reviewed file or timing.
                rows = []
                for ref in obj["raw_artifacts"]:
                    raw_row, _ = _inspect_candidate(job=job, request_hash=digest, output_key=ref["role"],
                        raw_value=str(path.parent / ref["path"]), objective_path=path)
                    if raw_row and raw_row["text"]:
                        raw_row["artifact"]["unreviewed"] = True
                        raw_row["quality"].update(status="unknown", needs_review=True)
                        raw_row.update(evidence_status="unavailable", segments=[], total_segments=0, timed_segments=0,
                                       selection_reason="Unreviewed engine text only. Strict audit did not match.")
                        rows.append(raw_row)
                return rows
            return
        final = files["final"]
        row["artifact"]["transcript"] = {"path": str(final)}
        row["evidence_status"] = status
        row["text"] = _body(final)
        row["artifact"]["receipt"] = receipt
        _strict_timing(path.parent, row, obj)
        if shifted and (status != "verified" or "alignment" not in row["artifact"]
                        or row["quality"].get("review", {}).get("status") != "completed"):
            return
    else:
        from .audit import _markdown_field
        header, row["artifact"]["transcript"] = _quick_markdown(_quick_path(path), row["text"])
        if (row["evidence_status"] == "unknown" and len(obj["raw_artifacts"]) == 1
                and _markdown_field(header, "Evidence status") == "not_applicable"
                and _markdown_field(header, "Engine") == row["engine"] == obj["request"].get("engine")
                and _markdown_field(header, "Objective result") == path.name
                and _markdown_field(header, "Objective outcome") == row["objective_outcome"]):
            row["evidence_status"] = "not_applicable"
    if (mode == "strict" and (fallback or status == "verified")
            and records["primary_json"]["sha256"] == row["artifact"]["raw_json"]["sha256"]):
        # The checked receipt binds the complete Markdown file, including its header.
        ref = records["final"]
        row["artifact"]["transcript"].update(sha256=ref["sha256"], size_bytes=ref["size_bytes"])
    return row


def _long_text(path, obj, digest, job, *, search, row=None):
    from .audio_outcome import long_transcript_available
    manifest, final = path.parent / "manifest.json", path.parent / "transcript.md"
    data = json.loads(manifest.read_bytes())
    if (data.get("channel_selection") or data["run_fingerprint"] != obj["request"]["run_fingerprint"]
            or not long_transcript_available(obj)):
        return
    if row is None:
        row = _read_long_transcript({**job, "outputs": dict(manifest=manifest, transcript=final)}, digest, path, search=search)
    if not row:
        return
    body = _body(final)
    if row["evidence_status"] == "unavailable":
        row["artifact"]["unreviewed"] = True
        row["text"] = re.sub(r"(?m)^### chunk-\d+ \[.*?\]\n\n", "", body)
        row["quality"].update(status="unknown", needs_review=True)
        row["selection_reason"] = "Retained whole text matches the primary engine. Unreviewed, no sentence timing."
    sections = re.split(r"(?m)^### (chunk-\d+) \[.*?\]\s*", body)
    clips, previous = [], ""
    for chunk, child, key, body in zip(data["chunks"], obj["children"], sections[1::2], sections[2::2], strict=True):
        outputs = chunk["outputs"]
        ref, _ = _read_batch_record(child["strict_receipt"], Path(outputs["receipt"]).parent)
        if key != chunk["chunk_id"] or key != child["chunk_id"] or Path(ref["path"]) != Path(outputs["receipt"]):
            return
        raw = _body(Path(outputs["final"]))
        overlap = re.match(r"<!-- timestamp-supported-overlap-removed: (\d+) chars -->\s*", body)
        size = int(overlap[1]) if overlap else 0
        text = body[overlap.end() if overlap else 0:].strip()
        if size and (size > len(raw) or not previous.endswith(raw[:size])):
            return
        if text != (raw[size:].strip() or ("[与上一分块精确重叠]" if raw else "[听不清]")):
            return
        if child["objective_outcome"] == "speech_transcribed" and not strip_audit_markers(raw).strip():
            return
        previous = raw
        clips.append((text, raw, size))
    if "text" not in row:
        row["text"] = "\n".join(text for text, _, _ in clips)
        _long_timing(path.parent, row, data, obj, clips)
    return row


def _long_timing(root, row, manifest, obj, clips):
    """Bind each machine paragraph to its own clip. Shared edges have no unique owner."""
    from .long_audio import ChunkSpec, _globalize_chunk_objective
    if (row["quality"]["review"]["status"] != "completed" or row["evidence_status"] != "verified"
            or obj["coverage"].get("gap_ms") or obj["coverage"].get("excluded_ranges_ms")):
        return
    chunks = manifest["chunks"]
    segments, refs, total = [], {}, 0
    try:
        model = json.loads((root / "quality.review.json").read_bytes())["alignment_model"]
        duration = obj["request"]["duration_ms"]
        if chunks[0]["start_ms"] != 0 or chunks[-1]["end_ms"] != duration:
            return
        for i, (c, child, (text, raw, removed)) in enumerate(zip(chunks, obj["children"], clips, strict=True)):
            start, end = c["start_ms"], c["end_ms"]
            left = chunks[i - 1]["end_ms"] if i else 0
            right = chunks[i + 1]["start_ms"] if i + 1 < len(chunks) else duration
            if not (0 <= start <= left <= end <= duration and start <= right <= end):
                return
            spec = ChunkSpec(c["chunk_id"], c["index"], start, end, Path(c["audio_path"]))
            outputs = c["outputs"]
            saved = json.loads(Path(outputs["objective_result"]).read_bytes())
            if (_globalize_chunk_objective(dict(saved, chunk_id=spec.chunk_id), spec) != child
                    or child["audio"]["coverage"]["start_ms"] != start
                    or child["audio"]["coverage"]["end_ms"] != end):
                return
            path = root / "quality" / (spec.chunk_id + ".alignment.json")
            ref = {}
            parts = None
            if (removed < len(raw) and child["objective_outcome"] == "speech_transcribed" and child["audio"]["raw_sha256"]
                    and Path(outputs.get("alignment_json") or "") == path):
                # The aligner saw the complete clip before the writer removed its shared prefix.
                parts = _aligned_sentences(path, child["audio"]["raw_sha256"], [{"text": raw}], ref,
                                           (end - start, model), merge_crossing_words=True)
            if not parts:
                total += max(1, len(_sentence_parts(text, join_punctuation=True)))
                continue
            # Parts cover the suffix after any leading punctuation. Use positions, never a text
            # search: the same words can occur again outside the shared interval.
            offset = len(raw) - sum(len(p["text"]) for p in parts)
            for part in parts:
                begin = offset
                offset += len(part["text"])
                if offset <= removed:
                    continue
                total += 1
                if begin < removed:
                    continue  # A cut inside this sentence has no separate start time.
                if removed and begin == removed:
                    part["text"] = part["text"].lstrip()
                a, b = start + part["start_ms"], start + part["end_ms"]
                if left <= a < b <= right:
                    refs[spec.chunk_id] = ref["alignment"]
                    segments.append(dict(part, start_ms=a, end_ms=b,
                                         raw_path=f"$.chunks[{i}]" + part["raw_path"][1:]))
    except _INVALID_RECORD:
        return
    row["total_segments"] = total
    if segments:
        row["artifact"]["chunk_alignments"] = refs
        row.update(segments=segments, timed_segments=len(segments),
                   selection_reason="Sentence times from matching machine transcript clips only.")


def _strict_timing(root, row, obj):
    text = strip_audit_markers(row["text"]).strip()
    # extract_text joins the original segments with newlines.
    lines = [s["text"] for s in row["segments"]]
    if "".join(lines) != text and (len(lines) != row["total_segments"] or "\n".join(lines) != text):
        row.update(segments=[], total_segments=0, timed_segments=0)
    try:
        review = json.loads((root / "quality.review.json").read_bytes())
        row["quality"]["review"] = {k: review[k] for k in ("status", "needs_review") if k in review}
        ref = {}
        path = root / "quality/single.alignment.json"
        digest = obj["audio"]["analysis_sha256"]
        local = (obj["analysis"]["duration_ms"], review["alignment_model"])
        recover = (not row["segments"] and row["evidence_status"] == "verified"
                   and review.get("status") == "completed")
        parts = _aligned_sentences(path, digest, [{"text": text}], ref, local)
        if parts is None and recover:
            # As for long clips, a word spanning punctuation has only one replay interval.
            # Use the original here so merged parts retain their audit labels.
            parts = _aligned_sentences(path, digest, [{"text": row["text"]}], ref, local, merge_crossing_words=True)
        elif parts and any(p["start_ms"] >= p["end_ms"] for p in parts):
            if not recover:
                return
            # Preserve the old fully timed projection. Restore audit labels on new partial matches only.
            original = _sentence_parts(row["text"])
            if [strip_audit_markers(s).strip() for s in original] != [p["text"].strip() for p in parts]:
                return
            for part, raw in zip(parts, original, strict=True):
                part["text"] = raw
        segments = [p for p in parts or () if p["start_ms"] < p["end_ms"]]
        if parts:
            row["total_segments"] = len(parts)
        if segments:
            row["artifact"].update(ref)
            row.update(segments=segments, timed_segments=len(segments))
    except _INVALID_RECORD:
        pass


def _read_file_job_snapshot(snapshot: Path, digest: str, indexed=None) -> dict | None:
    """One SHA-addressed record keeps successful local artifacts past API pruning."""
    try:
        state = json.loads((snapshot.parent / "file-jobs" / (digest + ".json")).read_bytes())
        if (state.get("schema") != "zh_asr.file-job.v1" or state.get("source_audio_sha256") != digest
                or state.get("route") != "local"
                or not (state.get("status") == "succeeded" or state.get("transcript_completed"))):
            return None
        artifact = state.get("artifact", {})
        outputs = dict(state.get("outputs", {}))
        if indexed is not None and artifact.get("objective_result", {}).get("path"):
            indexed[_resolve_path(artifact["objective_result"]["path"])] = {"status": "invalid"}
        for key in ("raw_json", "objective_result", "manifest", "transcript"):
            ref = artifact.get(key)
            if not isinstance(ref, Mapping) or not ref.get("path"):
                continue
            path = _resolve_path(ref["path"])
            if ref.get("sha256"):
                data = path.read_bytes()
                if len(data) != ref["size_bytes"] or hashlib.sha256(data).hexdigest() != ref["sha256"]:
                    return None
            outputs[key] = str(path)
        if not outputs:
            return None
        return dict(job_id=state.get("job_id") or "file:" + digest, status="succeeded", outputs=outputs,
            request=dict(audio_sha256=digest, mode=artifact.get("mode", "quick")),
            evidence_status=state.get("evidence_status", "unknown"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _stored_primary_matches(manifest, objective, transcript):
    """Verify an existing whole document independently of the second engine's semantic verdict."""
    from . import audit
    from .long_audio import ChunkSpec, _fmt_ms, _globalize_chunk_objective
    if (manifest["prepared_audio"]["source_sha256"] != objective["audio"]["raw_sha256"]
            or manifest["audio_size_bytes"] != objective["audio"]["size_bytes"] or not manifest["run_fingerprint"]
            or manifest["prepared_audio"]["derivative_sha256"] != manifest["prepared_audio_sha256"]):
        return False
    remaining = _body(transcript)
    for chunk, child in zip(manifest["chunks"], objective["children"], strict=True):
        outputs = chunk["outputs"]
        spec = ChunkSpec(chunk["chunk_id"], chunk["index"], chunk["start_ms"], chunk["end_ms"], Path(chunk["audio_path"]))
        saved = json.loads(Path(outputs["objective_result"]).read_bytes())
        paths, failures = audit._strict_bundle_paths(outputs)
        if (failures or chunk["status"] != "succeeded" or child["chunk_id"] != spec.chunk_id
                or saved["audio"]["raw_sha256"] != saved["idempotency_basis"]["source_audio_sha256"]
                or _globalize_chunk_objective(dict(saved, chunk_id=spec.chunk_id), spec) != child):
            return False
        receipt = json.loads(paths["receipt"].read_bytes())
        report = json.loads(paths["audit_json"].read_bytes())
        roles = {item["role"]: item for item in report["engine_evidence"]}
        primary = roles["lexical_primary"]
        raw = json.loads(paths["primary_json"].read_bytes())
        text = _body(paths["final"])
        section = f"### {spec.chunk_id} [{_fmt_ms(spec.start_ms)} - {_fmt_ms(spec.end_ms)}]\n\n{text}"
        if (audit._validate_bundle_receipt(paths, receipt) or audit._validate_audit_projection(
                paths=paths, audit=report, review=json.loads(paths["review_json"].read_bytes()), by_role=roles, receipt=receipt)
                or audit._strict_identity_error(primary, raw, paths["primary_json"], manifest["resolved_primary_engine"])
                or primary["execution_status"] != "succeeded" or primary.get("error") or audit._raw_error_text(raw)
                or primary["text"] != extract_text(raw)
                or not text or strip_audit_markers(text).strip() != extract_text(raw) or not remaining.startswith(section)):
            return False
        remaining = remaining[len(section):].lstrip("\n")
    return not remaining


def _selected_local_channel(objective, directory, manifest=None):
    """The source hash identifies the original, including when only one channel was processed."""
    request = objective.get("request", {})
    if request.get("channel_index") is not None:
        return True
    if request.get("mode") == "long-strict":
        if manifest is None:
            manifest = json.loads((directory / "manifest.json").read_bytes())
        return manifest.get("channel_selection") is not None
    if not objective.get("strict_receipt"):
        return False
    # Once a short job leaves jobs.json, only its bound engine provenance records this selection.
    receipt, raw = _read_batch_record(objective["strict_receipt"], directory)
    _, audit = _read_batch_record(json.loads(raw)["artifacts"]["audit_json"], Path(receipt["path"]).parent)
    return any(item.get("provenance", {}).get("channel_selection") is not None
               for item in json.loads(audit)["engine_evidence"])


def _long_review(path):
    summary = dict(status="unknown", needs_review=None, lexical_truth_verified=False)
    try:
        review = json.loads(path.read_bytes())
        if (review["schema"] == "zh_asr.quality_review.v1"
                and review["status"] in {"completed", "degraded", "failed"}
                and isinstance(review["needs_review"], bool)):
            summary.update(status=review["status"], needs_review=review["needs_review"])
    except _INVALID_RECORD:
        pass
    return summary


def _read_long_transcript(job: Mapping[str, Any], digest: str, objective_path: Path, *, search=False) -> dict | None:
    """Retain validated long-form text without inventing sentence timestamps."""
    from .service import _long_manifest_evidence
    try:
        outputs = job["outputs"]
        manifest_path = _resolve_path(outputs["manifest"])
        manifest = json.loads(manifest_path.read_bytes())
        objective = json.loads(objective_path.read_bytes())
        if (manifest.get("audio_sha256") != digest or validate_objective_result(objective)
                or job.get("request", {}).get("channel_index") is not None
                or _selected_local_channel(objective, manifest_path.parent, manifest)
                or objective["execution"]["status"] != "completed"
                or objective["audio"]["raw_sha256"] != digest
                or objective["idempotency_basis"]["source_audio_sha256"] != digest):
            return None
        evidence, failures = _long_manifest_evidence(str(manifest_path))
        transcript = _resolve_path(outputs["transcript"])
        if evidence not in {"verified", "provisional"} and not (
                search and evidence == "unavailable" and _stored_primary_matches(manifest, objective, transcript)):
            return None
        if not transcript.read_text(encoding="utf-8").strip():
            return None
        refs = {}
        for key, path in (("transcript", transcript), ("manifest", manifest_path), ("objective_result", objective_path)):
            data = path.read_bytes()
            refs[key] = dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
        summary = _long_review(manifest_path.with_name("quality.review.json"))
        return dict(job_id=str(job.get("job_id") or ""), engine=manifest.get("resolved_primary_engine", "unknown"),
            segments=[], total_segments=0, timed_segments=0, evidence_status=evidence,
            objective_outcome=objective["objective_outcome"],
            quality={**objective["quality"], "evidence_failures": failures, "review": summary},
            coverage=objective["coverage"], artifact={"job_id": job.get("job_id"), "mode": "long-strict", **refs},
            selection_reason="Selected a hash-bound long transcript with validated child bundles; sentence timing is unavailable.")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _batch_item_path(value: str, outputs: Mapping, item_dir: Path) -> Path:
    """Follow a moved result tree, but keep explicit references to separate artifacts."""
    stored = Path(value).expanduser()
    if not stored.is_absolute():
        return item_dir / stored
    saved_dir = Path(outputs["objective_result"]["path"]).parent
    final = next(key for key in ("final", "markdown", "transcript") if key in outputs)
    if saved_dir == Path(outputs[final]["path"]).parent and stored.is_relative_to(saved_dir):
        return item_dir / stored.relative_to(saved_dir)
    return stored


def _read_batch_candidates(root: Path, requested_hash: str, rejected: list, *, paths=None) -> list[dict[str, Any]]:
    candidates = []
    for path in sorted(root.rglob("batch-item.json")) if paths is None else paths:
        matches = False
        try:
            state = json.loads(path.read_bytes())
            identity = state["identity"]
            if state.get("schema") != "zh_asr.batch_item.v1" or str(identity["audio_sha256"]).lower() != requested_hash:
                continue
            matches = True
            outputs = state["outputs"]
            final_key = next(key for key in ("final", "markdown", "transcript") if key in outputs)

            def read_output(key):
                ref = outputs[key]
                delivered = _batch_item_path(ref["path"], outputs, path.parent)
                return _read_batch_record({**ref, "path": delivered.absolute()}, path.parent)

            final_ref, _ = read_output(final_key)
            objective_ref, data = read_output("objective_result")
            objective = json.loads(data)
            if (validate_objective_result(objective) or objective["execution"]["status"] != "completed"
                    or identity.get("channel_index") is not None
                    or _selected_local_channel(objective, Path(objective_ref["path"]).parent)
                    or objective["audio"]["raw_sha256"].lower() != requested_hash
                    or objective["idempotency_basis"]["source_audio_sha256"].lower() != requested_hash):
                raise ValueError("batch_objective_invalid")
            quality = copy.deepcopy(objective["quality"])
            summaries = (("quality_review", "review"), ("audit_json", "audit"), ("manifest", "manifest"))
            for key, summary_key in summaries:
                if key not in outputs:
                    continue
                try:
                    _, review_data = read_output(key)
                    review = json.loads(review_data)
                    if not isinstance(review, Mapping):
                        raise ValueError("batch_summary_not_object")
                    quality[summary_key] = {k: review[k] for k in
                        ("status", "needs_review", "conflict", "conflicts", "review_count", "evidence_status") if k in review}
                except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
                    quality[summary_key] = {"status": "unavailable"}
            evidence = (quality.get("audit") or quality.get("manifest") or {}).get("evidence_status", "unknown")
            job_id = f"batch:{path}"
            artifact = {"job_id": job_id, "batch_item": str(path),
                        "transcript": final_ref, "objective_result": objective_ref}
            engine = identity.get("engine") or identity.get("primary_engine") or "unknown"
            candidate = dict(job_id=job_id, engine=engine, segments=[],
                total_segments=0, timed_segments=0, quality=quality, coverage=objective["coverage"],
                evidence_status=evidence, objective_outcome=objective["objective_outcome"], artifact=artifact,
                selection_reason="Selected a hash-bound batch transcript by the existing candidate priority.")
            verified = _local_text(Path(objective_ref["path"]), objective, requested_hash, candidate, paths is None)
            if verified and verified["artifact"]["transcript"]["path"] == final_ref["path"]:
                if ({"alignment", "chunk_alignments"} & verified["artifact"].keys()
                        and quality.get("review", {}).get("status") == "unavailable"):
                    verified["artifact"].pop("alignment", None)
                    verified["artifact"].pop("chunk_alignments", None)
                    verified.update(segments=[], total_segments=0, timed_segments=0)
                if verified["artifact"].get("unreviewed"):
                    quality.update(verified["quality"])
                candidates.append({**verified, "quality": quality, "artifact": {**verified["artifact"], **artifact}})
                continue
            if paths is not None:
                continue
            for ref in objective.get("raw_artifacts", []):
                parsed, _ = _inspect_candidate(job={**candidate, "request": identity}, request_hash=requested_hash,
                    output_key="batch_raw", raw_value=str(_resolve_path(ref["path"], Path(objective_ref["path"]).parent)),
                    objective_path=Path(objective_ref["path"]))
                if parsed is not None and _candidate_sort_key(parsed) < _candidate_sort_key(candidate):
                    candidate = {**parsed, "quality": quality, "artifact": {**parsed["artifact"], **artifact}}
            candidates.append(candidate)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, StopIteration, RuntimeError):
            if matches:
                _record_rejection(rejected, str(path), "batch_artifact_invalid", "batch_item")
    return candidates


def _read_batch_record(ref: Mapping[str, Any], base: Path) -> tuple[dict, bytes]:
    path = _resolve_path(ref["path"], base)
    data = path.read_bytes()
    if len(data) != ref["size_bytes"] or hashlib.sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError("batch_artifact_hash_or_size_mismatch")
    return {**ref, "path": str(path)}, data


def _response(
    *,
    status: str,
    source_audio_sha256: str,
    segments: list[dict[str, Any]] | None = None,
    artifact: Mapping[str, Any] | None = None,
    quality: Mapping[str, Any] | None = None,
    coverage: Mapping[str, Any] | None = None,
    evidence_status: str | None = None,
    objective_outcome: str | None = None,
    selection_reason: str | None = None,
    gap: Mapping[str, Any] | None = None,
    lookup_scope: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "schema": READBACK_SCHEMA,
        "status": status,
        "source_audio_sha256": source_audio_sha256,
        "segments": list(segments or []),
    }
    for key, value in (("artifact", artifact), ("quality", quality), ("coverage", coverage), ("gap", gap)):
        if value is not None:
            result[key] = copy.deepcopy(dict(value))
    for key, label in (("evidence_status", evidence_status), ("objective_outcome", objective_outcome),
                       ("selection_reason", selection_reason)):
        if label is not None:
            result[key] = label
    result["lookup_scope"] = copy.deepcopy(dict(lookup_scope or {}))
    return result


def _normalize_sha256(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    if not _SHA256_RE.fullmatch(normalized):
        raise ValueError("audio SHA-256 must be exactly 64 hexadecimal characters")
    return normalized


def _raw_output_values(outputs: Mapping[str, Any]) -> list[tuple[str, str]]:
    values: list[tuple[str, str]] = []
    seen: set[str] = set()
    for key in _RAW_OUTPUT_KEYS:
        value = outputs.get(key)
        if not isinstance(value, str) or not value.strip():
            continue
        path_key = str(Path(value).expanduser())
        normalized = path_key.casefold()
        if normalized in seen:
            continue
        seen.add(normalized)
        values.append((key, value))
    return values


def _read_cloud_result_candidates(
    cloud_root: Path,
    requested_hash: str,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], dict[str, int]]:
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    scope = {
        "cloud_result_files_examined": 0,
        "matching_cloud_results": 0,
        "cloud_result_candidates_examined": 0,
    }
    try:
        paths = sorted(cloud_root.glob("*.result.json"), key=lambda path: path.name.casefold())
    except OSError:
        return candidates, rejected, scope

    for result_path in paths:
        if not result_path.is_file():
            continue
        scope["cloud_result_files_examined"] += 1
        candidate, matches_source, reason = _inspect_cloud_result_candidate(result_path, requested_hash)
        if not matches_source:
            continue
        scope["matching_cloud_results"] += 1
        scope["cloud_result_candidates_examined"] += 1
        if candidate is not None:
            candidates.append(candidate)
        else:
            _record_rejection(rejected, result_path.name.removesuffix(".result.json"), reason, "cloud_result")
    return candidates, rejected, scope


def _inspect_cloud_result_candidate(
    result_path: Path,
    requested_hash: str,
    result_bytes: bytes | None = None,
) -> tuple[dict[str, Any] | None, bool, str]:
    try:
        if result_bytes is None:
            result_bytes = result_path.read_bytes()
        result = json.loads(result_bytes)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None, False, ""
    if not isinstance(result, Mapping):
        return None, False, ""

    source_hash = str(result.get("source_audio_sha256") or "").strip().lower()
    if source_hash != requested_hash:
        return None, False, ""
    if result.get("selected_channel") is not None:
        return None, True, "selected_channel_only"

    expected = _CLOUD_RESULT_PURPOSES.get(str(result.get("schema") or ""))
    if expected is None:
        return None, True, "cloud_result_schema_invalid"
    expected_purpose, expected_important_only = expected
    if (
        result.get("status") != "succeeded"
        or result.get("credential_result") != "Success"
        or result.get("cloud_upload_performed") is not True
    ):
        return None, True, "cloud_result_not_succeeded"
    if result.get("important_only") is not expected_important_only or (
            result.get("purpose") != expected_purpose and not _original_important(result, expected_important_only)):
        return None, True, "cloud_result_purpose_invalid"
    job_id = str(result.get("job_id") or "").strip()
    model = str(result.get("model") or "").strip()
    provider = str(result.get("provider") or "").strip()
    source_bytes = result.get("source_audio_bytes")
    if not job_id or not model or not provider or type(source_bytes) is not int or source_bytes <= 0:
        return None, True, "cloud_result_identity_invalid"

    chunks = result.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        return None, True, "cloud_result_chunks_missing"
    segments, chunk_metadata, coverage = _normalize_cloud_chunks(chunks)
    if segments is None:
        return None, True, "cloud_result_chunks_invalid"
    if not segments:
        return None, True, "cloud_result_transcript_empty"

    result_hash = hashlib.sha256(result_bytes).hexdigest()
    artifact = {
        "job_id": job_id,
        "engine": model,
        "mode": expected_purpose,
        "raw_artifact_role": "cloud_result",
        "raw_json": {
            "path": str(result_path),
            "sha256": result_hash,
            "size_bytes": len(result_bytes),
        },
        "cloud_result": {
            "schema": str(result["schema"]),
            "provider": provider,
            "provider_endpoint": str(result.get("provider_endpoint") or ""),
            "purpose": expected_purpose,
            "important_only": expected_important_only,
            "credential_result": "Success",
            "cloud_upload_performed": True,
            "source_audio_bytes": source_bytes,
            "chunks": chunk_metadata,
        },
    }
    text = "\n".join(s["text"].strip() for s in segments)
    aligned = None
    if result.get("text", text) != text:
        # The original writer removed literal suffix/prefix overlaps of 2..200 characters.
        merged, previous = [], ""
        for segment in segments:
            value = segment["text"].strip()
            size = next((n for n in range(min(200, len(previous), len(value)), 1, -1) if previous.endswith(value[:n])), 0)
            merged.append(value[size:].strip())
            previous = value
        text = "\n".join(filter(None, merged))
        if "purpose" not in result and result["text"] != text:
            return None, True, "cloud_result_transcript_mismatch"
        if result["text"] == text and not coverage["start_ms"] and not coverage["gap_ms"]:
            # Bind to the retained deduplicated text, never the repeated chunk boundaries.
            for original in dict.fromkeys((text, "".join(merged))):
                aligned = _aligned_sentences(result_path.with_suffix(".alignment.json"), requested_hash,
                                             [{"text": original}], artifact)
                if aligned:
                    break
    else:
        aligned = _aligned_sentences(result_path.with_suffix(".alignment.json"), requested_hash, segments, artifact)
    return (
        {
            "job_id": job_id,
            "engine": model,
            "text": text if result.get("text", text) == text else "",
            "segments": aligned or segments,
            "total_segments": len(aligned or chunks),
            "timed_segments": len(aligned or segments),
            "quality": {
                "status": "unknown",
                "basis": "cloud_result_not_accuracy_certified",
                "accuracy_certified": False,
            },
            "coverage": coverage,
            "evidence_status": "not_applicable",
            "objective_outcome": "indeterminate",
            "artifact": artifact,
            "selection_reason": "Cloud transcript with local known-text alignment." if aligned else (
                "Selected a retained cloud result whose declared source hash matches the requested audio; "
                "its ranges are cloud chunks, not sentence timestamps, and cloud provenance is not an accuracy preference."
            ),
        },
        True,
        "",
    )


def _original_important(result, important):
    keys = ("schema job_id model provider provider_endpoint important_only status error_code error_message "
            "credential_result cloud_upload_performed text chunks started_utc completed_utc source_audio_sha256 source_audio_bytes")
    return (important and set(result) == set(keys.split()) and result["model"] == "qwen-audio-3.0-asr-flash"
            and result["provider"] == "aliyun-bailian" and result["provider_endpoint"] ==
            "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
            and result["started_utc"] and result["completed_utc"] and result["error_code"] == result["error_message"] == ""
            and isinstance(result["text"], str) and result["text"].strip() and isinstance(result["chunks"], list)
            and all(isinstance(c, dict) and set(c) == {"index", "start_ms", "end_ms", "audio_sha256",
                    "provider_request_id", "text"} for c in result["chunks"]))


def _punctuation_only(text):
    return (all(c.isspace() or unicodedata.category(c).startswith("P") for c in text)
            and not normalize_comparison(text))


def _sentence_parts(text, *, join_punctuation=False):
    parts = []
    for part in re.findall(r"[^，。！？；\n]+[，。！？；\n]*", text):
        # A closing quote after a full stop belongs to the same spoken interval.
        if join_punctuation and _punctuation_only(part):
            if parts:
                parts[-1] += part
        else:
            parts.append(part)
    return parts


def _aligned_sentences(path, digest, chunks, artifact, local=None, *, merge_crossing_words=False):
    """Return bound times, [] for verified punctuation-only local clips, or None on failure."""
    try:
        raw = path.read_bytes()
        data = json.loads(raw)
        original = "".join(s["text"] for s in chunks).strip()
        text = strip_audit_markers(original).strip() if local else original
        if local:
            if (data["schema"] != "zh_asr.forced_alignment.v1" or data["text"] != text or not digest
                    or not local[1] or (data["duration_ms"], data["model_identity"]) != local):
                return
            data["words"] = [dict(word=i["text"], start=i["start_ms"]/1000, end=i["end_ms"]/1000) for i in data["items"]]
            data["duration_seconds"] = data["duration_ms"]/1000
        elif data["schema"] != "zh_asr.alignment-entry.v1":
            return
        if (data["status"] != "succeeded"
                or data["audio_sha256"] != digest or data["text_sha256"] != text_sha256(text)
                or data["exact_text_coverage"] is not True):
            return
        if local and data["items"] == [] and text and _punctuation_only(text):
            return []
        words, sentences, index, previous = data["words"], [], 0, 0
        limit = round(data["duration_seconds"] * 1000)
        # Keep the original strict projection first. Recover new local times only
        # through the caller's verified, completed-review path.
        parts = iter(_sentence_parts(original, join_punctuation=not local or merge_crossing_words))
        merged = False
        for part in parts:
            target, matched, first = normalize_comparison(strip_audit_markers(part) if local else part), "", index
            while len(matched) < len(target):
                word = words[index]
                start, end = round(word["start"] * 1000), round(word["end"] * 1000)
                if not previous <= start <= end <= limit + 100:
                    return
                matched += normalize_comparison(word["word"])
                previous, index = min(end, limit), index + 1
                # A word has no internal timestamp. Keep the next real sentence/word boundary.
                while local and merge_crossing_words and len(matched) > len(target):
                    following = next(parts, "")
                    extension = normalize_comparison(strip_audit_markers(following))
                    if not extension or not matched.startswith(target):
                        return
                    part += following
                    target += extension
                    merged = True
            if matched != target or first == index:
                return
            start = round(words[first]["start"] * 1000)
            # Local callers count zero-duration parts as missing and never publish their times.
            if start >= previous and not local:
                return
            sentences.append(dict(text=part, start_ms=start, end_ms=previous, speaker=None,
                                  timestamp_granularity="sentence", raw_path=f"$.{'items' if local else 'words'}[{first}:{index}]"))
        if index == len(words) and sentences:
            if merged and normalize_comparison("".join(w["word"] for w in words)) != normalize_comparison(text):
                return
            artifact["alignment"] = dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), size_bytes=len(raw))
            return sentences
    except (OSError, ValueError, TypeError, IndexError, KeyError, OverflowError):
        return


def _normalize_cloud_chunks(
    chunks: list[Any],
) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]], dict[str, Any]]:
    indexed: list[tuple[int, int | float, int | float, dict[str, Any], dict[str, Any]]] = []
    seen_indexes: set[int] = set()
    for position, value in enumerate(chunks):
        if not isinstance(value, Mapping):
            return None, [], {}
        index = value.get("index")
        start = _valid_ms(value.get("start_ms"))
        end = _valid_ms(value.get("end_ms"))
        text = value.get("text")
        chunk_hash = str(value.get("audio_sha256") or "").strip().lower()
        provider_request_id = str(value.get("provider_request_id") or "").strip()
        if (
            type(index) is not int
            or index < 1
            or index in seen_indexes
            or start is None
            or end is None
            or end <= start
            or not isinstance(text, str)
            or not _SHA256_RE.fullmatch(chunk_hash)
            or (text.strip() and not provider_request_id)
            or (not text.strip() and value.get("status") != "no_speech")
        ):
            return None, [], {}
        seen_indexes.add(index)
        segment = {
            "start_ms": start,
            "end_ms": end,
            "text": text,
            "speaker": None,
            "timestamp_granularity": "chunk",
            "raw_path": f"$.chunks[{position}]",
        }
        metadata = {
            "index": index,
            "start_ms": start,
            "end_ms": end,
            "audio_sha256": chunk_hash,
            "provider_request_id": provider_request_id,
        }
        indexed.append((index, start, end, segment, metadata))

    indexed.sort(key=lambda item: (item[1], item[2], item[0]))
    coverage = _cloud_chunk_coverage([(item[1], item[2]) for item in indexed])
    return (
        [item[3] for item in indexed if item[3]["text"].strip()],
        [item[4] for item in indexed],
        coverage,
    )


def _cloud_chunk_coverage(
    ranges: list[tuple[int | float, int | float]],
) -> dict[str, Any]:
    merged: list[list[int | float]] = []
    overlap_ms: int | float = 0
    gap_ms: int | float = 0
    for start, end in ranges:
        if not merged:
            merged.append([start, end])
            continue
        previous = merged[-1]
        if start > previous[1]:
            gap_ms += start - previous[1]
            merged.append([start, end])
        else:
            overlap_ms += max(0, min(end, previous[1]) - start)
            if end > previous[1]:
                previous[1] = end
    return {
        "status": "partial",
        "complete": False,
        "basis": "cloud_chunk_ranges",
        "original_audio_coverage_verified": False,
        "partial_reason": "original_audio_duration_not_bound_by_cloud_result",
        "start_ms": merged[0][0],
        "end_ms": merged[-1][1],
        "intervals_ms": merged,
        "excluded_ranges_ms": [],
        "overlap_ms": overlap_ms,
        "gap_ms": gap_ms,
    }


def _inspect_candidate(
    *,
    job: Mapping[str, Any],
    request_hash: str,
    output_key: str,
    raw_value: str,
    objective_path: Path,
    allow_untimed: bool = False,
    transcript_path: str | Path | None = None,
) -> tuple[dict[str, Any] | None, str]:
    job_id = str(job.get("job_id") or "")
    try:
        raw_path = _resolve_path(raw_value)
    except (OSError, RuntimeError, ValueError):
        return None, "raw_artifact_path_invalid"
    if not raw_path.is_file():
        return None, "raw_artifact_missing"
    if not objective_path.is_file():
        return None, "objective_result_missing"

    try:
        objective_bytes = objective_path.read_bytes()
        objective = json.loads(objective_bytes)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None, "objective_result_unreadable"
    if not isinstance(objective, Mapping):
        return None, "objective_result_not_object"

    try:
        objective_failures = validate_objective_result(objective)
    except (TypeError, ValueError, KeyError, AttributeError):
        return None, "objective_sidecar_invalid"
    if objective_failures:
        return None, "objective_sidecar_invalid"
    if objective["execution"]["status"] != "completed":
        return None, "objective_execution_not_completed"
    try:
        if _selected_local_channel(objective, objective_path.parent):
            return None, "selected_channel_only"
    except _INVALID_RECORD:
        return None, "channel_provenance_unavailable"

    audio = objective.get("audio")
    if not isinstance(audio, Mapping):
        return None, "objective_source_hash_missing"
    objective_hash = str(audio.get("raw_sha256") or "").strip().lower()
    if objective_hash != request_hash:
        return None, "objective_source_hash_mismatch"
    basis = objective.get("idempotency_basis")
    if not isinstance(basis, Mapping) or str(basis.get("source_audio_sha256") or "").strip().lower() != request_hash:
        return None, "objective_basis_source_hash_mismatch"

    raw_ref, raw_ref_reason = _find_raw_ref(objective, raw_path, objective_path.parent)
    if raw_ref is None:
        return None, raw_ref_reason
    expected_hash = str(raw_ref.get("sha256") or "").strip().lower()
    try:
        raw_bytes = raw_path.read_bytes()
    except OSError:
        return None, "raw_artifact_unreadable"
    actual_hash = hashlib.sha256(raw_bytes).hexdigest()
    if actual_hash != expected_hash:
        return None, "raw_artifact_sha256_mismatch"
    declared_size = raw_ref.get("size_bytes")
    if type(declared_size) is not int or len(raw_bytes) != declared_size:
        return None, "raw_artifact_size_mismatch"

    try:
        raw_payload = json.loads(raw_bytes)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None, "raw_artifact_unreadable"
    drift = sentence_alignment_failures(raw_payload)
    if drift and not allow_untimed:
        return None, "sentence_timestamps_misaligned"
    segments, total_segments, timed_segments = ([], 0, 0) if drift else _normalize_segments(raw_payload)
    request = job.get("request")
    request = request if isinstance(request, Mapping) else {}
    engine = str(raw_ref.get("engine") or request.get("engine") or "unknown")
    quality = objective.get("quality")
    quality_payload = {
        "status": str(quality.get("status") or "unknown")
        if isinstance(quality, Mapping)
        else "unknown"
    }
    if objective.get("confidence") is not None:
        quality_payload["confidence"] = objective.get("confidence")
    coverage = objective.get("coverage")
    coverage_payload = copy.deepcopy(dict(coverage)) if isinstance(coverage, Mapping) else {}
    evidence_status = str(job.get("evidence_status") or "unknown")
    objective_result_hash = hashlib.sha256(objective_bytes).hexdigest()
    objective_request = objective.get("request")
    mode = str(
        request.get("mode")
        or (objective_request.get("mode") if isinstance(objective_request, Mapping) else None)
        or "unknown"
    )
    artifact = {
        "job_id": job_id,
        "engine": engine,
        "mode": mode,
        "raw_artifact_role": str(raw_ref.get("role") or output_key),
        "raw_json": {
            "path": str(raw_path),
            "sha256": actual_hash,
            "size_bytes": len(raw_bytes),
        },
        "objective_result": {
            "path": str(objective_path),
            "sha256": objective_result_hash,
            "size_bytes": len(objective_bytes),
        },
    }
    text = extract_text(raw_payload)
    if transcript_path:
        artifact["transcript"] = {"path": str(transcript_path)}
        if objective.get("strict_receipt"):
            try:
                receipt, data = _read_batch_record(objective["strict_receipt"], objective_path.parent)
                final, _ = _read_batch_record(json.loads(data)["artifacts"]["final"], Path(receipt["path"]).parent)
                if not _same_path(_resolve_path(transcript_path), Path(final["path"])):
                    return None, "strict_transcript_path_mismatch"
                artifact.update(receipt=receipt, transcript=final)
            except _INVALID_RECORD:
                return None, "strict_transcript_invalid"
        elif mode == "quick":
            try:
                expected = _quick_path(objective_path)
                target = _resolve_path(transcript_path)
                if _same_path(target, expected):
                    _, artifact["transcript"] = _quick_markdown(target, text)
                elif expected.is_file() or target.name.casefold() == expected.name.casefold():
                    return None, "quick_transcript_path_mismatch"
                # An older standalone text without the writer's Markdown file has no such binding.
            except _INVALID_RECORD:
                return None, "quick_transcript_invalid"
    selection_reason = (
        "Selected a valid timestamped artifact by timestamp availability, evidence, "
        "quality, coverage, and segment count; job freshness is not used as a quality claim."
    )
    return (
        {
            "job_id": job_id,
            "engine": engine,
            "text": text,
            "segments": segments,
            "total_segments": total_segments,
            "timed_segments": timed_segments,
            "quality": quality_payload,
            "coverage": coverage_payload,
            "evidence_status": evidence_status,
            "objective_outcome": str(objective.get("objective_outcome") or "indeterminate"),
            "artifact": artifact,
            "selection_reason": selection_reason,
        },
        "",
    )


def _find_raw_ref(
    objective: Mapping[str, Any],
    raw_path: Path,
    objective_parent: Path,
) -> tuple[Mapping[str, Any] | None, str]:
    refs = objective.get("raw_artifacts")
    if not isinstance(refs, list):
        return None, "objective_raw_artifact_refs_missing"
    for ref in refs:
        if not isinstance(ref, Mapping):
            continue
        value = ref.get("path")
        if not isinstance(value, str) or not value.strip():
            continue
        try:
            declared_path = _resolve_path(value, objective_parent)
        except (OSError, RuntimeError, ValueError):
            continue
        if _same_path(declared_path, raw_path):
            return ref, ""
    return None, "raw_artifact_not_declared_by_objective"


def _resolve_path(value: str | Path, base: Path | None = None) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute() and base is not None:
        path = base / path
    return path.resolve()


def _same_path(left: Path, right: Path) -> bool:
    return str(left).casefold() == str(right).casefold()


def _normalize_segments(raw_payload: Any) -> tuple[list[dict[str, Any]], int, int]:
    extracted = extract_segments(raw_payload)
    normalized: list[dict[str, Any]] = []
    for segment in extracted:
        start = _valid_ms(segment.start_ms)
        end = _valid_ms(segment.end_ms)
        if start is None or end is None or end <= start:
            continue
        node = _pointer_value(raw_payload, segment.raw_path)
        timestamp = _timestamp_spans(node.get("timestamp")) if isinstance(node, Mapping) else None
        if timestamp and any(left < start or right > end for left, right in timestamp):
            timestamp = None
        granularity = "sentence" if ".sentence_info[" in segment.raw_path else "segment"
        item: dict[str, Any] = {
            "start_ms": start,
            "end_ms": end,
            "text": segment.text,
            "speaker": segment.speaker,
            "timestamp_granularity": f"{granularity}_with_subspans" if timestamp else granularity,
            "raw_path": segment.raw_path,
        }
        if timestamp:
            item["timestamp"] = timestamp
        normalized.append(item)
    return normalized, len(extracted), len(normalized)


def _pointer_value(value: Any, pointer: str) -> Any:
    if pointer == "$":
        return value
    current = value
    cursor = 1
    while cursor < len(pointer):
        if pointer[cursor] == ".":
            end = cursor + 1
            while end < len(pointer) and pointer[end] not in ".[":
                end += 1
            if not isinstance(current, Mapping):
                return None
            current = current.get(pointer[cursor + 1 : end])
            cursor = end
            continue
        if pointer[cursor] == "[":
            end = pointer.find("]", cursor + 1)
            if end < 0 or not isinstance(current, list):
                return None
            try:
                current = current[int(pointer[cursor + 1 : end])]
            except (ValueError, IndexError):
                return None
            cursor = end + 1
            continue
        return None
    return current


def _valid_ms(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)) or value < 0:
        return None
    return int(value) if float(value).is_integer() else float(value)


def _timestamp_spans(value: Any) -> list[list[int | float]] | None:
    if not isinstance(value, list) or not value:
        return None
    spans: list[list[int | float]] = []
    for item in value:
        if not isinstance(item, list) or len(item) < 2:
            return None
        start = _valid_ms(item[0])
        end = _valid_ms(item[1])
        if start is None or end is None or end <= start:
            return None
        spans.append([start, end])
    return spans


def _select_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    return sorted(candidates, key=_candidate_sort_key)[0]


def _candidate_sort_key(candidate: Mapping[str, Any]) -> tuple[Any, ...]:
    # Keep existing usable timelines (including a different draft's cloud chunks) ahead of partial additions.
    partial = (candidate.get("total_segments") != candidate.get("timed_segments")
               and bool({"alignment", "chunk_alignments"} & candidate.get("artifact", {}).keys()))
    return (
        -int(bool(candidate.get("timed_segments"))),
        int(partial),
        -_evidence_rank(str(candidate.get("evidence_status") or "")),
        -_quality_rank(candidate.get("quality")),
        -_coverage_rank(candidate.get("coverage")),
        -_timestamp_precision_rank(candidate.get("segments")),
        -int(candidate.get("timed_segments") or 0),
        -_engine_rank(str(candidate.get("engine") or "")),
        -int(candidate.get("total_segments") or 0),
        str(candidate.get("job_id") or "").casefold(),
        str((candidate.get("artifact") or {}).get("raw_json", {}).get("path") or "").casefold(),
    )


def _evidence_rank(value: str) -> int:
    return {"verified": 3, "provisional": 2, "not_applicable": 1}.get(value, 0)


def _quality_rank(value: Any) -> int:
    status = value.get("status") if isinstance(value, Mapping) else ""
    return {"sufficient": 2, "low_confidence": 1}.get(str(status), 0)


def _coverage_rank(value: Any) -> int:
    if not isinstance(value, Mapping):
        return 0
    status = str(value.get("status") or "")
    if status == "complete" and value.get("complete") is True:
        return 1 if value.get("gap_ms") or value.get("excluded_ranges_ms") else 2
    return 1 if status == "partial" else 0


def _timestamp_precision_rank(value: Any) -> int:
    if not isinstance(value, list):
        return 0
    ranks = {
        "sentence_with_subspans": 3,
        "sentence": 2,
        "segment_with_subspans": 2,
        "segment": 2,
        "chunk": 1,
    }
    return max(
        (
            ranks.get(str(segment.get("timestamp_granularity") or ""), 0)
            for segment in value
            if isinstance(segment, Mapping)
        ),
        default=0,
    )


def _engine_rank(value: str) -> int:
    return {"fireredasr2-llm": 4, "qwen3-asr-1.7b": 3, "paraformer": 2}.get(value.casefold(), 1)


def _record_rejection(
    rejected: list[dict[str, str]],
    job_id: str,
    reason: str,
    output_key: str | None = None,
) -> None:
    item = {"job_id": job_id, "reason": reason}
    if output_key:
        item["artifact_key"] = output_key
    rejected.append(item)
