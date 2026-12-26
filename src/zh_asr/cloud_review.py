"""Cloud review routing, local audit signals and provider-error pause state.

This module neither counts provider credit nor sends audio. The cloud worker
keeps a visible job record for every attempted upload.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
import hashlib
import json
import re
from pathlib import Path
import shutil
from typing import Any
import uuid
import wave

from .text_comparison import normalize_comparison, strip_audit_markers
from .qwen_transport import websocket_request_id


class CloudReviewError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


_APIS = {"http", "websocket"}
STATE_SCHEMA = "zh_asr.auto_cloud_state.v1"
PUBLIC_STATUS_SCHEMA = "zh_asr.public_cloud_status.v1"
BEIJING = timezone(timedelta(hours=8))
PUBLIC_STOP_REASONS = {"free_quota_exhausted", "account_arrears", "balance_insufficient",
                       "model_unavailable", "access_denied"}


def _free_until(model: dict[str, Any]) -> datetime:
    value = model.get("free_until")
    if not isinstance(value, str):
        raise ValueError("free_until must be an ISO timestamp")
    cutoff = datetime.fromisoformat(value)
    if cutoff.tzinfo is None:
        raise ValueError("free_until needs a timezone")
    return cutoff


def free_period_expired(model: dict[str, Any], *, now: datetime | None = None) -> bool:
    """The configured Beijing-time cutoff is exclusive, with no usage estimate."""
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise ValueError("now needs a timezone")
    return current >= _free_until(model)


def all_automatic_models_expired(config: dict[str, Any], *,
                                 now: datetime | None = None) -> bool:
    profiles = set(config["routes"].values())
    return all(free_period_expired(config["models"][profile], now=now)
               for profile in profiles)


def pause_message(reason: str) -> str:
    if reason == "manual_pause":
        return "自动云复核已手动暂停，云端未跑"
    if reason == "free_period_expired":
        return "免费期已到期，云端未跑"
    if reason == "free_quota_exhausted":
        return "云端报免费额度用完，自动上云已停止"
    if reason == "cloud_state_unreadable":
        return "云端停用状态不可读，云端未跑"
    return "自动上云已停止，云端未跑；原因：" + reason


def load_cloud_config(path: Path) -> dict[str, Any]:
    import yaml

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        config = data["cloud_review"]
        models, routes = config["models"], config["routes"]
        if config["region"] != "cn-beijing" or not isinstance(models, dict):
            raise ValueError("invalid region or models")
        if not isinstance(config["credit_cycle"], str) or not config["credit_cycle"].strip():
            raise ValueError("credit_cycle must identify the current grant")
        for name, model in models.items():
            if not name or not isinstance(model, dict) or model["api"] not in _APIS:
                raise ValueError("invalid cloud model")
            if not isinstance(model["id"], str) or not model["id"].strip():
                raise ValueError("model id missing")
            _free_until(model)
            if not (1 <= int(model["max_chunk_sec"]) <= 180):
                raise ValueError("invalid chunk length")
            for capability in ("supports_speaker_diarization", "supports_keep_dialect",
                               "speaker_dialect_exclusive", "supports_vocabulary"):
                if capability in model and type(model[capability]) is not bool:
                    raise ValueError("invalid cloud model capability")
            if not isinstance(model.get("parameters", {}), dict):
                raise ValueError("invalid cloud model parameters")
            if model["api"] == "websocket":
                task = model.get("ws_task")
                if not isinstance(task, dict) or any(not isinstance(task.get(key), str)
                    for key in ("task_group", "task", "function")):
                    raise ValueError("invalid websocket task")
        if any(value not in models for value in routes.values()):
            raise ValueError("route references unknown model")
        if not {"short", "long", "speaker", "dialect", "hotwords"} <= routes.keys():
            raise ValueError("missing cloud route")
        return config
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise CloudReviewError("cloud_config_invalid") from exc


def select_model(config: dict[str, Any], *, duration_sec: float,
                 hotwords: dict[str, int] | None = None, speaker: bool = False,
                 dialect: bool = False) -> str:
    route = "speaker" if speaker else "dialect" if dialect else (
        "hotwords" if hotwords else "long" if duration_sec > 180 else "short"
    )
    return str(config["routes"][route])


def config_resume_signature(config: dict[str, Any]) -> str:
    """A new model, new cutoff or new grant reopens a provider pause."""
    selected = {"credit_cycle": config["credit_cycle"],
                "models": sorted({(config["models"][profile]["id"],
                                   config["models"][profile]["free_until"])
                                  for profile in config["routes"].values()})}
    data = json.dumps(selected, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError, UnicodeError):
        return None


def auto_cloud_status(path: Path, config: dict[str, Any], *,
                      now: datetime | None = None) -> dict[str, Any]:
    routed = {config["models"][profile]["id"]: config["models"][profile]["free_until"]
              for profile in set(config["routes"].values())}
    earliest = min(routed.values(), key=lambda value: datetime.fromisoformat(value))
    deadlines = {"free_until": earliest, "model_free_until": routed}

    def receipt(status: str, reason: str = "", **details: Any) -> dict[str, Any]:
        return {"status": status, "enabled": status == "running", "reason": reason,
                "failure_reason": details.pop("failure_reason", ""), **deadlines, **details}

    if not path.exists():
        state = None
    else:
        state = _read_json(path)
        if state is None or state.get("schema") != STATE_SCHEMA:
            return receipt("paused", "cloud_state_unreadable",
                           message=pause_message("cloud_state_unreadable"),
                           failure_reason="cloud_state_unreadable")
        if state.get("status") == "paused" and state.get("reason") == "manual_pause":
            return receipt("paused", "manual_pause", message=pause_message("manual_pause"),
                           manual_reason=str(state.get("manual_reason") or ""))
    if all_automatic_models_expired(config, now=now):
        return receipt("paused", "free_period_expired",
                       message=pause_message("free_period_expired"))
    if state is None:
        return receipt("running")
    if state.get("status") == "running":
        return receipt("running")
    if state.get("status") != "paused" or not state.get("reason"):
        return receipt("paused", "cloud_state_unreadable",
                       message=pause_message("cloud_state_unreadable"),
                       failure_reason="cloud_state_unreadable")
    if state.get("config_signature") != config_resume_signature(config):
        return receipt("running", "resumed_by_new_model_or_free_until")
    provider_error = str(state.get("provider_error") or "")
    return receipt("paused", str(state["reason"]),
                   message=pause_message(str(state["reason"])),
                   failure_reason=provider_error or str(state["reason"]),
                   provider_error=provider_error, model=str(state.get("model") or ""))


def public_cloud_status(state_path: Path, config: dict[str, Any], *,
                        now: datetime | None = None) -> dict[str, Any]:
    """Project-owned, content-free status for the public dashboard."""
    status = auto_cloud_status(state_path, config, now=now)
    reason = status["reason"]
    if reason == "cloud_state_unreadable":
        state = "unknown"
    elif reason == "manual_pause":
        state = "paused"
    elif reason == "free_period_expired":
        state = "expired"
    elif status["enabled"] is True:
        state = "auto"
    elif reason in PUBLIC_STOP_REASONS:
        state = "error"
    else:
        state = "unknown"

    latest: tuple[datetime, str] | None = None
    for result_path in state_path.parent.glob("*.result.json"):
        result = _read_json(result_path)
        if not result or result.get("status") not in {"succeeded", "failed"}:
            continue
        intent = _read_json(result_path.with_name(result_path.name.removesuffix(".result.json") + ".intent.json"))
        if not intent or intent.get("automatic_review") is not True:
            continue
        try:
            completed = datetime.fromisoformat(str(result["completed_utc"]).replace("Z", "+00:00"))
            if completed.tzinfo is None:
                continue
        except (KeyError, TypeError, ValueError):
            continue
        if latest is None or completed > latest[0]:
            latest = (completed, "success" if result["status"] == "succeeded" else "failed")

    cutoff = datetime.fromisoformat(status["free_until"]).astimezone(BEIJING).isoformat()
    return {"schema": PUBLIC_STATUS_SCHEMA, "state": state,
            "free_until": cutoff,
            "last_run_at": latest[0].astimezone(BEIJING).isoformat() if latest else None,
            "last_result": latest[1] if latest else "none",
            "failure_reason": reason if state == "error" else None}


def _write_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def pause_cloud(path: Path, config: dict[str, Any], *, reason: str,
                provider_error: str, model: str) -> None:
    current = _read_json(path)
    if current and current.get("schema") == STATE_SCHEMA and current.get("reason") == "manual_pause":
        return
    _write_state(path, {"schema": STATE_SCHEMA, "status": "paused", "reason": reason,
        "provider_error": provider_error, "model": model,
        "config_signature": config_resume_signature(config),
        "updated_utc": datetime.now(timezone.utc).isoformat()})


def pause_cloud_manually(path: Path, config: dict[str, Any], *, reason: str = "本人手动暂停") -> None:
    _write_state(path, {"schema": STATE_SCHEMA, "status": "paused",
        "reason": "manual_pause", "manual_reason": reason,
        "config_signature": config_resume_signature(config),
        "updated_utc": datetime.now(timezone.utc).isoformat()})


def resume_cloud(path: Path, config: dict[str, Any]) -> None:
    _write_state(path, {"schema": STATE_SCHEMA, "status": "running",
        "reason": "owner_requested_resume", "config_signature": config_resume_signature(config),
        "updated_utc": datetime.now(timezone.utc).isoformat()})


def stopping_error(code: str, credential_result: str = "",
                   provider_message: str = "") -> str | None:
    """Pause only billing, permission and retired/unavailable model failures."""
    normalized = "".join(char for char in code.casefold() if char.isalnum())
    detail = "".join(char for char in provider_message.casefold() if char.isalnum())
    combined = normalized + detail
    if ("freeallocatedquotaexceeded" in detail or
            any(part in combined for part in ("freequota", "freeexhaust", "freetieronly"))):
        return "free_quota_exhausted"
    if any(part in combined for part in ("arrear", "overdue", "outstandingbill", "unpaidfee")):
        return "account_arrears"
    if any(part in combined for part in ("insufficientbalance", "balanceinsufficient",
            "insufficientfund", "paymentrequired", "billingblocked", "budgetlimitexceeded")) or normalized == "http402":
        return "balance_insufficient"
    if any(part in combined for part in ("modelnotfound",
            "modelretired", "modeloffline", "modeldeprecated")) or normalized == "http404":
        return "model_unavailable"
    if ("commoditynotpurchased" in combined or "donothaveaccess" in combined or
            "permissiondenied" in combined or "accessdenied" in combined):
        return "access_denied"
    if credential_result == "Rate-Limited" or normalized.startswith("throttling") or normalized == "http429":
        return None
    if credential_result in {"Invalid", "Revoked", "Expired", "Permission-Denied"} or any(
            part in normalized for part in ("permissiondenied", "accessdenied",
                                       "unauthorized", "forbidden")) or normalized in {"http401", "http403"}:
        return "access_denied"
    return None


def local_review_signals(out_dir: Path, *, evidence_status: str = "",
                         important: bool = False, dialect: bool = False, audits=None) -> tuple[list[str], str]:
    """Read existing audit evidence; unknown lexical truth is not a clean result."""
    reasons: set[str] = set()
    if important:
        reasons.add("important_recording")
    if dialect:
        reasons.add("dialect")
    if evidence_status == "provisional":
        reasons.add("provisional_evidence")
    review = _read_json(out_dir / "quality.review.json")
    if review and review.get("needs_review") is True:
        reasons.add("quality_needs_review")
    if review:
        expected = {ref for ref, _ in audits} if audits is not None else None
        for entry in review.get("entries", []):
            if (expected is not None and isinstance(entry, dict) and entry.get("audit_sha256")
                    and entry["audit_sha256"] not in expected):
                raise ValueError("review refers to another audit")
            if isinstance(entry, dict) and entry.get("reasons"):
                reasons.add("local_review_entry")
    texts: list[str] = []
    if audits is None:
        paths = sorted(out_dir.glob("*.strict.audit.json")) or sorted(out_dir.glob("chunks/*/*.strict.audit.json"))
        records = map(_read_json, paths)
    else:
        records = (audit for _, audit in audits)
    for audit in records:
        if not audit:
            continue
        final = str(audit.get("final_text") or "")
        if final:
            texts.append(final)
        if "[疑似]" in final:
            reasons.add("suspected_text")
        if audit.get("needs_review") is True:
            reasons.add("audit_needs_review")
        left, right = str(audit.get("primary_text") or ""), str(audit.get("secondary_text") or "")
        if left and right and left != right:
            reasons.add("engine_disagreement")
        if "engine_failure" in audit.get("flags", []):
            reasons.add("engine_failure")
    manifest = _read_json(out_dir / "manifest.json")
    if manifest and manifest.get("evidence_status") == "provisional":
        reasons.add("provisional_evidence")
    return sorted(reasons), "\n".join(texts)


def compare_text(local: str, cloud: str, *, limit: int = 120) -> list[dict[str, str]]:
    """Flag lexical disagreements without declaring either transcript correct."""
    local = normalize_comparison(strip_audit_markers(local))
    cloud = normalize_comparison(cloud)
    changes = []
    for operation, a, b, c, d in SequenceMatcher(
        a=local, b=cloud, autojunk=False
    ).get_opcodes():
        if operation != "equal":
            changes.append({"kind": operation, "local": local[a:b], "cloud": cloud[c:d],
                "local_context": local[max(0, a-12):min(len(local), b+12)],
                "cloud_context": cloud[max(0, c-12):min(len(cloud), d+12)]})
        if len(changes) >= limit:
            break
    return changes


INTENT_SCHEMA = "zh_asr.cloud_review_intent.v1"
TRANSPORT_SCHEMA = "passwordcenter.vendor-request.v1"
PROVIDER_SCHEMA = "zh_asr.dashscope_transport_result.v1"
IMPORTANT_RESULT_SCHEMA = "chineseasr.qwen-audio3-important-result.v1"
QUALITY_RESULT_SCHEMA = "chineseasr.qwen-audio3-quality-review-result.v1"
TRANSCRIPTION_RESULT_SCHEMA = "chineseasr.qwen-audio3-transcription-result.v1"


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _bounded_intent(path: Path, root: Path, *, require_audio: bool = True) -> dict[str, Any]:
    try:
        if not path.resolve().is_relative_to(root.resolve()) or path.stat().st_size > 1024 * 1024:
            raise ValueError("intent outside request root or too large")
        intent = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(intent, dict) or intent.get("schema") != INTENT_SCHEMA:
            raise ValueError("intent schema")
        job_id = str(uuid.UUID(str(intent["job_id"])))
        if path.name != job_id + ".intent.json":
            raise ValueError("intent job binding")
        if intent.get("cloud_upload_authorized") is not True:
            raise ValueError("cloud authorization missing")
        purpose = intent.get("purpose")
        cloud_first = intent.get("cloud_first") is True
        if purpose not in {"important_evidence", "quality_review", "transcription"}:
            raise ValueError("intent purpose")
        if cloud_first and (intent.get("automatic_review") is not True or purpose == "quality_review"):
            raise ValueError("cloud first requires automatic transcription")
        if purpose == "transcription" and not cloud_first:
            raise ValueError("transcription requires cloud first")
        if purpose == "important_evidence" and intent.get("importance") != "important":
            raise ValueError("importance missing")
        if purpose != "important_evidence" and "importance" in intent:
            raise ValueError("quality purpose conflict")
        audio = Path(str(intent["audio_path"]))
        if not audio.is_absolute() or (require_audio and not audio.is_file()):
            raise ValueError("audio missing")
        local = intent.get("local_out_dir")
        if local and (not Path(str(local)).is_absolute() or (require_audio and not Path(str(local)).is_dir())):
            raise ValueError("local review missing")
        if intent.get("automatic_review") and not cloud_first and not local:
            raise ValueError("automatic review needs local result")
        intent["job_id"] = job_id
        intent["audio_path"] = str(audio.resolve())
        return intent
    except (OSError, ValueError, KeyError, TypeError, UnicodeError) as exc:
        raise CloudReviewError("cloud_intent_invalid") from exc


def _split_prepared_wav(source: Path, output_dir: Path, *,
                        chunk_sec: int, overlap_sec: int,
                        max_chunk_sec: int | None = None) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    with wave.open(str(source), "rb") as reader:
        if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) != (16000, 1, 2):
            raise CloudReviewError("prepared_audio_format_invalid")
        total = reader.getnframes()
        if total == 0:
            raise CloudReviewError("audio_empty")
        frames_per_chunk = 16000 * min(chunk_sec, max_chunk_sec or chunk_sec)
        overlap = 16000 * overlap_sec
        step = frames_per_chunk - overlap
        count = max(1, (total - overlap + step - 1) // step)
        # Distribute the non-overlap frames evenly so a tiny remainder never
        # becomes a separate tail and every chunk stays within both limits.
        span = total - overlap
        chunks = []
        for index in range(count):
            start = index * span // count
            end = (index + 1) * span // count + overlap
            reader.setpos(start)
            path = output_dir / f"chunk-{len(chunks)+1:06d}.wav"
            with wave.open(str(path), "wb") as writer:
                writer.setnchannels(1)
                writer.setsampwidth(2)
                writer.setframerate(16000)
                writer.writeframes(reader.readframes(end - start))
            chunks.append({"index": len(chunks) + 1, "start_ms": round(start / 16),
                "end_ms": round(end / 16), "path": str(path.resolve()),
                "audio_sha256": _file_hash(path)})
    return chunks


def bound_local_review(intent: dict, source_hash: str) -> tuple[list[str], str]:
    """Only compare audits bound by this local result, including after a delayed response."""
    from .transcript_readback import _read_batch_record

    root = Path(intent["local_out_dir"])
    channel = intent.get("channel_index")

    def check_channel(selection):
        if selection is None:
            if channel is not None:
                raise ValueError
        elif (selection["source_sha256"] != source_hash or type(channel) is not int
              or type(selection["selected_channel"]) is not int or selection["selected_channel"] != channel):
            raise ValueError

    try:
        path, = root.glob("*objective-result.json")
        data = path.read_bytes()
        version = hashlib.sha256(data).hexdigest()
        obj = json.loads(data)
        request = obj["request"]
        if (not re.fullmatch(r"[0-9a-f]{64}", source_hash) or obj["audio"]["raw_sha256"] != source_hash
                or intent.get("local_objective_sha256", version) != version
                or request.get("channel_index", channel) != channel):
            raise ValueError
        audits = []

        def read_audit(record, directory):
            ref, raw = _read_batch_record(record["strict_receipt"], directory)
            audit_ref = json.loads(raw)["artifacts"]["audit_json"]
            audit, raw = _read_batch_record(audit_ref, Path(ref["path"]).parent)
            audits.append((audit["sha256"], json.loads(raw)))
            return Path(ref["path"]), Path(audit["path"])

        if request["mode"] == "long-strict":
            manifest = json.loads((root / "manifest.json").read_bytes())
            if (manifest["audio_sha256"] != source_hash or not manifest["run_fingerprint"]
                    or manifest["run_fingerprint"] != request["run_fingerprint"]):
                raise ValueError
            check_channel(manifest.get("channel_selection"))
            for part, child in zip(manifest["chunks"], obj["children"], strict=True):
                outputs = part["outputs"]
                paths = Path(outputs["receipt"]).resolve(), Path(outputs["audit_json"]).resolve()
                if (part["chunk_id"] != child["chunk_id"] or
                        read_audit(child, paths[0].parent) != paths):
                    raise ValueError
            if not audits:
                raise ValueError
        elif request["mode"] == "strict":
            read_audit(obj, root)
            first, second = audits[0][1]["engine_evidence"]
            for engine in (first, second):
                check_channel(engine.get("provenance", {}).get("channel_selection"))
        elif request["mode"] != "quick" or channel is not None:
            raise ValueError
        intent["local_objective_sha256"] = version
        return local_review_signals(root, evidence_status=str(intent.get("evidence_status") or ""),
            important=intent["purpose"] == "important_evidence", dialect=bool(intent.get("keep_dialect")),
            audits=audits)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        raise CloudReviewError("local_review_binding_invalid") from exc


def _local_sidecar(intent: dict[str, Any], result: dict[str, Any], local_text: str) -> None:
    local = intent.get("local_out_dir")
    if not local:
        return
    cloud_text = str(result.get("text") or "")
    payload = {"schema": "zh_asr.cloud_review.v1", "status": result["status"],
        "model": result.get("model"), "purpose": result.get("purpose"),
        "cloud_job_id": intent["job_id"], "cloud_result_path": result.get("result_path", ""),
        "source_audio_sha256": result.get("source_audio_sha256"),
        "selected_channel": intent.get("channel_index"),
        "local_text": local_text, "cloud_text": cloud_text,
        "disagreement": compare_text(local_text, cloud_text) if local_text and cloud_text else [],
        "error_code": result.get("error_code", ""),
        "pause_reason": result.get("pause_reason", ""),
        "message": result.get("message", ""),
        "billing_warning": result.get("billing_warning", ""),
        "cloud_upload_performed": result.get("cloud_upload_performed", False),
        "local_text_rewritten": False}
    _write_state(Path(local) / "cloud.review.json", payload)


def prepare_cloud_request(intent_path: Path, root: Path, config_path: Path, *,
                          state_path: Path | None = None,
                          resume_job_id: str = "",
                          now: datetime | None = None) -> dict[str, Any]:
    """Prepare all audio and model policy before direct transmission."""
    from .audio_frontend import prepare_pcm16_mono
    from .audio_quality import extract_channel

    root = root.resolve()
    intent = _bounded_intent(intent_path, root)
    config = load_cloud_config(config_path)
    automatic = intent.get("automatic_review") is True
    cloud_first = intent.get("cloud_first") is True
    local = intent.get("local_out_dir")
    source = Path(intent["audio_path"])
    source_hash = _file_hash(source) if local else None
    reasons, local_text = bound_local_review(intent, source_hash) if local else (
            (["important_recording"] if intent["purpose"] == "important_evidence" else []), "")
    if automatic and not cloud_first and not reasons:
        return {"status": "blocked", "error_code": "not_a_difficult_recording"}
    state = auto_cloud_status(state_path or root / "auto-cloud-state.json", config, now=now)
    if automatic and state["status"] == "paused":
        response = {"status": "skipped", "error_code": "auto_cloud_paused",
                    "pause_reason": state["reason"], "message": state.get("message") or pause_message(state["reason"]),
                    "cloud_upload_performed": False}
        if local:
            response["source_audio_sha256"] = source_hash
            _local_sidecar(intent, response, local_text)
        return response
    source_hash = source_hash or _file_hash(source)
    work = root / (intent["job_id"] + ".work")
    fresh_work = not work.exists()
    work.mkdir(parents=True, exist_ok=True)
    selected, selection = source, None
    if intent.get("channel_index") is not None:
        selected, selection = extract_channel(source, int(intent["channel_index"]),
                                      work / "selected-channel")
    prepared = prepare_pcm16_mono(selected, work / "prepared", materialize_owner=True,
                                  in_process_wav=True)
    if local and (prepared.source_sha256 != (selection["derivative_sha256"] if selection else source_hash)
                  or (selection and selection["source_sha256"] != source_hash)):
        raise CloudReviewError("local_review_binding_invalid")
    duration_sec = prepared.duration_sec
    profile = str(intent.get("model_profile") or select_model(config,
        duration_sec=duration_sec, hotwords=intent.get("hotwords") or {},
        speaker=bool(intent.get("speaker_diarization")),
        dialect=bool(intent.get("keep_dialect"))))
    if profile not in config["models"]:
        raise CloudReviewError("model_profile_invalid")
    model = config["models"][profile]
    protocol = model["api"]
    speaker = bool(intent.get("speaker_diarization"))
    dialect = bool(intent.get("keep_dialect"))
    if speaker and (protocol != "http" or not model.get("supports_speaker_diarization", False)):
        raise CloudReviewError("speaker_model_required")
    if dialect and not model.get("supports_keep_dialect", False):
        raise CloudReviewError("dialect_model_required")
    if speaker and dialect and model.get("speaker_dialect_exclusive", False):
        raise CloudReviewError("speaker_and_dialect_conflict")
    expired = free_period_expired(model, now=now)
    if automatic and expired:
        response = {"status": "skipped", "error_code": "free_period_expired",
                    "pause_reason": "free_period_expired",
                    "message": pause_message("free_period_expired"),
                    "model": model["id"], "source_audio_sha256": source_hash,
                    "cloud_upload_performed": False}
        if local:
            _, local_text = bound_local_review(intent, source_hash)
            _local_sidecar(intent, response, local_text)
        return response
    billing_warning = ("免费期已到期，本次显式上传可能计费" if expired else "")
    try:
        chunk_sec = min(int(intent.get("chunk_sec", 180)), int(model["max_chunk_sec"]))
        overlap_sec = int(intent.get("overlap_sec", 1))
    except (ValueError, TypeError) as exc:
        raise CloudReviewError("chunk_policy_invalid") from exc
    if chunk_sec < 1 or overlap_sec < 0 or overlap_sec >= chunk_sec:
        raise CloudReviewError("chunk_policy_invalid")
    hotwords = intent.get("hotwords") or {}
    if (not isinstance(hotwords, dict) or len(hotwords) > 2000 or
            any(not isinstance(word, str) or not word.strip() or
                type(weight) is not int or weight not in (1, 2, 3, 4, 5, 50)
                for word, weight in hotwords.items())):
        raise CloudReviewError("hotwords_invalid")
    if hotwords and not model.get("supports_vocabulary", False):
        raise CloudReviewError("vocabulary_model_required")
    parameters = dict(model.get("parameters") or {})
    parameters.update({"format": "wav" if protocol == "http" else "pcm",
                       "sample_rate": "16000" if protocol == "http" else 16000})
    if speaker:
        parameters["speaker_diarization_enabled"] = True
    if dialect:
        parameters["keep_dialect"] = True
    if hotwords:
        parameters["vocabulary"] = hotwords
    terms = "、".join(hotwords)
    context_message = {"role": "user", "content": [{"type": "input_text",
                       "text": "相关词语：" + terms}]}
    messages_prefix = [context_message] if hotwords and len(terms) <= 350 else []
    ws_input = {"context": [context_message]} if messages_prefix else {}
    matching = {"source_audio_sha256": source_hash, "model": model["id"],
        "protocol": protocol, "parameters": parameters, "messages_prefix": messages_prefix,
        "input": ws_input, "ws_task": model.get("ws_task", {}),
        "purpose": intent["purpose"], "selected_channel": intent.get("channel_index"),
        "automatic_review": automatic,
        "send_before_utc": model["free_until"] if automatic else None}
    if cloud_first:
        matching["cloud_first"] = True
    resumed = _resume_request(root, intent, matching, resume_job_id, billing_warning)
    if resumed:
        # Only this call's newly generated staging is discarded.
        if resumed["job_id"] != intent["job_id"] and fresh_work and not intent.get("vendor_request_sha256"):
            shutil.rmtree(work)
            intent_path.unlink()
        return resumed
    chunks = _split_prepared_wav(prepared.path, work / "chunks",
        chunk_sec=chunk_sec, overlap_sec=overlap_sec, max_chunk_sec=int(model["max_chunk_sec"]))
    request = {"schema": TRANSPORT_SCHEMA, "job_id": intent["job_id"],
        "purpose": intent["purpose"], "important_only": intent["purpose"] == "important_evidence",
        "cloud_upload_authorized": True, "automatic_review": automatic,
        "model": model["id"], "protocol": protocol,
        "parameters": parameters, "messages_prefix": messages_prefix,
        "input": ws_input, "ws_task": model.get("ws_task", {}), "chunks": chunks,
        "source_audio_path": str(source), "source_audio_sha256": source_hash,
        "source_audio_bytes": source.stat().st_size,
        "selected_channel": intent.get("channel_index"),
        "billing_warning": billing_warning,
        "send_before_utc": model["free_until"] if automatic else None,
        "created_utc": datetime.now(timezone.utc).isoformat()}
    if cloud_first:
        request["cloud_first"] = True
    # Preserve the existing request/checkpoint format across the transport move.
    request.update(vendor="qwen", mode="invoke",
                   result_path=str(root / (intent["job_id"] + ".provider.json")),
                   operations=prepare_vendor_operations(request, work))
    pending = root / (intent["job_id"] + ".pending.json")
    if pending.exists():
        raise CloudReviewError("pending_request_exists")
    intent.update(model=model["id"], model_profile=profile, protocol=protocol,
        source_audio_sha256=source_hash, source_audio_bytes=source.stat().st_size,
        source_audio_seconds=duration_sec, billing_warning=billing_warning,
        review_reasons=reasons, prepared_audio_sha256=_file_hash(prepared.path),
        chunk_bindings=[{key: chunk[key] for key in ("index", "start_ms", "end_ms", "audio_sha256")}
                        for chunk in chunks])
    intent["vendor_request_sha256"] = hashlib.sha256(json.dumps(request, ensure_ascii=False,
        sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    _write_state(intent_path, intent)
    _write_state(pending, request)
    return {"status": "ready", "job_id": intent["job_id"],
            "intent_path": str(intent_path),
            "model": model["id"], "protocol": protocol,
            "request_path": str(pending), "billing_warning": billing_warning,
            "source_audio_seconds": duration_sec, "chunk_count": len(chunks)}


def _resume_request(root: Path, intent: dict[str, Any], matching: dict[str, Any],
                    resume_job_id: str, billing_warning: str) -> dict[str, Any] | None:
    if resume_job_id:
        try:
            candidates = [root / (str(uuid.UUID(resume_job_id)) + ".intent.json")]
        except ValueError as exc:
            raise CloudReviewError("resume_job_invalid") from exc
    else:
        def modified(path: Path) -> int:
            # A concurrent job for another recording can discard its own staging.
            try:
                return path.stat().st_mtime_ns
            except OSError:
                return 0

        candidates = sorted(root.glob("*.intent.json"), key=modified, reverse=True)
    for path in candidates:
        old = _read_json(path)
        if not old or any(old.get(key, default) != intent.get(key, default)
                for key, default in (("chunk_sec", 180), ("overlap_sec", 1),
                                     ("local_out_dir", ""), ("evidence_status", ""))):
            continue
        try:
            job_id = str(uuid.UUID(str(old.get("job_id"))))
        except ValueError:
            continue
        if path.name != str(job_id) + ".intent.json":
            continue
        result = _read_json(root / (job_id + ".result.json"))
        if result and result.get("status") == "succeeded":
            continue
        for suffix in (".pending.json", ".unclaimed.json"):
            request_path = root / (job_id + suffix)
            request = _read_json(request_path)
            if not request or any(request.get(key) != value for key, value in matching.items()):
                continue
            digest = hashlib.sha256(json.dumps(request, ensure_ascii=False, sort_keys=True,
                separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            if digest != old.get("vendor_request_sha256"):
                continue
            pending = root / (job_id + ".pending.json")
            if request_path != pending:
                request_path.replace(pending)
            if (old.get("billing_warning", "") != billing_warning or
                    old.get("audio_path") != intent["audio_path"]):
                old.update(billing_warning=billing_warning, audio_path=intent["audio_path"])
                _write_state(path, old)
            return {"status": "ready", "job_id": job_id, "intent_path": str(path),
                "request_path": str(pending), "model": request["model"],
                "protocol": request["protocol"], "billing_warning": billing_warning,
                "source_audio_seconds": old.get("source_audio_seconds"),
                "chunk_count": len(request["chunks"]), "resumed": True}
    if resume_job_id:
        raise CloudReviewError("resume_job_not_compatible")
    return None


def prepare_vendor_operations(request: dict[str, Any], work: Path) -> list[dict[str, Any]]:
    import base64
    operations = []
    for chunk in request["chunks"]:
        audio = Path(chunk["path"])
        if _file_hash(audio) != chunk["audio_sha256"]:
            raise CloudReviewError("chunk_hash_mismatch")
        operation = {"id": str(chunk["index"]), "protocol": request["protocol"], "timeout_seconds": 180}
        if request["protocol"] == "http":
            data = "data:audio/wav;base64," + base64.b64encode(audio.read_bytes()).decode("ascii")
            messages = list(request.get("messages_prefix", [])) + [{"role": "user",
                "content": [{"type": "input_audio", "input_audio": {"data": data}}]}]
            body = {"model": request["model"], "input": {"messages": messages},
                    "parameters": request["parameters"]}
            body_path = work / f"body-{chunk['index']:06d}.json"
            _write_state(body_path, body)
            operation.update(path="/api/v1/services/aigc/multimodal-generation/generation",
                             body_file={"path": str(body_path), "sha256": _file_hash(body_path)})
        else:
            with wave.open(str(audio), "rb") as reader:
                pcm = reader.readframes(reader.getnframes())
            pcm_path = work / f"frames-{chunk['index']:06d}.pcm"
            pcm_path.write_bytes(pcm)
            task_id = str(uuid.uuid5(uuid.UUID(request["job_id"]), str(chunk["index"])))
            run = {"header": {"action": "run-task", "task_id": task_id, "streaming": "duplex"},
                   "payload": {**request["ws_task"], "model": request["model"],
                               "parameters": request["parameters"], "input": request.get("input", {})}}
            finish = {"header": {"action": "finish-task", "task_id": task_id, "streaming": "duplex"},
                      "payload": {"input": {}}}
            operation.update(path="/api-ws/v1/inference", frames=[{"json": run},
                {"receive_until": {"field": ["header", "event"], "equals": "task-started", "errors": ["task-failed"], "error_code_field": ["header", "error_code"], "error_message_field": ["header", "error_message"]}},
                {"binary_file": {"path": str(pcm_path), "sha256": _file_hash(pcm_path)}, "chunk_bytes": 3200, "interval_ms": 100, "drain_available": True},
                {"json": finish},
                {"receive_until": {"field": ["header", "event"], "equals": "task-finished", "errors": ["task-failed"], "error_code_field": ["header", "error_code"], "error_message_field": ["header", "error_message"]}}])
            operation["event_bindings"] = [{"field": ["header", "task_id"], "value": task_id}]
            operation["event_error"] = {"field": ["header", "event"], "values": ["task-failed"],
                "code_field": ["header", "error_code"], "message_field": ["header", "error_message"]}
        operations.append(operation)
    return operations


def project_vendor_result(provider: dict[str, Any], intent: dict[str, Any]) -> dict[str, Any]:
    if (provider.get("vendor") != "qwen" or
            provider.get("request_sha256") != intent.get("vendor_request_sha256")):
        raise CloudReviewError("provider_result_invalid")
    expected = intent.get("chunk_bindings") or []
    results = provider.get("results")
    if not isinstance(results, list) or len(results) > len(expected):
        raise CloudReviewError("provider_result_binding_invalid")
    chunks = []
    single_transport = ({key: provider[key] for key in
        ("http_status", "provider_request_id", "transport_diagnostic", "first_failure")
        if key in provider} if len(expected) == 1 else {})
    for raw, binding in zip(results, expected):
        if raw.get("id") != str(binding["index"]):
            raise CloudReviewError("provider_result_binding_invalid")
        chunks.append({**single_transport, **raw, **binding})
    # The generic worker can stop before appending a failed operation. Only
    # NO_WORDS identifies that next chunk as silent; later chunks stay missing.
    if provider.get("status") == "failed" and _no_words(provider) and len(chunks) < len(expected):
        chunks.append({**expected[len(chunks)], "no_speech": True,
                       "provider_error_code": provider.get("provider_error_code"),
                       "provider_error_message": provider.get("provider_error_message")})
    if (provider.get("status") == "failed" and _no_words(provider) and
            len(chunks) == len(expected) and all(_chunk_completed(chunk) for chunk in chunks)):
        provider = {**provider, "status": "succeeded", "error_code": "",
                    "credential_result": "Success"}
    return {**provider, "schema": PROVIDER_SCHEMA, "job_id": intent["job_id"],
            "source_audio_sha256": intent.get("source_audio_sha256"), "model": intent.get("model"),
            "protocol": intent.get("protocol"), "chunks": chunks,
            "cloud_upload_performed": provider.get("new_requests", 0) > 0 or bool(chunks),
            "reused_chunks": provider.get("reused_requests", 0)}


def _no_words(chunk: dict[str, Any]) -> bool:
    response = chunk.get("raw_response") or {}
    return "ASR_RESPONSE_HAVE_NO_WORDS" in (chunk.get("provider_error_code"),
        chunk.get("provider_error_message"), response.get("code"), response.get("message"))


def _chunk_completed(chunk: dict[str, Any]) -> bool:
    return (chunk.get("no_speech") is True or _no_words(chunk) or
            (isinstance(chunk.get("http_status"), int) and 200 <= chunk["http_status"] < 300) or
            any((event.get("header") or {}).get("event") == "task-finished"
                for event in chunk.get("raw_events") or []))


def _provider_chunk_text(chunk: dict[str, Any], protocol: str) -> str:
    if protocol == "http":
        response = chunk.get("raw_response") or {}
        output = response.get("output") or {}
        text = str(output.get("text") or "").strip()
        if not text:
            text = str(((output.get("output") or {}).get("sentence") or {}).get("text") or "").strip()
        return text
    sentences: dict[int, str] = {}
    for event in chunk.get("raw_events") or []:
        if (event.get("header") or {}).get("event") != "result-generated":
            continue
        sentence = ((event.get("payload") or {}).get("output") or {}).get("sentence") or {}
        if sentence.get("sentence_end") and type(sentence.get("sentence_id")) is int:
            sentences[sentence["sentence_id"]] = str(sentence.get("text") or "")
    return "".join(sentences[key] for key in sorted(sentences)).strip()


def _provider_chunk_usage(chunk: dict[str, Any], protocol: str) -> dict[str, Any] | None:
    """Select one cumulative usage snapshot for this provider task."""
    if protocol == "websocket":
        events = chunk.get("raw_events") or []
        for kind in ("task-finished", "result-generated"):
            for event in reversed(events):
                if (event.get("header") or {}).get("event") != kind:
                    continue
                usage = (event.get("payload") or {}).get("usage")
                if isinstance(usage, dict) and usage:
                    return usage
    usage = chunk.get("usage")
    return usage if isinstance(usage, dict) and usage else None


def _job_usage(chunks: list[dict[str, Any]], expected_count: int) -> dict[str, int | float] | None:
    """Sum final per-task snapshots only when every chunk has the same numeric fields."""
    if not chunks or len(chunks) != expected_count:
        return None
    usages = [chunk.get("usage") for chunk in chunks]
    if any(not isinstance(usage, dict) or not usage for usage in usages):
        return None
    fields = set(usages[0])
    if any(set(usage) != fields for usage in usages):
        return None
    if any(type(usage[field]) not in (int, float) for usage in usages for field in fields):
        return None
    return {field: sum(usage[field] for usage in usages) for field in sorted(fields)}


def finalize_cloud_result(intent_path: Path, root: Path, *,
                          provider_path: Path | None = None,
                          broker_error: str = "", state_path: Path | None = None,
                          config_path: Path | None = None) -> dict[str, Any]:
    root = root.resolve()
    intent = _bounded_intent(intent_path, root, require_audio=False)
    config = load_cloud_config(config_path or root.parents[1] / "configs" / "models.yaml")
    job_id = intent["job_id"]
    result_path = root / (job_id + ".result.json")
    result_schema = {"important_evidence": IMPORTANT_RESULT_SCHEMA,
        "quality_review": QUALITY_RESULT_SCHEMA, "transcription": TRANSCRIPTION_RESULT_SCHEMA}
    final: dict[str, Any] = {"schema": result_schema[intent["purpose"]],
        "job_id": job_id, "purpose": intent["purpose"],
        "important_only": intent["purpose"] == "important_evidence",
        "status": "failed", "error_code": broker_error or "cloud_worker_result_missing",
        "credential_result": "Provider-Unavailable", "cloud_upload_performed": False,
        "provider": "aliyun-bailian", "model": intent.get("model"),
        "source_audio_sha256": intent.get("source_audio_sha256"),
        "source_audio_bytes": intent.get("source_audio_bytes"),
        "selected_channel": intent.get("channel_index"),
        "billing_warning": intent.get("billing_warning", ""),
        "text": "", "chunks": [], "usage": None, "result_path": str(result_path),
        "completed_utc": datetime.now(timezone.utc).isoformat()}
    if provider_path and provider_path.is_file():
        if not provider_path.resolve().is_relative_to(root):
            raise CloudReviewError("provider_result_outside_root")
        try:
            provider = json.loads(provider_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise CloudReviewError("provider_result_invalid") from exc
        if provider.get("schema") == "passwordcenter.vendor-result.v1":
            provider = project_vendor_result(provider, intent)
        if (provider.get("schema") != PROVIDER_SCHEMA or
                provider.get("job_id") != job_id or
                provider.get("source_audio_sha256") != intent.get("source_audio_sha256") or
                provider.get("model") != intent.get("model") or
                provider.get("protocol") != intent.get("protocol")):
            raise CloudReviewError("provider_result_invalid")
        raw_chunks = provider.get("chunks") or []
        expected_chunks = intent.get("chunk_bindings") or []
        if (not isinstance(raw_chunks, list) or len(raw_chunks) > len(expected_chunks) or
                (provider.get("status") == "succeeded" and len(raw_chunks) != len(expected_chunks))):
            raise CloudReviewError("provider_result_binding_invalid")
        for actual, expected in zip(raw_chunks, expected_chunks):
            if (not isinstance(actual, dict) or any(actual.get(key) != expected[key]
                    for key in ("index", "start_ms", "end_ms", "audio_sha256"))):
                raise CloudReviewError("provider_result_binding_invalid")
        chunks = []
        single_provider = provider if len(expected_chunks) == 1 else {}
        for raw in raw_chunks:
            text = _provider_chunk_text(raw, str(provider.get("protocol")))
            if text and provider.get("protocol") == "websocket" and not raw.get("provider_request_id"):
                expected_task = str(uuid.uuid5(uuid.UUID(job_id), str(raw["index"])))
                raw = {**raw, "provider_request_id": websocket_request_id(raw.get("raw_events"), expected_task)}
            chunks.append({"index": raw["index"], "start_ms": raw["start_ms"],
                "end_ms": raw["end_ms"], "audio_sha256": raw["audio_sha256"],
                "provider_request_id": raw.get("provider_request_id", single_provider.get("provider_request_id")),
                "http_status": raw.get("http_status", single_provider.get("http_status")),
                "transport_diagnostic": raw.get("transport_diagnostic", single_provider.get("transport_diagnostic")),
                "first_failure": raw.get("first_failure", single_provider.get("first_failure")),
                "key_copy_sync": raw.get("key_copy_sync"),
                "status": "succeeded" if text else ("no_speech" if
                    provider.get("status") == "succeeded" or _chunk_completed(raw) else "failed"),
                "provider_error_code": raw.get("provider_error_code"),
                "provider_error_message": raw.get("provider_error_message"),
                "text": text, "usage": _provider_chunk_usage(raw, str(provider.get("protocol"))),
                "raw_response": raw.get("raw_response"),
                "raw_events": raw.get("raw_events")})
        texts = [chunk["text"] for chunk in chunks if chunk["text"]]
        single_chunk = chunks[0] if len(expected_chunks) == len(chunks) == 1 else {}
        status = provider.get("status")
        error_code = str(provider.get("error_code") or "")
        if status == "succeeded" and not texts:
            status = "failed"
            error_code = "cloud_transcript_empty"
            final["message"] = "云端复核整份无文字，未获得可用正文。"
        final.update(status=status, error_code=error_code,
            model=provider.get("model"), protocol=provider.get("protocol"),
            provider_endpoint=provider.get("provider_endpoint"),
            credential_result=provider.get("credential_result"),
            cloud_upload_performed=provider.get("cloud_upload_performed") is True,
            provider_error_code=provider.get("provider_error_code"),
            provider_error_message=provider.get("provider_error_message"),
            http_status=(single_provider.get("http_status") if single_provider.get("http_status") is not None
                         else single_chunk.get("http_status")),
            provider_request_id=(single_provider.get("provider_request_id") if single_provider.get("provider_request_id") is not None
                                 else single_chunk.get("provider_request_id")),
            transport_diagnostic=provider.get("transport_diagnostic"),
            first_failure=provider.get("first_failure"),
            outcome_unknown=provider.get("outcome_unknown") is True,
            provider_result_path=str(provider_path),
            chunks=chunks, text="\n".join(texts),
            usage=_job_usage(chunks, len(expected_chunks)),
            started_utc=provider.get("started_utc"),
            completed_utc=provider.get("completed_utc") or final["completed_utc"],
            reused_chunks=provider.get("reused_chunks", 0),
            new_requests=provider.get("new_requests", 0))
        reason = stopping_error(str(provider.get("provider_error_code") or error_code),
            str(provider.get("credential_result") or ""),
            str(provider.get("provider_error_message") or ""))
        if reason:
            pause_cloud(state_path or root / "auto-cloud-state.json", config,
                        reason=reason, provider_error=str(provider.get("provider_error_code") or error_code),
                        model=str(provider.get("model") or ""))
            final["auto_pause_reason"] = reason
            final["pause_reason"] = reason
            final["message"] = pause_message(reason)
        elif error_code == "request_send_deadline_passed":
            final["pause_reason"] = "free_period_expired"
            final["message"] = pause_message("free_period_expired")
    local_text = ""
    if intent.get("local_out_dir"):
        try:
            _, local_text = bound_local_review(intent, final["source_audio_sha256"])
        except CloudReviewError as exc:
            final["local_review_error"] = exc.code
    if final.get("status") == "succeeded":
        final["local_text"] = local_text
        final["disagreement"] = compare_text(local_text, final["text"]) if local_text else []
    _write_state(result_path, final)
    if final["status"] == "succeeded":
        (root / (job_id + ".transcript.txt")).write_text(final["text"] + "\n", encoding="utf-8")
    if not final.get("local_review_error"):
        _local_sidecar(intent, final, local_text)
    if final["status"] == "succeeded":
        cleanup_completed_cloud_work(result_path)
        from .live_snapshot import refresh_after_change
        data_root = config_path.resolve().parent.parent if config_path else root.parent.parent
        if root == data_root/'outputs/cloud-jobs': refresh_after_change(data_root)
    return final


def cleanup_completed_cloud_work(result_path: Path) -> bool:
    """Remove generated audio/body copies only after a retained successful result."""
    result = _read_json(result_path)
    if not result or result.get("status") != "succeeded":
        return False
    try:
        job_id = str(uuid.UUID(str(result.get("job_id"))))
    except ValueError:
        return False
    if result_path.name != job_id + ".result.json" or result_path.with_name(job_id + ".pending.json").exists():
        return False
    work = result_path.with_name(job_id + ".work")
    intent = (_read_json(result_path.with_name(job_id + ".intent.json")) or
              _read_json(result_path.with_name(job_id + ".done.json")))
    source = Path(str((intent or {}).get("audio_path") or ""))
    if not source.is_file() or source.resolve().is_relative_to(work.resolve()):
        return False
    try:
        if work.exists():
            shutil.rmtree(work)
    except OSError:
        return False
    return True
