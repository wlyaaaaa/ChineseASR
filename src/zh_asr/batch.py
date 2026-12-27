from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from .audit import validate_strict_artifact_bundle
from .audio_outcome import load_objective_result, validate_objective_result
from .config import ModelConfig, load_model_config
from .metadata import file_metadata, snapshot_model_config
from .pipeline import (
    strict_transcribe_audio,
    strict_transcribe_many,
    transcribe_audio,
    transcribe_audio_many,
)
from .result_writer import beijing_timestamp, canonical_json_sha256, file_sha256
from .transcript_readback import _batch_item_path


AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac"}
BATCH_ITEM_STATE_SCHEMA = "zh_asr.batch_item.v1"
BATCH_ITEM_STATE_FILENAME = "batch-item.json"
_STRICT_CACHE_OUTPUTS = (
    "final",
    "audit",
    "audit_json",
    "review_json",
    "receipt",
    "primary_json",
    "secondary_json",
    "objective_result",
)
_QUICK_CACHE_OUTPUTS = ("markdown", "json", "objective_result")


@dataclass(frozen=True)
class BatchItem:
    audio: Path
    out_dir: Path
    status: str
    message: str = ""
    objective_outcome: str = "indeterminate"


@dataclass(frozen=True)
class BatchSummary:
    input_dir: Path
    out_dir: Path
    mode: str
    total: int
    processed: int
    skipped: int
    failed: int
    items: tuple[BatchItem, ...] = field(default_factory=tuple)


StrictFn = Callable[..., dict[str, Path]]
TranscribeFn = Callable[..., dict[str, Path]]
StrictManyFn = Callable[..., list[dict[str, Any]]]
TranscribeManyFn = Callable[..., list[dict[str, Any]]]


def find_audio_files(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")
    return sorted(
        (path for path in input_dir.rglob("*") if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS),
        key=lambda path: str(path.relative_to(input_dir)).lower(),
    )


def run_batch(
    input_dir: Path,
    out_dir: Path,
    mode: str = "strict",
    device: str = "cuda:0",
    cache_dir: Path | None = None,
    force: bool = False,
    engine: str | None = None,
    primary_engine: str | None = None,
    secondary_engine: str | None = None,
    config: ModelConfig | None = None,
    transcribe_fn: TranscribeFn = transcribe_audio,
    strict_fn: StrictFn = strict_transcribe_audio,
    transcribe_many_fn: TranscribeManyFn = transcribe_audio_many,
    strict_many_fn: StrictManyFn = strict_transcribe_many,
    caller_binding: Mapping[str, Any] | None = None,
) -> BatchSummary:
    mode_key = mode.strip().lower()
    if mode_key not in {"strict", "quick"}:
        raise ValueError("Batch mode must be 'strict' or 'quick'.")

    input_root = input_dir.resolve()
    output_root = out_dir.resolve()
    if input_root.is_relative_to(output_root):
        raise ValueError(
            "Batch output directory must not equal or contain the input directory. "
            "Use a separate directory or an output subdirectory within the input."
        )
    model_config = config or load_model_config()
    quick_engine = engine or model_config.default_engine
    strict_primary = primary_engine or model_config.strict_primary_engine
    strict_secondary = secondary_engine or model_config.strict_secondary_engine
    output_root.mkdir(parents=True, exist_ok=True)
    failed_path = output_root / "failed.jsonl"
    if not failed_path.exists():
        failed_path.touch()

    audio_files = [
        audio for audio in find_audio_files(input_root) if not audio.is_relative_to(output_root)
    ]
    legacy_names = {audio: _output_dir_name(input_root, audio) for audio in audio_files}
    name_counts = Counter(name.casefold() for name in legacy_names.values())
    items_by_audio: dict[Path, BatchItem] = {}
    pending: list[tuple[Path, Path, dict[str, Any]]] = []
    for audio_path in audio_files:
        legacy_name = legacy_names[audio_path]
        source_hash = hashlib.sha256(
            audio_path.relative_to(input_root).as_posix().encode("utf-8")
        ).hexdigest()
        source_dir = output_root / (".source-" + source_hash)
        legacy_dir = output_root / legacy_name
        item_dir = (
            source_dir if name_counts[legacy_name.casefold()] > 1 or source_dir.is_dir()
            else legacy_dir
        )
        try:
            identity = _batch_item_identity(
                audio_path,
                mode=mode_key,
                quick_engine=quick_engine,
                strict_primary=strict_primary,
                strict_secondary=strict_secondary,
                config=model_config,
                device=device,
                cache_dir=cache_dir,
                caller_binding=caller_binding,
            )
            item_dir, objective_outcome = _batch_destination(item_dir, legacy_dir, identity, force)
        except OSError as exc:
            items_by_audio[audio_path] = BatchItem(
                audio=audio_path, out_dir=item_dir, status="failed",
                message=str(exc), objective_outcome="indeterminate",
            )
            _append_failure(failed_path, audio_path, item_dir, exc)
            continue

        if objective_outcome is not None:
            items_by_audio[audio_path] = BatchItem(
                audio=audio_path,
                out_dir=item_dir,
                status="skipped",
                message="already complete",
                objective_outcome=objective_outcome,
            )
            continue
        pending.append((audio_path, item_dir, identity))

    use_many = (
        mode_key == "strict" and strict_fn is strict_transcribe_audio
    ) or (
        mode_key == "quick" and transcribe_fn is transcribe_audio
    )
    if mode_key == "strict" and use_many:
        from .file_entry import needs_long_route, transcribe_file
        short_pending = []
        for audio_path, item_dir, identity in pending:
            try:
                is_long = needs_long_route(audio_path, model_config, strict_primary, strict_secondary)
            except (OSError, RuntimeError, ValueError, EOFError):
                # Let the original decoder report bad media in its normal format.
                is_long = False
            if not is_long:
                short_pending.append((audio_path, item_dir, identity))
                continue
            item_dir.mkdir(parents=True, exist_ok=True)
            try:
                outputs = transcribe_file(audio_path, out_dir=item_dir, config=model_config,
                    primary_engine=strict_primary, secondary_engine=strict_secondary,
                    device=device, cache_dir=cache_dir, force=force, caller_binding=caller_binding)
                if outputs.get("failed_chunks") or outputs.get("evidence_status") != "verified":
                    raise RuntimeError("Long batch item is incomplete or provisional; completed chunks are preserved for resume")
                outcome = _result_objective_outcome(outputs, item_dir, audio_path)
                _write_batch_item_state(item_dir, identity, outputs, outcome)
                items_by_audio[audio_path] = BatchItem(audio=audio_path, out_dir=item_dir,
                    status="processed", objective_outcome=outcome)
            except Exception as exc:
                items_by_audio[audio_path] = BatchItem(audio=audio_path, out_dir=item_dir,
                    status="failed", message=str(exc), objective_outcome="indeterminate")
                _append_failure(failed_path, audio_path, item_dir, exc)
        pending = short_pending
    if pending and use_many:
        for _, item_dir, _ in pending:
            item_dir.mkdir(parents=True, exist_ok=True)
        try:
            if mode_key == "strict":
                call_kwargs = {
                    "out_dirs": [item_dir for _, item_dir, _ in pending],
                    "primary_engine": strict_primary,
                    "secondary_engine": strict_secondary,
                    "device": device,
                    "cache_dir": cache_dir,
                    "config": model_config,
                }
                if caller_binding is not None:
                    call_kwargs["caller_binding"] = caller_binding
                outputs_many = strict_many_fn(
                    [audio_path for audio_path, _, _ in pending],
                    **call_kwargs,
                )
            else:
                call_kwargs = {
                    "out_dirs": [item_dir for _, item_dir, _ in pending],
                    "engine": quick_engine,
                    "device": device,
                    "cache_dir": cache_dir,
                    "config": model_config,
                }
                if caller_binding is not None:
                    call_kwargs["caller_binding"] = caller_binding
                outputs_many = transcribe_many_fn(
                    [audio_path for audio_path, _, _ in pending],
                    **call_kwargs,
                )
            if len(outputs_many) != len(pending):
                raise RuntimeError(
                    f"Batch transcription returned {len(outputs_many)} results for {len(pending)} inputs."
                )
            for (audio_path, item_dir, identity), outputs in zip(pending, outputs_many, strict=True):
                try:
                    if mode_key == "strict" and model_config.quality and isinstance(outputs, dict) and outputs.get("audit_json"):
                        from .quality_review import enhance_single
                        from .pipeline import default_cache_dir
                        enhance_single(audio_path, outputs, config=model_config, device=device,
                            cache_dir=cache_dir or default_cache_dir(), output_dir=item_dir)
                    objective_outcome = _result_objective_outcome(
                        outputs,
                        item_dir,
                        audio_path,
                    )
                    _write_batch_item_state(
                        item_dir,
                        identity,
                        outputs,
                        objective_outcome,
                    )
                    items_by_audio[audio_path] = BatchItem(
                        audio=audio_path,
                        out_dir=item_dir,
                        status="processed",
                        objective_outcome=objective_outcome,
                    )
                except Exception as exc:
                    items_by_audio[audio_path] = BatchItem(
                        audio=audio_path, out_dir=item_dir, status="failed",
                        message=str(exc), objective_outcome="indeterminate",
                    )
                    _append_failure(failed_path, audio_path, item_dir, exc)
        except Exception as exc:
            for audio_path, item_dir, _ in pending:
                if audio_path in items_by_audio and items_by_audio[audio_path].status == "processed":
                    continue
                items_by_audio[audio_path] = BatchItem(
                    audio=audio_path,
                    out_dir=item_dir,
                    status="failed",
                    message=str(exc),
                    objective_outcome="indeterminate",
                )
                _append_failure(failed_path, audio_path, item_dir, exc)
    else:
        for audio_path, item_dir, identity in pending:
            item_dir.mkdir(parents=True, exist_ok=True)
            try:
                if mode_key == "strict":
                    call_kwargs = {
                        "primary_engine": strict_primary,
                        "secondary_engine": strict_secondary,
                        "device": device,
                        "out_dir": item_dir,
                        "cache_dir": cache_dir,
                        "config": model_config,
                    }
                    if caller_binding is not None:
                        call_kwargs["caller_binding"] = caller_binding
                    outputs = strict_fn(audio_path, **call_kwargs)
                else:
                    call_kwargs = {
                        "engine": quick_engine,
                        "device": device,
                        "out_dir": item_dir,
                        "cache_dir": cache_dir,
                        "config": model_config,
                    }
                    if caller_binding is not None:
                        call_kwargs["caller_binding"] = caller_binding
                    outputs = transcribe_fn(audio_path, **call_kwargs)
                objective_outcome = _result_objective_outcome(
                    outputs,
                    item_dir,
                    audio_path,
                )
                _write_batch_item_state(
                    item_dir,
                    identity,
                    outputs,
                    objective_outcome,
                )
                items_by_audio[audio_path] = BatchItem(
                    audio=audio_path,
                    out_dir=item_dir,
                    status="processed",
                    objective_outcome=objective_outcome,
                )
            except Exception as exc:
                items_by_audio[audio_path] = BatchItem(
                    audio=audio_path,
                    out_dir=item_dir,
                    status="failed",
                    message=str(exc),
                    objective_outcome="indeterminate",
                )
                _append_failure(failed_path, audio_path, item_dir, exc)

    items = [items_by_audio[audio_path] for audio_path in audio_files]

    summary = BatchSummary(
        input_dir=input_root,
        out_dir=output_root,
        mode=mode_key,
        total=len(items),
        processed=sum(1 for item in items if item.status == "processed"),
        skipped=sum(1 for item in items if item.status == "skipped"),
        failed=sum(1 for item in items if item.status == "failed"),
        items=tuple(items),
    )
    _write_summary(output_root / "summary.md", summary)
    return summary


def _batch_item_identity(
    audio_path: Path,
    *,
    mode: str,
    quick_engine: str,
    strict_primary: str,
    strict_secondary: str,
    config: ModelConfig,
    device: str,
    cache_dir: Path | None,
    caller_binding: Mapping[str, Any] | None,
) -> dict[str, Any]:
    selected_engines = (
        (quick_engine,)
        if mode == "quick"
        else (strict_primary, strict_secondary)
    )
    from .long_audio import _runtime_code_identity
    source = file_metadata(audio_path)
    identity: dict[str, Any] = {
        "runtime_code": _runtime_code_identity(),
        "audio_path": str(audio_path.resolve()),
        "audio_sha256": str(source.get("sha256") or ""),
        "audio_size_bytes": int(source.get("size_bytes") or 0),
        "mode": mode,
        "engine": quick_engine if mode == "quick" else None,
        "primary_engine": strict_primary if mode == "strict" else None,
        "secondary_engine": strict_secondary if mode == "strict" else None,
        "device": device,
        "cache_dir": (
            str(cache_dir.expanduser().resolve()) if cache_dir is not None else None
        ),
        "model_config": snapshot_model_config(config, selected_engines),
        "caller_binding_sha256": (
            canonical_json_sha256(dict(caller_binding))
            if caller_binding is not None
            else ""
        ),
    }
    identity["identity_sha256"] = canonical_json_sha256(identity)
    return identity


def _batch_destination(
    original: Path, legacy: Path, identity: dict, force: bool
) -> tuple[Path, str | None]:
    # Pipeline writers replace individual files before the item receipt is committed.
    # Never write over a previous batch or the latest complete rerun.
    key = canonical_json_sha256({k: identity.get(k) for k in (
        "audio_path", "audio_sha256", "mode", "engine", "primary_engine",
        "secondary_engine", "caller_binding_sha256", "channel_index",
    )})
    slots = [original.parent / f".batch-{key}-{i}" for i in (0, 1)]
    receipts = []
    # Adding a same-name neighbour must not hide an earlier unsuffixed result.
    for directory in {*slots, original, legacy}:
        if force and directory not in slots:
            continue
        path = directory / BATCH_ITEM_STATE_FILENAME
        try:
            receipts.append((path.stat().st_mtime_ns, path))
        except FileNotFoundError:
            continue
    keep = None
    for _, path in sorted(receipts, reverse=True):
        try:
            state = json.loads(path.read_bytes())
        except (UnicodeError, json.JSONDecodeError):
            continue
        saved = state.get("identity") if isinstance(state, dict) else None
        if not isinstance(saved, dict):
            continue
        # A different runtime is not reusable but may still own the last good copy.
        if saved != identity and (keep is not None or path.parent not in slots):
            continue
        outcome = _cached_item_objective_outcome(state, saved, path.parent)
        if outcome is not None:
            if not force and saved == identity:
                return path.parent, outcome
            if path.parent in slots:
                keep = keep or path.parent
                if force:
                    break
    # A partial long manifest alone cannot establish a caller binding.
    if (not identity.get("caller_binding_sha256")
            and not (original / BATCH_ITEM_STATE_FILENAME).exists()
            and not any(p.exists() for p in slots)):
        manifest = original / "manifest.json"
        if not manifest.exists():
            if not any(original.glob("*.objective-result.json")):
                return original, None
        else:
            from .long_audio import _load_manifest
            partial = _load_manifest(manifest) or {}
            if (identity["mode"] == "strict" and partial.get("evidence_status") != "verified"
                    and partial.get("audio") == identity["audio_path"]
                    and partial.get("audio_sha256") == identity["audio_sha256"]
                    and partial.get("resolved_primary_engine") == identity.get("primary_engine")
                    and partial.get("resolved_secondary_engine") == identity.get("secondary_engine")
                    and not partial.get("channel_selection")):
                return original, None
    return (slots[1] if keep == slots[0] else slots[0]), None


def _cached_item_objective_outcome(state: dict, identity: dict, item_dir: Path) -> str | None:
    if state.get("schema") != BATCH_ITEM_STATE_SCHEMA:
        return None
    mode = identity.get("mode")
    primary_engine = identity.get("primary_engine")
    secondary_engine = identity.get("secondary_engine")
    quick_engine = identity.get("engine")
    saved_identity_hash = identity.get("identity_sha256")
    identity_without_hash = {
        key: value for key, value in identity.items() if key != "identity_sha256"
    }
    if saved_identity_hash != canonical_json_sha256(identity_without_hash):
        return None

    output_records = state.get("outputs")
    long_layout = mode == "strict" and isinstance(output_records, dict) and "manifest" in output_records
    required = (("manifest", "objective_result", "transcript", "audit", "metrics") if long_layout
                else (_QUICK_CACHE_OUTPUTS if mode == "quick" else _STRICT_CACHE_OUTPUTS))
    if (
        not isinstance(output_records, dict)
        or not all(key in output_records for key in required)
    ):
        return None

    outputs: dict[str, str] = {}
    for key, record in output_records.items():
        if not isinstance(record, dict):
            return None
        try:
            path = _batch_item_path(record["path"], output_records, item_dir)
        except (KeyError, TypeError, ValueError):
            return None
        expected_hash = record.get("sha256")
        expected_size = record.get("size_bytes")
        if (
            not path.is_file()
            or not isinstance(expected_hash, str)
            or len(expected_hash) != 64
            or isinstance(expected_size, bool)
            or not isinstance(expected_size, int)
            or expected_size <= 0
        ):
            return None
        try:
            if path.stat().st_size != expected_size or file_sha256(path) != expected_hash:
                return None
        except OSError:
            return None
        outputs[str(key)] = str(path)

    # The HTML player uses relative clip URLs. Its own hash does not cover
    # the WAV bytes, which are bound to the exported notes by the review JSON.
    if "quality_review" in outputs:
        try:
            review = json.loads(Path(outputs["quality_review"]).read_bytes())
            for entry in review["entries"]:
                clip = _batch_item_path(entry["clip"], output_records, item_dir)
                if file_sha256(clip) != entry["clip_sha256"]:
                    return None
        except (OSError, KeyError, TypeError, ValueError):
            return None

    if long_layout:
        try:
            from .service import _long_manifest_evidence
            manifest = json.loads(Path(outputs["manifest"]).read_text(encoding="utf-8"))
            if manifest.get("resolved_primary_engine") != primary_engine or manifest.get("resolved_secondary_engine") != secondary_engine:
                return None
            status, failures = _long_manifest_evidence(outputs["manifest"])
            if status != "verified" or failures:
                return None
            objective = load_objective_result(Path(outputs["objective_result"]))
            if validate_objective_result(objective):
                return None
            if objective.get("audio", {}).get("raw_sha256") != identity.get("audio_sha256"):
                return None
            outcome = str(objective.get("objective_outcome") or "indeterminate")
            return outcome if state.get("objective_outcome") == outcome else None
        except (OSError, ValueError, TypeError, KeyError):
            return None
    if mode == "strict":
        evidence_status, _ = validate_strict_artifact_bundle(
            outputs,
            expected_primary_engine=primary_engine,
            expected_secondary_engine=secondary_engine,
        )
        # A provisional bundle records a failed required engine.  It remains
        # useful for review, but must not become an "already complete" cache
        # hit for a strict batch rerun.
        if evidence_status != "verified":
            return None

    objective_path = Path(outputs["objective_result"]).expanduser()
    objective = load_objective_result(objective_path)
    if validate_objective_result(objective):
        return None
    if mode == "quick" and objective["execution"]["status"] != "completed":
        return None
    audio = objective.get("audio") if isinstance(objective, dict) else None
    if (
        not isinstance(audio, Mapping)
        or str(audio.get("raw_sha256") or "")
        != str(identity.get("audio_sha256") or "")
    ):
        return None

    try:
        actual_refs = []
        if mode == "quick":
            json_path = Path(outputs["json"]).expanduser()
            actual_refs.append(
                {
                    "schema": "media.raw-artifact-ref.v1",
                    "role": "lexical_primary",
                    "engine": quick_engine,
                    "path": json_path.name,
                    "size_bytes": json_path.stat().st_size,
                    "sha256": file_sha256(json_path),
                }
            )
        else:
            for key, role, engine in (
                ("primary_json", "lexical_primary", primary_engine),
                ("secondary_json", "lexical_verifier", secondary_engine),
            ):
                path = Path(outputs[key]).expanduser()
                actual_refs.append(
                    {
                        "schema": "media.raw-artifact-ref.v1",
                        "role": role,
                        "engine": engine,
                        "path": path.name,
                        "size_bytes": path.stat().st_size,
                        "sha256": file_sha256(path),
                    }
                )
        receipt_path = (
            Path(outputs["receipt"]).expanduser()
            if mode == "strict"
            else None
        )
        receipt_ref = (
            {
                "schema": "media.strict-receipt-ref.v1",
                "path": receipt_path.name,
                "size_bytes": receipt_path.stat().st_size,
                "sha256": file_sha256(receipt_path),
            }
            if receipt_path is not None
            else None
        )
    except (OSError, TypeError, ValueError):
        return None
    if validate_objective_result(
        objective,
        raw_artifacts=actual_refs,
        strict_receipt=receipt_ref,
    ):
        return None
    objective_outcome = str(objective.get("objective_outcome") or "indeterminate")
    if str(state.get("objective_outcome") or objective_outcome) != objective_outcome:
        return None
    return objective_outcome


def _write_batch_item_state(
    item_dir: Path,
    identity: Mapping[str, Any],
    outputs: object,
    objective_outcome: str,
) -> None:
    if not isinstance(outputs, dict):
        raise RuntimeError("Batch transcription result must be an object.")
    output_records: dict[str, dict[str, Any]] = {}
    for key, value in outputs.items():
        if isinstance(value, Path):
            path = value.resolve()
        elif isinstance(value, str) and Path(value).is_file():
            path = Path(value).resolve()
        else:
            continue
        output_records[str(key)] = {
            "path": str(path),
            "sha256": file_sha256(path),
            "size_bytes": path.stat().st_size,
        }
    if not output_records:
        raise RuntimeError("Batch transcription returned no persisted output paths.")
    _write_json_atomic(
        item_dir / BATCH_ITEM_STATE_FILENAME,
        {
            "schema": BATCH_ITEM_STATE_SCHEMA,
            "version": 1,
            "identity": dict(identity),
            "outputs": output_records,
            "objective_outcome": objective_outcome,
        },
    )


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(
        f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        temporary.write_text(
            json.dumps(dict(payload), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _output_dir_name(input_dir: Path, audio_path: Path) -> str:
    relative = audio_path.relative_to(input_dir).with_suffix("")
    raw = "__".join(relative.parts)
    return (
        re.sub(r"[^0-9A-Za-z\u4e00-\u9fff._-]+", "_", raw).strip("._")
        or audio_path.stem.rstrip(" .") or "audio"
    )


def _append_failure(path: Path, audio_path: Path, out_dir: Path, exc: Exception) -> None:
    payload = {
        "audio": str(audio_path),
        "out_dir": str(out_dir),
        "error_type": type(exc).__name__,
        "error": str(exc),
        "time": beijing_timestamp(),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _write_summary(path: Path, summary: BatchSummary) -> None:
    lines = [
        "# Batch Transcription Summary",
        "",
        f"- Input: `{summary.input_dir}`",
        f"- Output: `{summary.out_dir}`",
        f"- Mode: `{summary.mode}`",
        f"- Total: {summary.total}",
        f"- Processed: {summary.processed}",
        f"- Skipped: {summary.skipped}",
        f"- Failed: {summary.failed}",
        f"- Generated: `{beijing_timestamp()}`",
        "",
        "## Files",
        "",
    ]
    if not summary.items:
        lines.append("- None")
    else:
        for item in summary.items:
            suffix = f" - {item.message}" if item.message else ""
            suffix += f"; objective={item.objective_outcome}"
            lines.append(f"- `{item.status}` `{item.audio}` -> `{item.out_dir}`{suffix}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _read_objective_outcome(item_dir: Path, audio_path: Path) -> str:
    matches = sorted(item_dir.glob("*.objective-result.json"))
    if not matches:
        return "indeterminate"
    payload = load_objective_result(matches[0])
    if validate_objective_result(payload):
        return "indeterminate"
    return str(payload.get("objective_outcome") or "indeterminate")


def _result_objective_outcome(outputs: object, item_dir: Path, audio_path: Path) -> str:
    if isinstance(outputs, dict):
        objective = load_objective_result(outputs.get("objective_result"))
        if objective is not None and not validate_objective_result(objective):
            execution_status = objective["execution"]["status"]
            if execution_status in {"failed", "unsupported", "corrupt"}:
                raise RuntimeError(
                    f"Batch transcription execution {execution_status}: "
                    f"{objective.get('reason') or 'see objective result sidecar'}"
                )
        direct = outputs.get("objective_outcome") or outputs.get("audio_result_status")
        if direct:
            return str(direct)
    return _read_objective_outcome(item_dir, audio_path)
