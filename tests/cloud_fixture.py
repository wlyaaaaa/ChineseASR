"""Temporary cloud settings shared by synthetic requests and their CLI subprocesses."""
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path

import yaml

from zh_asr.cloud_review import BEIJING, load_cloud_config


CUTOFF = (datetime.now(BEIJING) + timedelta(days=30)).replace(microsecond=0)


def write_cloud_config(directory: Path) -> Path:
    config = load_cloud_config(Path(__file__).resolve().parents[1] / "configs/models.yaml")
    for model in config["models"].values():
        model["free_until"] = CUTOFF.isoformat()
    path = directory / "models.yaml"
    path.write_text(yaml.safe_dump({"cloud_review": config}), encoding="utf-8")
    return path


def write_local_review(root, digest, channel=None, *, long=False):
    def reference(path, data):
        raw = json.dumps(data, ensure_ascii=False).encode()
        path.write_bytes(raw)
        return dict(path=path.name, size_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())

    provenance = {}
    if channel is not None:
        provenance["channel_selection"] = dict(source_sha256=digest, selected_channel=channel)
    directory = root / "chunks" / "chunk-000001" if long else root
    directory.mkdir(parents=True, exist_ok=True)
    audit = directory / "one.strict.audit.json"
    data = json.loads(audit.read_bytes()) if audit.is_file() else {"final_text": "保留本地稿"}
    data["engine_evidence"] = [{"provenance": provenance}] * 2
    receipt = directory / "one.strict.receipt.json"
    ref = reference(receipt, {"artifacts": {"audit_json": reference(audit, data)}})
    audio = dict(raw_sha256=digest)
    if long:
        reference(root / "manifest.json", dict(audio_sha256=digest, run_fingerprint="test",
            chunks=[dict(chunk_id=directory.name, outputs=dict(receipt=str(receipt), audit_json=str(audit)))]))
        reference(root / "objective-result.json", dict(audio=audio,
            request=dict(mode="long-strict", run_fingerprint="test"),
            children=[dict(chunk_id=directory.name, strict_receipt=ref)]))
    else:
        reference(root / "one.objective-result.json", dict(audio=audio, request=dict(mode="strict"), strict_receipt=ref))
