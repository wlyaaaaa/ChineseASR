"""On-demand, metadata-only inventory; never loads models or source recordings."""
import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys

from .audio_outcome import long_transcript_available, validate_objective_result
from .model_lifecycle import write_json_atomic
from .retained_results import read_latest_complete_results
STATE_TEXT = dict(execution="执行", coverage="覆盖", quality="质量", completed="完成", unsupported="不支持", failed="失败", corrupt="损坏", complete="完整", partial="部分", unknown="未知", sufficient="有把握", low_confidence="把握较低")

SAMPLE_DIRS = ("acceptance", "batch-smoke", "benchmark-smoke", "closeout", "cloud-smoke",
               "e2e", "maintenance", "quality-acceptance", "smoke", "strict-", "a4-demo", "cloud-jobs")
SAMPLE_SOURCES = ("/eval/corpus/public-smoke-20260917/", "/asr-cloudfirst-acceptance/synthetic-zh.wav",
                  "/speech-check/wechat-warm-fixture-02.wav")


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def _sample(source):
    return any(part in str(source).replace("\\", "/").lower() for part in SAMPLE_SOURCES)


def covered_ms(chunks):
    """Union overlapping chunk intervals; gaps and repeat calls are not duration."""
    end, total = 0, 0
    for start, stop in sorted((c["start_ms"], c["end_ms"]) for c in chunks):
        if start < 0 or stop < start:
            raise ValueError("invalid chunk interval")
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def dictation_history(log):
    samples, starts = [], []
    sample_digest = hashlib.sha256()
    checked = False
    last_text = legacy_return = latest = None
    device = "麦克风"
    raw_bluetooth_attempts = []
    opened = False
    beijing = timezone(timedelta(hours=8))
    # The listener retains one rotated file. Read it first so a rollover cannot count the same file twice.
    for path in (log.with_suffix(".log.1"), log):
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
        except FileNotFoundError:
            continue
        checked = True
        for line in lines:
            record = re.fullmatch(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) \w+ (.*)", line)
            if not record:
                continue
            timestamp, message = record.groups()
            at = datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S,%f").astimezone(beijing)
            match = re.fullmatch(r"dictation model operation=transcribe seconds=([\d.]+)(?: chars=(\d+))?", message)
            if match:
                samples.append(float(match[1]))
                sample_digest.update(f"{timestamp} {match[1]}\n".encode("ascii"))
                if match[2] is None:
                    legacy_return = at
            elif message.startswith("microphone open requested device="):
                starts.append(at)
                opened = False
                latest = "最近一次启动还没有录音结果"
                raw_bluetooth_attempts.clear()
                device = "DJI Mic Mini " if message.endswith("device='DJI Mic Mini'") else "麦克风"
            elif message.startswith("microphone open attempt "):
                raw_bluetooth_attempts.append("bthhfenum.sys" in message and "Windows WDM-KS" in message)
            elif message.startswith("microphone open failed"):
                unavailable = message.endswith("(unavailable)") or (
                    message == "microphone open failed" and raw_bluetooth_attempts and all(raw_bluetooth_attempts))
                problem = "没连上" if unavailable else "打不开"
                latest = f"最近一次没录到：{device}{problem}"
            elif message.startswith("microphone open timed out"):
                latest = f"最近一次没录到：{device}打开超时"
            elif message.startswith("microphone capture started"):
                opened = True
                latest = "最近一次开了麦，还没有出字"
            elif (message.startswith("microphone capture closing") and " samples=0 " in message
                  and latest == "最近一次开了麦，还没有出字"):
                latest = "最近一次没录到：麦开了，但没收到声音"
            elif opened and message in {"dictation session failed", "dictation initialization failed"}:
                latest = "最近一次听写故障：语音模型运行失败"
            elif message == "dictation text insertion failed":
                latest = "最近一次听写故障：识别出了字，但没能打进输入框"
            elif message == "dictation text available to copy; insertion temporarily unavailable":
                latest = "最近一次识别出了字，当时没有能打字的地方，文字可以复制"
            elif message == "dictation text inserted":
                last_text, latest = at, "最近一次已出字"
    if not checked:
        return None
    through = last_text or legacy_return
    newer_starts = sum(through is None or at > through for at in starts)
    if last_text:
        parts = [f"最近出字 {last_text:%m-%d %H:%M}"]
    elif legacy_return:
        parts = [f"最近一次识别 {legacy_return:%m-%d %H:%M}（那时的日志不记有没有出字）"]
    elif not starts:
        parts = ["留存日志里还没有启动听写的记录"]
    else:
        parts = ["留存日志里还没有出字记录"]
    if through or starts:
        parts.append(f"{'之后' if through else '共'}启动听写 {newer_starts} 次")
    if latest and (newer_starts or "故障" in latest):
        parts.append(latest)
    median = statistics.median(samples) if samples else None
    if median is not None:
        parts.append(f"以往每段识别用时中位数 {median:.3f} 秒（共 {len(samples)} 段）")
    # On 2026-12-01, TimeAudit matched all 361 samples within a second of the
    # recorded inference intervals. None of the matched CPU samples reached 100%.
    cpu_checked = sample_digest.hexdigest() == "8a1e89db9cb10d051647270000f8ffe4002acd6581e7d6f9280fc29d6a9502d5"
    return dict(text="；".join(parts), scope="留存的桌面听写日志", median_seconds=median, samples=len(samples),
                through=through.isoformat() if through else None, cpu_checked=cpu_checked)


def model_card(config_root, sizes):
    """Summarize installed weights and configured cloud routes without machine paths."""
    import yaml

    def load(name):
        path = config_root / "configs" / name
        return yaml.safe_load(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}

    config, dictation = load("models.yaml") or {}, load("dictation.yaml") or {}
    if not config:
        return None
    engines = config.get("engines", {})
    strict = config.get("strict", {})
    uses = {}
    for engine, label in (
        (dictation.get("engine"), "Win+H 听写"),
        (strict.get("primary_engine"), "本地精转"),
        (config.get("defaults", {}).get("engine"), "本地快转"),
        (strict.get("secondary_engine"), "交叉复核"),
    ):
        model = engines.get(engine, {}).get("model")
        if isinstance(model, str) and model:
            uses.setdefault(model.rsplit("/", 1)[-1], []).append(label)
    aligner = config.get("alignment", {}).get("model")
    if isinstance(aligner, str) and aligner:
        uses.setdefault(aligner.rsplit("/", 1)[-1], []).append("补时间位置")
    local = [dict(name=name, bytes=sizes.get(name), purpose="、".join(labels)) for name, labels in uses.items()]
    remaining = {name: size for name, size in sizes.items() if name not in uses}
    if remaining:
        local.append(dict(name=f"另外 {len(remaining)} 个组件",
                          bytes=sum(remaining.values()), purpose="其他已安装的模型组件"))

    cloud_config = config.get("cloud_review", {})
    cloud = {}
    route_names = dict(short="短录音", long="长录音", speaker="说话人", dialect="方言", hotwords="热词")
    for route, profile in cloud_config.get("routes", {}).items():
        name = cloud_config.get("models", {}).get(profile, {}).get("id")
        if isinstance(name, str) and name and route in route_names:
            cloud.setdefault(name, []).append(route_names[route])
    return dict(local=local, cloud=[dict(name=name, purpose="、".join(labels)) for name, labels in cloud.items()])


def _long_complete(directory, data, chunks):
    if validate_objective_result(data) or not long_transcript_available(data):
        return False
    manifest = _json(directory / "manifest.json")
    plan = manifest.get("chunks", [])
    if (manifest.get("audio_sha256") != data["audio"]["raw_sha256"]
            or manifest.get("channel_selection") is not None
            or manifest.get("evidence_status") != "verified"
            or manifest.get("objective_outcome") != data["objective_outcome"]
            or manifest.get("objective_result_reference") != "objective-result.json"
            or not manifest.get("run_fingerprint")
            or manifest["run_fingerprint"] != data["request"].get("run_fingerprint")
            or len(plan) != len(data["children"])):
        return False
    for item, child in zip(plan, data["children"]):
        key = child["chunk_id"]
        coverage = child["audio"]["coverage"]
        if (item.get("chunk_id") != key or item.get("status") != "succeeded"
                or item.get("evidence_status") != "verified"
                or item.get("start_ms") != coverage["start_ms"] or item.get("end_ms") != coverage["end_ms"]
                or chunks.get(directory / "chunks" / key) != _chunk_binding(child)):
            return False
    return True


def _chunk_binding(data):
    return tuple(data.get(key) for key in ("idempotency_key", "objective_outcome", "transcript_available",
                                           "raw_artifacts", "strict_receipt"))


def collect(data_root, code_root):
    out = data_root / "outputs"
    if not out.is_dir():
        raise FileNotFoundError("retained output directory is unavailable")
    local, cloud = [], []
    chunks = {}
    states = {key: Counter(dict.fromkeys(values, 0)) for key, values in (
        ("execution", ("completed", "unsupported", "failed")), ("coverage", ("complete", "partial", "unknown")),
        ("quality", ("sufficient", "low_confidence", "unknown")))}

    def normalize(path, data, *, is_chunk=False):
        is_cloud = path.name.endswith(".result.json")
        if is_cloud:
            intent = _json(path.with_name(path.name.replace(".result.json", ".intent.json")))
            source = intent.get("audio_path", "")
            if _sample(source) or data.get("status") != "succeeded":
                return None
            transcript = path.with_name(path.name.replace(".result.json", ".transcript.txt"))
            row = dict(source_id=data.get("source_audio_sha256"), at=data["completed_utc"],
                       complete=transcript.is_file() and transcript.stat().st_size > 0,
                       duration_seconds=covered_ms(data.get("chunks", [])) / 1000, route="cloud")
            cloud.append(row)
        else:
            source = data.get("analysis", {}).get("source_path", "")
            if _sample(source):
                return None
            for key, counter in states.items():
                counter[data.get(key, {}).get("status") or "unknown"] += 1
            stem = path.name.removesuffix(".objective-result.json")
            candidates = ([path.parent / "transcript.md"] if path.name == "objective-result.json" else
                          [path.with_name(stem + ".strict.md"), path.with_name(stem + ".md")])
            transcript = next((p for p in candidates if p.is_file() and p.stat().st_size), None)
            refs = data.get("raw_artifacts", [])
            source_id = data.get("audio", {}).get("raw_sha256")
            retained = (bool(source_id) and transcript is not None
                        and data.get("execution", {}).get("status") == "completed"
                        and data.get("coverage", {}).get("status") == "complete")
            if path.name == "objective-result.json":
                complete = retained and _long_complete(path.parent, data, chunks)
            else:
                retained = retained and bool(refs) and all((path.parent / ref["path"]).is_file() for ref in refs)
                complete = retained and data.get("transcript_available") is True
            if is_chunk and retained and data.get("strict_receipt"):
                if not validate_objective_result(data) and all(
                        (path.parent / ref["path"]).is_file()
                        and (path.parent / ref["path"]).stat().st_size == ref["size_bytes"]
                        for ref in [*refs, data["strict_receipt"]]):
                    chunks[path.parent] = _chunk_binding(data)
            duration = data.get("coverage", {}).get("end_ms") or data.get("analysis", {}).get("duration_ms")
            row = dict(source_id=None if is_chunk else source_id,
                       at=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
                       complete=complete, duration_seconds=duration / 1000 if duration else None, route="local")
            local.append(row)
        row.update(source_name=Path(source).name if source else "未记名", transcript=transcript)
        return row

    paths = []
    for path in out.rglob("*objective-result.json"):
        if path.relative_to(out).parts[0].startswith(SAMPLE_DIRS):
            continue
        if path.parent.parent.name == "chunks":
            normalize(path, _json(path), is_chunk=True)
        else:
            paths.append(path)
    latest = read_latest_complete_results(paths + list((out / "cloud-jobs").glob("*.result.json")), normalize)
    local_ids = {r["source_id"] for r in local if r["source_id"]}
    complete = [r for r in local if r["complete"] and r["source_id"]]
    lc, cc = {r["source_id"] for r in complete}, {r["source_id"] for r in cloud if r["complete"] and r["source_id"]}
    durations = {identity: max(r["duration_seconds"] for r in cloud if r["source_id"] == identity and r["complete"])
                 for identity in cc}
    metrics = dict(complete_audio=len(lc | cc), local_complete=len(lc), cloud_complete=len(cc),
                   overlap=len(lc & cc), local_audio=len(local_ids), local_receipts=len(local),
                   local_complete_receipts=sum(r["complete"] for r in local), cloud_results=sum(r["complete"] for r in cloud),
                   cloud_hours=round(sum(durations.values()) / 3600, 4),
                   cloud_latest=max((r["at"] for r in cloud if r["complete"] and r["at"]), default=None),
                   cloud_undated=sum(r["complete"] and not r["at"] for r in cloud),
                   cloud_unnamed=sum(r["complete"] and r["source_name"] == "未记名" for r in cloud),
                   local_missing_duration=sum(r["duration_seconds"] is None for r in complete),
                   local_missing_duration_audio=len({r["source_id"] for r in complete if r["duration_seconds"] is None}),
                   local_latest=max((r["at"] for r in complete), default=None))
    index = out / "api/file-jobs"
    metrics["file_job_success"] = sum(_json(p).get("status") == "succeeded" for p in index.glob("*.json") if re.fullmatch("[0-9a-f]{64}", p.stem)) if index.is_dir() else None
    jobs = _json(out / "api/jobs.json")
    metrics["api_retained_jobs"] = len(jobs["jobs"]) if "jobs" in jobs else None
    metrics["api_retained_jobs_at"] = jobs.get("updated_at")
    metrics["receipt_states"] = dict(text=f"{len(local)} 份回执；分三组统计，不是准确率", denominator=len(local),
                                    **{key: dict(value) for key, value in states.items()})
    receipt_rows = [dict(dimension=key, state=state, count=count, denominator=len(local),
                         text=f"{STATE_TEXT[key]} · {STATE_TEXT.get(state, state)}：{count}/{len(local)}", state_text=STATE_TEXT.get(state, state))
                    for key, values in states.items() for state, count in sorted(values.items())]
    models = data_root / "models"
    components = list((models / "modelscope").glob("*/*")) + list((models / "aligner").glob("*"))
    metrics.update(model_components=sum(p.is_dir() for p in components) if models.is_dir() else None,
                   models_bytes=sum(p.stat().st_size for p in models.rglob("*") if p.is_file()) if models.is_dir() else None)
    metrics["model_list"] = [dict(text=p.name, state_text="已下载组件") for p in sorted(components) if p.is_dir()]
    model_sizes = {p.name: sum(child.stat().st_size for child in p.rglob("*") if child.is_file())
                   for p in components if p.is_dir()}
    metrics["model_card"] = model_card(code_root, model_sizes)
    metrics["dictation_history"] = dictation_history(out / "dictation/runtime.log")
    files = subprocess.check_output(["git", "-C", str(code_root), "ls-files", "-z"]).decode("utf-8").split("\0")
    size = dict(docs_chars=0, code_lines=0, code_chars=0)
    for name in filter(None, files):
        path = code_root / name
        if path.suffix.lower() not in {".md", ".py", ".ps1", ".vbs", ".sh", ".gs"}:
            continue
        text = path.read_text(encoding="utf-8-sig")
        characters = sum(not c.isspace() for c in text)
        if path.suffix.lower() == ".md":
            size["docs_chars"] += characters
        else:
            size["code_lines"] += len(text.splitlines())
            size["code_chars"] += characters
    recent, named, artifacts, aliases = [], [], [], {"asr.transcripts": dict(path=str(out.resolve()), format="exists")}
    now = datetime.now(timezone.utc)
    ordered = sorted(((datetime.fromisoformat(r["at"]), r) for r in latest.values()),
                     key=lambda item: item[0], reverse=True)
    available = [(at, row) for at, row in ordered if row["transcript"]]
    month = [(at, row) for at, row in available if now-timedelta(days=30) <= at <= now]
    totals = dict(total=len(available), count_30d=len(month),
                  count_7d=sum(at >= now-timedelta(days=7) for at, _ in month))
    for index, (_, row) in enumerate(ordered[:20], 1):
        route = "云端" if row["route"] == "cloud" else "本地"
        duration = f"{row['duration_seconds']:g} 秒" if row["duration_seconds"] is not None else "时长未记录"
        record = dict(at=row["at"], route=row["route"], duration_seconds=row["duration_seconds"], state_text="留存正文完整")
        recent.append(dict(record, text=f"稿件 {index:02d} · {route} · {duration}"))
        named.append(dict(record, text=row["source_name"]))
    for _, row in month[:500]:
        route = "云端" if row["route"] == "cloud" else "本地"
        duration = f"{row['duration_seconds']:g} 秒" if row["duration_seconds"] is not None else "时长未记录"
        artifacts.append(dict(at=row["at"], kind="transcript", title=f"{row['source_name']} · {route} · {duration}",
                              status="completed", public="owner",
                              open=dict(source="asr.transcripts", path=row["transcript"].relative_to(out).as_posix())))
    metrics["recent"] = recent
    return metrics, receipt_rows, size, dict(metrics=dict(recent_named=named), artifacts=artifacts, artifact_totals=totals), aliases


def write_snapshot(data_root, code_root, output, owner_output, sources_output):
    output, owner_output, sources_output = (p.resolve() for p in (output, owner_output, sources_output))
    metrics, receipts, size, owner, aliases = collect(data_root, code_root)
    jobs_at = metrics.pop("api_retained_jobs_at", None)
    previous, now = _json(output), datetime.now(timezone.utc).isoformat()
    checked = {"models_bytes", "model_list", "cloud_unnamed", "dictation_history",
               "local_missing_duration", "local_missing_duration_audio"}
    times = {key: previous.get("times", {}).get(key, now)
             if key not in checked and previous.get("metrics", {}).get(key) == value else now
             for key, value in metrics.items()}
    if metrics["dictation_history"] is None:
        times["dictation_history"] = None
    times["api_retained_jobs"] = (datetime.fromtimestamp(jobs_at, timezone.utc).isoformat()
                                  if type(jobs_at) in (int, float) else None)
    inventory = ("complete_audio", "local_complete", "cloud_complete", "overlap", "local_audio",
                 "local_receipts", "local_complete_receipts", "local_latest", "receipt_states")
    times["inventory"] = previous.get("times", {}).get("inventory", now) if all(
        previous.get("metrics", {}).get(key) == metrics[key] for key in inventory) else now
    size["at"] = previous.get("size", {}).get("at", now) if all(previous.get("size", {}).get(k) == v for k, v in size.items()) else now
    public = dict(v=1, at=now, checked_at=now, scope="本机留存的转写结果", metrics=metrics,
                  times=times, receipt_records=receipts, size=size, artifacts=[])
    public["at"] = previous.get("at", now) if all(previous.get(k) == v for k, v in public.items()
                                                if k not in {"at", "checked_at", "times"}) else now
    owner.update(v=1, at=public["at"], scope="同原音合并后的完整正文；成品只列近30天、最多500份；文件名和正文仅本人")
    for path, payload in ((output, public), (owner_output, owner)):
        if _json(path) != payload:
            write_json_atomic(path, payload, newline="\n")
    registration = dict(sources={"asr.snapshot": dict(path=str(output)), "asr.owner": dict(path=str(owner_output)), **aliases})
    if owner_output.with_name("live.contract.json").is_file():
        registration["contract"] = dict(path=str(owner_output.with_name("live.contract.json")))
    write_json_atomic(sources_output, registration, newline="\n")
    manifest_path = owner_output.parent.parent.parent / "manifest.json"
    manifest = _json(manifest_path)
    for item in manifest.get("files", []):
        if (manifest_path.parent / item["target_relative_path"]).resolve() == owner_output:
            data = owner_output.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if item["sha256"] != digest:
                item.update(bytes=len(data), sha256=digest)
                manifest["backed_up_at_utc"] = now
    if manifest and _json(manifest_path) != manifest:
        write_json_atomic(manifest_path, manifest, newline="\n")
    return public


def refresh_after_change(data_root):
    from .process_control import managed_popen_kwargs, terminate_process_tree
    output = data_root / 'outputs'
    try:
        process = subprocess.Popen([sys.executable, '-B', '-m', 'zh_asr.live_snapshot', '--data-root', str(data_root),
            '--output', str(output/'live.snapshot.json'), '--owner-output', str(output/'live.owner.snapshot.json'),
            '--sources-output', str(output/'live.sources.json')], stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **managed_popen_kwargs())
        try:
            if process.wait(timeout=120): raise subprocess.CalledProcessError(process.returncode, 'live_snapshot')
        finally: terminate_process_tree(process)
    except Exception as error:
        reason = f'live_refresh_failed: {type(error).__name__}'
        if sys.stderr is not None:
            import logging
            logging.getLogger(__name__).warning(reason)
        else:
            # The detached Windows worker uses pythonw, which has no stderr.
            try:
                write_json_atomic(output / 'live.refresh-error.json',
                                  dict(at=datetime.now(timezone.utc).isoformat(), reason=reason))
            except OSError:
                pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--owner-output", type=Path, required=True)
    parser.add_argument("--sources-output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = write_snapshot(args.data_root, args.code_root, args.output, args.owner_output, args.sources_output)
    print(json.dumps(dict(at=result["at"], complete_audio=result["metrics"]["complete_audio"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
