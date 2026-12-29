# 哈希回读、证据链、本地 API、长音频与评测

本分册收录文件转写回读协议、AI 复听辅助稿格式、证据与空转写客观状态、本地 API/Smart 层、长音频断点续跑、批量输出规则、评测/Benchmark 及常见问题。命令速查见 [README.md](../README.md#一分钟使用)，内部实现与调度架构见 [架构说明](architecture.md)。

## `file-job` 恢复与传输细节

- Windows 一次性 worker 由固定脚本经 WMI 隐藏启动，脱离提交方计划任务进程组，不新建计划任务或常驻调度器。本地 API 消失时先查已完成稿件，再由下次查询安排原入口恢复，返回 `queued/reason=local_api_recovering`；旧本地作业超过 1 小时（`LOCAL_TIMEOUT_SECONDS = 3600`）取消并标可重试失败，不挡其他录音。
- 提交进程在本机接单后、保存作业号前中断时，下次查询按提交时间与原音哈希找回唯一匹配作业；恢复进程再提交前也会查原稿。即使服务收尾报错，长录音仍可按整段覆盖、分块回执与对应正文核验后复用，缺段或残稿沿原入口续跑。
- 本地显卡被占用返回 `waiting_gpu`；协调服务不可用、无法核验申请进程或释放失败时返回 `failed` 并在作业记录 `gpu_broker_reason` 保留原因。
- 云分块单次网络请求最长 `180 秒`，超过 `5 分钟`（`CLOUD_IDLE_SECONDS = 300`）无块进度终止自有进程树并留失败原因；整段另有按原音时长计算的上限。云产物存 `outputs/cloud-jobs`，单文件进度存 `outputs/api/file-jobs/<原音SHA256>.json`（API 裁剪最近 200 条终态后仍可由 `transcript-readback` 按 SHA 回读）。云成功但产物暂不可回读时保留失败原因，后续只重读产物；云已发、结果未知或身份被拒时不自动重传、换身份或改凭据绑定。

## 已有转写的哈希回读与 AI 复听辅助稿

```powershell
.\.venv\Scripts\python.exe -B -m zh_asr transcript-readback `
  --audio-sha256 <64-hex-source-sha256> `
  --jobs-snapshot .\outputs\api\jobs.json
```

- **只读范围**：从 `jobs.json`、单文件回执及同一输出根下的 API 旧任务、延后任务、`outputs/batch` 批处理和云结果中按原音 SHA-256 查稿；不读原音频、不启服务或模型、不建数据库或缓存。本地识别已完成、API 收尾失败时同步检查单文件恢复回执，保留原失败记录。
- **批量多版入口**：`zh_asr.transcript_readback.read_transcript_versions(jobs_snapshot, hashes)` 即使 `jobs.json` 缺失也按路径查默认 `outputs/batch/<条目>/batch-item.json` 和 `outputs/batch/<批次>/<条目>/batch-item.json`，返回各版独立 `text`、`artifact`、`quality`、`coverage`、`segments`。双路短稿完整核验后在 `artifact.transcript` 带整份 Markdown 的 `sha256` 和 `size_bytes`。
- **未审线索与长稿校验**：双路校对未通过时，能独立核验的短稿引擎原文或逐节与主引擎原文/回执/来源一致的整篇长稿，仅作 `artifact.unreviewed=true` 未审线索，无句时；缺整稿不拼分块。长稿 `quality.status=sufficient` 表示分块汇总可用、`evidence_status=verified` 表示完整性通过，两者不证明逐字准确；另看 `quality.review.json` 的 `quality.review.needs_review`（`null` 表示未知）。快速稿可从一致表头恢复「不适用双路校对」标记。初版云端重要稿仅完整符合当时专用格式才认定用途。
- **对齐恢复句时**：本机双路短稿与长稿可从同版对齐文件恢复部分句时；长稿按分块原音位置换算毫秒，`artifact.chunk_alignments` 按块列时间文件，`raw_path` 的 `chunks[i]` 对应第 `i` 块。对齐词跨分句标点时仅把共用该词的相邻句合成一条回听区间，句号后独立右引号等并回前句，纯标点无独立回听时间；长稿去重处按去重前整块核对，被截断句只留文字。重叠区、零时长或证据不符只留文字；看 `lookup_scope.segments_without_usable_timestamps` 或比较 `total_segments` 与 `timed_segments` 判缺口。
- **回读校验与结构**：同步核对 `job.request.audio_sha256`、objective sidecar 的 `audio.raw_sha256` 与 `idempotency_basis.source_audio_sha256` 及 raw artifact 的路径/字节/SHA-256。顶层字段：`schema`、`status`、`source_audio_sha256`、`segments`（至少含 `start_ms`、`end_ms`、`text`、`speaker`、`timestamp_granularity`、`raw_path`，可选合法细粒度 `timestamp`）、`artifact`、`quality`、`coverage`、`evidence_status`、`lookup_scope`（含 `alternatives`）。缺失、校验失败或无有效时间返回 `status=not_found` 或 `status=gap` 与 `gap.code`；在途任务返回 ID 供接续。同源哈希按时间可用性、证据、质量、覆盖与段数确定性取优。历史 `sentence_info` 逐字时间错位以 `sentence_timestamps_misaligned` 拒收。云结果一致性通过时返回 `timestamp_granularity=chunk`，需按句回听按 [已知文案与音频对齐](known-text-alignment.md) 补时间，核验匹配后自动返回 `timestamp_granularity=sentence` 和 `artifact.alignment`（仍保留原云稿 `quality.status=unknown`）。
- **AI 复听辅助稿（`*.relisten.json`）**：在通过原校验的本地整稿旁把 `.md` 换为 `.relisten.json`（UTF-8，原稿不动），由 `read_transcript_versions(..., include_relistens=True)` 读取：
  - `schema` 固定为 `zh_asr.relisten.v1`；`source_audio_sha256` 与 `base_transcript_sha256` 分别绑定原音与被复听整份 Markdown 原始字节；
  - `model` 记实际复听模型与档位，`text` 只放复听正文，`text_sha256` 为 `text` UTF-8 哈希；`uncertainties`（数组）和 `notes`（字符串）不参与搜词。
  - 合格复听稿以 `artifact.mode=ai-relisten`（带 `artifact.model`、`artifact.base_transcript`、`artifact.relisten`）附在原稿后，只供找文字，无可靠句时/说话人，不作证据、不计整稿覆盖或云次数、不用于自动复用或声纹判断；损坏/哈希不符或底稿仅未审线索时跳过。

## 输出文件、证据完整性与空转写客观结果

### 输出文件

| 文件 | 用途 |
| --- | --- |
| `*.strict.md` | 给人看的最终转写正文，尽量保持干净 |
| `*.strict.audit.md` / `.json` | 模型原文、相似度、分歧、flags、候选文本与判断依据 |
| `*.strict.review.json` | 面向机器和人工复核的结构化投影 |
| `*.strict.receipt.json` | 绑定 6 项严格产物路径、大小、SHA-256、语义声明与 bundle SHA |
| `*.objective-result.json` | 空转写与音频覆盖的客观结果旁路（long-strict 根与每块各有一份） |
| `*.qwen3-asr-1.7b.raw.json` / `*.sensevoice.raw.json` | 主/对照模型原始输出 |
| `manifest.json` / `metrics.json` / `review.md` | 长音频切片身份与断点状态 / 耗时与风险指标 / P0-P2 复核队列 |
| `benchmark.md` / `benchmark.json` | 与人工 truth 对齐后的评测结果 |

### `evidence_status` 语义

顶层 `succeeded` 仅表示产出结果，机器消费者必须同时读 `evidence_status`：
- `verified`：双引擎链完整执行且 final、audit、review 与两路 raw 通过收据哈希与语义交叉校验（不证明逐字准确，非数字签名或可信时间戳）；
- `provisional`：至少一路引擎失败，产出带 `[疑似]` 的回退文本，并列 `evidence_failures`；
- `unavailable`：证据链缺失、未同步重建收据的篡改、语义错配或任务失败；
- `pending`：仍在处理；
- `not_applicable`：quick 单引擎任务。

### 空转写客观结果（`*.objective-result.json`）

机器消费者必须读 `objective_outcome`，不能把空字符串、空数组、零字节或 `expect_empty` 当作无语音：
- `speech_transcribed`：有可观察转写文本（单引擎空文本附 `quality.status=low_confidence`）；
- `no_speech_detected`：仅在完整覆盖下取得规范 VAD 零区间或完整有效 PCM 全零负证据，并绑定 raw SHA-256、处理器/配置/策略/request hash、区间与非空负证据 hash；long-strict 须从 0 连续闭合到原时长、无 gap/exclusion 且全部子块绑定齐全才可聚合；
- `speech_detected_but_not_transcribable`：检测到语音区间但文本为空，保持 deferred/unknown；
- `indeterminate`：缺完整 VAD/负证据或存在预处理、模型、子进程、格式、覆盖不确定性。

正式正交字段：`execution.status ∈ {completed, failed, unsupported, corrupt}`、`coverage.status ∈ {complete, partial, unknown}`、`quality.status ∈ {sufficient, low_confidence, unknown}`（旧 `*_status` 仅留兼容）；`media_kind` 固定 `audio`。调用方治理字段经 API `caller_binding` 原样透传，服务到 CLI 子进程仅走 `ZH_ASR_CALLER_BINDING_JSON` 环境变量。

## 本地 API、Smart Wrapper 与 GPU 调度

```powershell
.\.venv\Scripts\python.exe -m zh_asr serve --host 127.0.0.1 --port 18666 --state-dir outputs\api
```

- `--host` 仅限 `127.0.0.1`（避开 LocalOCR 默认 `18665`）；校验本机 Host 与同源 Origin，提交任务需 `application/json`。
- 端点：`GET /health`、`GET /jobs`、`GET /jobs/{job_id}`、`GET /observer/jobs`、`GET /observer/jobs/{job_id}`、`POST /jobs/transcribe`、`POST /jobs/{job_id}/cancel`。
- `/observer/*` 只暴露调度元数据、chunk 计数和终态 RTF（`token` 固定 `not_applicable`），不返回路径、PID、命令、日志、正文、证据状态或 Broker 信息；证据消费者读 `/jobs*`。
- 会话 0 启动：本机维护程序可提供 `outputs/api/request-start.ps1`（无参数），默认端口不可用或 Broker 不可用时请求在登录会话恢复；未登录输出 `no_interactive_session`，文件留队待下次调用。
- 持久化：`outputs\api\jobs.json` 原子替换，保留活动/排队任务与最近 `200` 条终态（裁剪不删转写产物）；重启前在途任务标 `service_restarted` 失败终态。落盘失败时 `/health` 报 `persistence.status=degraded`、`ready=false` 并拒接新任务直至恢复。`/health` 的 `gpu_conflicts` 查外部计算进程：未知返回 `null`，无冲突返回 `[]`，并发健康检查共用一次查询，任务启动独立再查。
- LocalGpuBroker（`http://127.0.0.1:32100/_gpu_broker/*`）：所有公开路径先取 `120 秒` 短租约并每 `20 秒` 续期，Broker 不可用直接失败关闭（`-AllowGpuConflicts` 不能绕过）。ASR 与 OCR 并行、同族串行、Ollama 重型任务与二者互斥（启动前卸受管 Ollama 驻留模型，不停止 LocalOCR）。监督进程取租约，worker 携 opaque token 绑定自身 Windows 进程创建身份，监督进程消失由进程句柄 watchdog 终止 worker；运行中续租失败报 `gpu_broker_lost`，正常退出被回收不误报。

## 长音频断点续跑、批量输出与评测

- **长音频（`long-strict`）**：非标准输入先转 16 kHz / 16-bit / mono PCM WAV；`effective_chunk_sec` 受引擎、对齐器和质量配置约束，当前默认最多 `60 秒`。schema 2 `manifest.json` 记录源/派生 SHA-256、转换 provenance、模型配置 hash、权重收据、代码身份与切片状态；续跑逐块重验内容与收据，残留 `running`、篡改或身份变化均重跑。待处理 chunk 按两路最小 `max_request_inputs` 分批，每批每引擎仅加载一次。新 strict bundle 用包内相对引用，整目录搬迁仍可复验。
- **批量目录（`transcribe-folder.ps1`）**：默认沿用原目录名；重名、跨批同名、原音变化或重做时另选目录（见本轮 `summary.md`），移走同名文件仍可续跑；重做失败保留上一份成功稿，反复重做按同源同用途轮换两个目录。普通续跑校验输入、身份与成稿后跳过，`-Force` 强制重做。扫描排除输入目录内输出子目录，输出根包含或等于输入根时写入前报错。
- **评测与 Benchmark**：
  ```powershell
  .\scripts\eval.ps1 -Generate -GenerateOnly                                   # 生成本地合成/对抗评测集
  .\scripts\eval.ps1 -Generate -Force                                          # 运行内置评测
  .\scripts\benchmark.ps1 -AudioDir C:\path\to\audio -TruthDir C:\path\to\truth # 按 stem 匹配真值跑 benchmark
  ```
  benchmark 写 `_manifest\manifest.json`，不复制源音频或 truth；私人录音 benchmark 不提交公开仓库。

## 常见问题

- **为什么 strict 比 quick 慢？** strict 跑双模型并写完整审计/收据，目标低幻觉与可复核；quick 只跑单模型。
- **为什么 smart 返回 `blocked`？** LocalGpuBroker 不可用、同族 ChineseASR 占用、Ollama 重型任务占用或释放失败；LocalOCR 与 ASR 可并行，以 Broker 返回的 owner/reason 为准，`-AllowGpuConflicts` 不能绕过。
- **为什么正文有 `[疑似]` 或 `[听不清]`？** 模型证据不足、两路大分歧、单路失败或命中幻觉风险规则；详见 `strict.audit.md` / `.json`。
- **换更强模型要改代码吗？** 同一 adapter 内优先改 `configs\models.yaml` 并跑 `download-models.ps1` / `strict.ps1` / `smoke-asr-smart.ps1`；新增运行时才加 adapter，保持统一 `generate(...)` 输出形状。
