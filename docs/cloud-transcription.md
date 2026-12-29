# 云端转写与质量复核

本分册收录 `scripts\asr-professional-cloud.ps1`、云状态与批量补跑脚本、WebSocket 累计用量投影及厂商 Key 副本同步与断点续作的完整协议。业务路由、免费期到期提醒与费用底线见 [AGENTS.md](../AGENTS.md)，速查命令见 [README.md](../README.md#重要录音与存疑质量复核云入口)。

## 唯一云入口与用途校验

`scripts\asr-professional-cloud.ps1` 是唯一的云上传入口：
- `qwen-audio-3.1-asr-flash`：HTTPS Base64，按配置每段最多 `120 秒`，支持 `-SpeakerDiarization` 与 `-KeepDialect`（说话人编号只在单段内有效）。
- `qwen-audio-3.1-asr-flash-message`：WebSocket 实时接口，把本地录音切成最多 `30 秒` 的单声道 PCM 段逐段送入，支持即时热词与较长录音；不能直接提交长文件。
- 不使用需要公网可访问 URL 的 Filetrans。录音原件及声道来源不改动；单声道 16 位 WAV 在程序内转采样，不启动 ffmpeg。不同内容音频可同时上传（原传输路线实测 6 条同时成功），相同内容轮流；直接脚本并发等待默认 `86400 秒`（24 小时），`file-job` 显式传 `-ConcurrentWaitSec 5` 只短等同一云请求。

用途与上传依据分开校验：
1. `-Important`：当前录音已明确归类为重要或专业录音，写入 `importance=important`、`important_only=true`。
2. `-CloudFirst` 不加 `-Important` 时是普通录音转写（`purpose=transcription`），与 `-QualityReview` 互斥。`-QualityReview` 用于当前选定的本地存疑转写复核（`purpose=quality_review`、`important_only=false`），与 `-Important` 互斥。
3. `-CloudFirst` 自带免费期内的自动上传依据，无需 `-CloudUploadAuthorized` 或 `-LocalOutDir`。已有本地稿件按 `pending_ai_session` 给出的 `next_command` 补跑，使用 `-AutomaticReview -LocalOutDir <本地结果目录>`，同样检查免费期和停用状态。
4. 本机共享加密 Key 副本可读；缺失或不可读时返回具体原因，文件入口沿用本地兜底。

**单次授权上传边界**：仅在本人明确同意本次上传及可能费用后，才将 `-CloudUploadAuthorized` 与 `-Important` 或 `-QualityReview` 之一配合使用（即使免费期已过也可上传）；录音重要或初稿存疑本身不代表已获授权。云入口不会自动启动本地双引擎；云转写成功后是否补本地证据链及如何回核分歧按 [AGENTS.md](../AGENTS.md) 与当次证据用途决定。

显式复核可选参数：`-Hotwords @{'高新区'=2;'开发区'=2}`、`-SpeakerDiarization`、`-KeepDialect`（后两者互斥）、`-ChannelIndex <从0起>`、`-ModelProfile`、`-ResumeJobId`。官方参考：[语音识别模型表](https://help.aliyun.com/zh/model-studio/asr-model)、[Flash HTTP 参数](https://help.aliyun.com/zh/model-studio/fun-asr-flash-recorded-speech-recognition-http-api)、[Message WebSocket 参数](https://help.aliyun.com/zh/model-studio/qwen-asr-message-client-events)、[模型价格](https://help.aliyun.com/zh/model-studio/model-pricing)。

## 免费期、停用状态与用量投影

- 每次尝试在 Git 忽略的 `outputs\cloud-jobs` 留下请求、供应商原始结果、投影结果、原音哈希、模型、时间及每段 usage；这些是作业记录，本地不预留或计算剩余额度（百炼官方 3.1 按 Token 计量，本地不以此拦截调用）。
- **WebSocket 累计用量投影**：3.1 Flash-Message 的 `result-generated.payload.usage` 是该段任务截至当前事件的累计用量，`task-finished.payload.usage` 是最终累计用量（[官方服务端事件说明](https://help.aliyun.com/zh/model-studio/qwen-asr-message-server-events)）。每段优先取最后一个非空 `task-finished` 用量，缺失则取最后一个非空 `result-generated` 用量，不把递增快照相加。作业级 `usage` 仅在所有段具有相同数值字段时逐字段相加；任一段缺失或字段不一致保留 `null`，不把未知当零。`duration` 是供应商逐段报告的累计音频秒数之和，不是去重源音时长，也不用于本地额度计算。
- **免费期与停用管理**：`free_until` 只读 `configs/models.yaml` 中每个云模型的带时区北京时间时刻（不含截止点）；停用状态保存在 `outputs\cloud-jobs\auto-cloud-state.json`。
  ```powershell
  python scripts/cloud-review-state.py status            # 回执含 enabled、free_until、model_free_until、reason、failure_reason
  python scripts/cloud-review-state.py public-status     # 公开安全投影
  python scripts/cloud-review-state.py pause --reason "暂停原因"
  python scripts/cloud-review-state.py resume
  ```

## 既有本地稿侧车交接与批量补跑

- 本地转写的 `quality.review.json` 标 `needs_review`、两引擎分歧、`[疑似]`、`provisional` 或作业带 `-Important` 时触发自动复核标记。本地 API 服务只在 `cloud.review.json` 标记 `pending_ai_session`，并将状态放入 `asr-smart.ps1 -Json` 的 `cloud_review` 字段，服务自身不上传；`asr-smart` 若先返回运行中，AI 应按 `next_status_command` 查询终态后再读 `cloud_review`。停用或免费期到期时本地只记原因、不安排上传。
- AI 会话读到待补跑状态后，执行侧车给出的命令：
  ```powershell
  .\scripts\asr-professional-cloud.ps1 -Audio <原音> -QualityReview -AutomaticReview -LocalOutDir <结果目录> -EvidenceStatus <本地状态> -Json
  ```
  （重要录音把 `-QualityReview` 换为 `-Important`）。
- **本地绑定校验**：指定 `-LocalOutDir` 时，先按原音 SHA-256 和声道核对本地结果（双路稿读回执绑定审计文字，长稿按清单核各块），核对失败返回 `local_review_binding_invalid` 且不上传。若云返回时本地稿已换版或移走，保留云结果并用 `local_review_error` 说明未比对原因，不写入其他稿件复核记录。批量补跑及复用已有云稿时逐份执行相同核对，核对失败的作业在 `missing_source_jobs` 中列明原因。
- **提示写入失败兜底**：配置、音频检查或侧车写入失败时，本地作业仍为 `succeeded`，`cloud_review` 标 `failed` / `cloud_review_not_scheduled` 并写明「云复核未安排成功」及原因（随作业历史保存，重启可查）；本地稿保留，修好后可沿单次或批量入口恢复，恢复后的侧车优先于历史失败提示。
- **批量补跑**：
  ```powershell
  python scripts/cloud-review-batch.py --dry-run                                        # 预览疑难作业、待补跑与 missing_source_jobs（默认仅查 E:\Music）
  python scripts/cloud-review-batch.py --dry-run --recover-root E:\Music --recover-root <目录> # 显式传入会替换默认列表；同时查多处须重复传
  python scripts/cloud-review-batch.py                                                  # 实际执行（先复用同哈希/用途/声道已有成功云稿）
  ```
  未传 `--recover-root` 时默认仅在 `E:\Music` 按同名且 SHA-256 完全一致找回失效源音；显式传入会**替换**默认列表（两处都查须重复传两次）。找不到的失效源音列在 `missing_source_jobs`，须由 AI 确认新路径后单独补跑。云结果留在 `outputs\cloud-jobs`，本地结果目录另写 `cloud.review.json` 并排保留文本与差异，不覆盖正文。网络、限流、超时或 5xx 只影响本次，不盲目重发同一段音频；失败明确返回原因并建议改用本地 `asr-smart`，保持云结果与本地证据链分开。`-Json` 标准输出仅返回最终回执，直接传输结果存 `outputs\cloud-jobs\<job>.provider.json`。

## 厂商 Key 副本与云请求续作

- **Key 读取与 401 同步**：云端 Key 原始登记归密码中心，共享副本由 PCConfig `E:\PCConfig\tools\vendor_key_copy.py` 维护在 `E:\Data\VendorKeys\qwen.dpapi`。ASR 正常请求只调 `load_key('qwen')`（HTTP Bearer 头 / WebSocket 握手鉴权），明文不进参数、请求 JSON、正文或日志；`cloud_review.py` 负责 HTTP body、WebSocket 帧、切段、声道、模型、热词与业务用途判断。
- 仅在 HTTP 401 或厂商明确报无效 Key 时，才调 `sync_key('qwen', validate=callback)` 只读取得候选，先在内存重试本次已知失败请求，成功才原子替换同名副本（每次只同步一次）；失败旧文件不变，回执保留具体 `cloud_key_refresh_*` 或 `cloud_key_sync_*` 原因。网络结果未知、超时、限流或其他错误不触发刷新。候选转写已成功但写副本失败时保留成功稿件，`key_copy_sync` 记录保存结果、不重传。对话来源的资料期仍经 `CheckPersonalDataAccess` 只读查询，自行启动后台任务按 `AGENTS_BACKGROUND_AUTOMATION=1` 免查。
- **检查点与断点续作**：一次调用保留 `<job_id>.intent.json`、`<job_id>.unclaimed.json`、`.provider.json` 和检查点。再次运行同命令会按音频 SHA-256、用途、声道、模型与请求参数接续未完成作业（或用 `-ResumeJobId <原作业 ID>` 指定，参数不一致时说明无法续作）。已成功的 operation 由检查点跳过不重发，兼容原传输留下的摘要与记录。
- `previous_outcome_unknown` 表示服务端是否完成未知，不自动重发或新建作业，保留请求体、模型与音频摘要供核对。成功作业保留原录音、最终正文与云回执，清理 `.work` 切段与 Base64/PCM 中间副本；失败、未完成或原录音已不在的作业保留中间文件。空文字或 `ASR_RESPONSE_HAVE_NO_WORDS` 记为单段「无语音」；中途停下而后续段未处理时整份仍保留失败状态。
- 回退传输改动用 Git 恢复源码与配置；副本手动同步或停用由 PCConfig 共享工具维护，不要求重装或重载密码中心。
