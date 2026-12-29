# ChineseASR 项目规则

本文“决定”编号统一指向 [《本人的决定原话》](E:/.agents/docs/owner-decisions.md)。本文件只定义项目业务语义与硬边界；机器任务、运行时与恢复归 PCConfig，Git 事实按项目接入入口核对。

## 做什么之前先读哪份

| 做什么 | 先读哪份 |
| --- | --- |
| 文件转写、听写、实时字幕与命令速查 | `README.md` |
| 听写交互、实时字幕（sherpa-onnx CPU）与热识别 | `docs/dictation-and-live-caption.md` |
| 云入口协议、用量投影、Key 同步与续作 | `docs/cloud-transcription.md` |
| 哈希回读、复听稿、客观结果、API 与评测 | `docs/transcript-readback-and-evidence.md` |
| 按需说话人归属与私有 `person:self` 声纹锚 | `docs/speaker-attribution.md` |
| 架构配置与质量/模型维护 | `docs/architecture.md`、`docs/quality-and-model-maintenance.md` |
| 文案对齐 / 实况取数 / 公开边界 | `docs/known-text-alignment.md`、`docs/live-integration.md`、`docs/public-release.md` |

## 文件转写与云优先路由

- **原音唯一依据与统一入口**：先取原音频，由电脑本项目转写核对或复用绑定原音哈希的电脑稿；手机自带转写和 AI 摘要不作事实依据，漏转不代表没说过。所选与后台文件录音统一走 `file-job --audio <原音绝对路径>`，项目内部决定云优先与本地兜底，调用方不复制路由、免费期或凭据规则。模型一致、云端成功、对齐成功或文件完整均不等于逐字准确认证，分歧回核原音。
- **本地默认引擎**：维持 `configs/models.yaml`——`quick` 用 SenseVoiceSmall，`strict`（及 `baseline`）用 Qwen3-ASR-1.7B + SenseVoiceSmall；保留按需对齐（Qwen3-ForcedAligner）与私有 `person:self` 声纹锚（`FireRedASR2-LLM` 与 `Paraformer` 说话人分离已退役）。短/长/批量入口守时长约束并留原音与声道；质量旁路与原始审计分开，不因补充失败删正文。
- **云优先、免费期到期与费用边界**：
  - `configs/models.yaml` 的 `free_until` 免费期内且云通道启用、未暂停时优先云转写（不等本地结果或疑难标记，无需逐次授权）；零余额仍可能后付费欠费，当前不开用完即停，本地不计算剩余额度。
  - 模型名、HTTP/WS 类型、路由及 `free_until` 只看 `configs/models.yaml`，换套餐或停用同步改配置、实况随更新。过期自动不传并写明「免费期已到期，云端未跑」，且**到期停用一律在实况登「要你知道」并推手机提醒本人**（自动切本地也不静默结束，本人 2026-12-25 定）；显式授权单次上传可继续但标可能计费。
  - 云不可用、已到期或本次失败时记原因并用本地 `strict`（超长切 `long-strict`）兜底；出现 `needs_review`、引擎分歧、`[疑似]` 或口音噪声疑难录音且无云免费期时，默认把本地初稿与原音频交给 Antigravity 的 Gemini 用现有订阅额度按 `E:\.agents\config\model-roster.json`「听音查错、音频复听与成片听审（跨项目共用耳朵）」原音复听校对（不可用按清单换后备如 GPT），**不默认走按量付费云转写**（本人 2026-12-25 定）。
  - 云端报额度用完、欠费、余额不足、无权限或模型下线时停自动上传，待本人说恢复或配置换新模型/新免费期再开；网络临时错只标本次，手动暂停不自动解除。既有本地复核标记仍可补跑，不再是云优先前置；本地与云结果并排留存标分歧，不覆盖原文。`outputs/cloud-jobs` 记录上传，不作额度账本。
- **凭据、资料锁与续作**：只读 PCConfig 共享加密 Key 副本直连 HTTP/WS（不用公网 URL，不绑定密码中心传输目标），Key 仅驻内存、不进参数/产物/普通日志；仅旧 Key 被明确拒绝无效时从密码中心只读一次候选重试本次失败请求，成功才原子换副本，超时/未知不触发刷新或重传。带 `AGENTS_BACKGROUND_AUTOMATION=1` 的后台任务免查资料锁（脱离 worker 仅收本次标记、不改共享环境）；对话任务只读 `CheckPersonalDataAccess`（失败按锁住处理，不弹验证），云文件在分块边界重查，锁定后停在块边界、解锁后沿同一云作业只接续未发送的块。同原音哈希复用成功稿，重复调用只查进度，未知发送结果不重传。有全文缺句时保留全文并明示缺口，不为补时间重转，按需用 `python -m zh_asr align`（能力检查 `alignment-info`，不把对齐覆盖当文字真实性）。不建常驻轮询器或定时任务，GPU 冲突等下次调用。
- **微信实时会话**：WeChatDirect 管总时限；复用已有微信转写，否则预就绪 `zh_asr.realtime` 与云通道并行，不冷加载或启文件作业；结果保留原音哈希、全段覆盖与真实耗时，空文本/未覆盖/超时不标完整转写。
- **私有 `person:self` 声纹锚**：下次确需用本人声音判断时再请本人听参考样本确认，平时不主动安排（决定：Q2709）；此前保持 `inferred` 可替换，不作已确认（见 `docs/speaker-attribution.md`）。

## 桌面听写与实时字幕

- **桌面听写（`configs/dictation.yaml`，入口 `.venv\Scripts\python.exe -m zh_asr.dictation`，自启 `scripts\dictation.ps1 -Mode Install`）**：
  - 单 `Qwen3-ASR-1.7B` 绕开文件审计链，不自动发回车、不加 LLM 润色或双模型等待；录音和最近文本仅驻内存，主动复制才写剪贴板。
  - Win+H / Ctrl+Win+H（含远控）显隐并续/停录音；按显示器硬件 ID 优先 VDD 回退主屏、仅显一小窗、保留拖动不复位；极简白底绿标 200×75 实际像素、20px 状态说明与可点击状态点（绿/黄/红），不加常驻标题或设备栏。
  - 识别结果跟随写入时当前输入位置（含切换前未识完文字）；切窗保持录音不报红，无焦点或修饰键未释放给中性提示、恢复后只输新字不重放旧字，发送失败报错不阻下段（决定：ASRF01～ASRF03）。
  - 登录仅启托盘、首次录音冷启动并同步收音，每段后权重回内存并释显卡租约，空闲 20 分钟（`idle_unload_seconds: 1200`）退模型进程；加载推理须有界恢复，区分加载/GPU 排队/麦克风故障；AICLI 实际跑本地大模型需显卡才经 Broker 让出。
  - 修复只做后台程序检查，不操作本人键鼠/前台体验验收，不安排本人额外测试；已取消前台验收不挂待办（决定：ASRF04、ASRF05）。
- **实时字幕**：听写托盘运行时按 `Shift+Win+H` 或右键选「实时字幕」开关，也可直接运行 `.venv\Scripts\pythonw.exe -m zh_asr.live_caption`。首次准备或修复模型用 `scripts\download-models.ps1 -Engine caption`。
  - 独立进程用 `sherpa-onnx` 跑本地 `SenseVoiceSmall INT8`（4 线程 CPU），不加载 PyTorch、不占显卡租约，可与听写和文件转写并行。音频与文字仅驻内存，不写输入框，关窗退出。
  - 加载时同步采集电脑播放声音，落后超过 2.5 秒的待识别片段跳过。跳过整段语音时在标题栏短暂提示约多少秒，提示不进入「复制近 3 分钟」正文或点句回听索引（见 `docs/dictation-and-live-caption.md`）。

## 模型维护、资源调度与公开边界

- **模型与依赖**：AI 可自主做兼容可回退的依赖更新并同步维护 Qwen 权重身份与 pin（决定：9/27 中文转写维护与显卡分工）；无明确同口径公开中文评测/官方/独立复现改进证据维持现模，不同用途分别判断（不因听写损重要录音），不建定时下载服务，换模依据与回退记入配置/提交；私人录音不作默认测试集。
- **GPU 与桌面**：GPU 工作统一走 LocalGpuBroker：OCR 与 ASR 可并行、同类串行、Ollama 大语言模型与二者互斥（决定：9/27）。禁暂停/停止 Wallpaper Engine 或改无关播放规则，后台助手隐藏。
- **验证与公开**：常规验证 `python -m unittest discover -s tests`，软件检查不冒充语音准确率；源音频、正文、权重、日志与私人评测不进公开 Git，保留原录音与并发工作。
