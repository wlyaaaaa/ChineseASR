# ChineseASR

中文录音转写、Windows 桌面语音输入与电脑声音实时字幕工具，面向 Windows + CUDA 工作站，追求低幻觉、可审计与可复现。本文是使用入口与命令速查；业务规则、云路由与费用边界见 [AGENTS.md](AGENTS.md)，机器任务与自启登记归 PCConfig。

## 文档索引

| 想做什么 | 先读哪份 |
| --- | --- |
| 云优先路由、费用边界、桌面规范与维护授权 | [AGENTS.md](AGENTS.md) |
| 桌面听写交互、实时字幕（sherpa-onnx CPU）与热识别会话 | [docs/dictation-and-live-caption.md](docs/dictation-and-live-caption.md) |
| 云入口参数、用量投影、侧车交接、Key 同步与断点续作 | [docs/cloud-transcription.md](docs/cloud-transcription.md) |
| 哈希回读、复听辅助稿、客观结果、API、长音频与评测排障 | [docs/transcript-readback-and-evidence.md](docs/transcript-readback-and-evidence.md) |
| 按需说话人归属与私有 `person:self` 声纹锚 | [docs/speaker-attribution.md](docs/speaker-attribution.md) |
| 架构、模型配置、质量处理与长期模型维护 | [docs/architecture.md](docs/architecture.md)、[docs/quality-and-model-maintenance.md](docs/quality-and-model-maintenance.md) |
| 已有文案对齐补时间 / 实况取数 / 公开发布边界 | [docs/known-text-alignment.md](docs/known-text-alignment.md)、[docs/live-integration.md](docs/live-integration.md)、[docs/public-release.md](docs/public-release.md) |

## 一分钟使用

在仓库根目录执行，AI 选中或后台提交的普通录音统一传入原音绝对路径：

```powershell
.\.venv\Scripts\python.exe -B -m zh_asr file-job --audio 'E:\selected.wav'
```

- 首次调用经 WMI 隐藏启动一次性脱离 worker 并立即返回 JSON；随后用同一命令查询/接续（状态 `queued`/`running`/`waiting_gpu`/`succeeded`/`failed`，附 `route=cloud|local`、`reason`、`fallback_reason`、`timestamps=available|unavailable` 与结果路径）。
- 按原音 SHA-256 复用已有成功稿；未命中时调用 `asr-professional-cloud.ps1 -CloudFirst -ConcurrentWaitSec 5`，云不适用/已到期/失败则自动回退本地 `strict`（超长切 `long-strict`），GPU 忙返回 `waiting_gpu` 等下次调用，不建常驻轮询器。
- 带 `AGENTS_BACKGROUND_AUTOMATION=1` 的定时/事件任务免查资料锁；对话任务先查 `CheckPersonalDataAccess`（锁住返 `queued/reason=personal_access_required`），云文件在分块边界重查，锁住即停在块边界、解锁后沿同一云作业只续传未发送的块。缺句级时间仍返回 `succeeded` 与 `timestamps=unavailable`，按需用 `align` 补时间。

### 本地模式、专业复核与批量转写

云免费期已过或不可用时，重要与存疑录音先跑本地 `strict` / `long-strict` 出初稿（已有同原音初稿直接复用），再按 [AGENTS.md](AGENTS.md) 用现有订阅对照原音复听校对。

```powershell
.\scripts\doctor.ps1                                                                   # 环境体检
.\scripts\asr-smart.ps1 -Audio C:\path\to\audio.wav -Mode strict -WaitSec 15 -Json     # 本地严格双模型
.\scripts\asr-smart.ps1 -Audio C:\path\to\long.wav -Mode long-strict -WaitSec 15 -Json # 长音频切片 + 续跑
.\scripts\asr-smart.ps1 -Audio C:\path\to\important.wav -Mode strict -Important -WaitSec 15 -Json
.\scripts\asr-smart.ps1 -Audio C:\path\to\audio.wav -Mode quick -WaitSec 15 -Json      # 单模型快稿（只在明确接受较少审计时使用）
.\scripts\transcribe-folder.ps1 -InputDir C:\path\to\audio-folder                      # 批量（-Force 重做）
.\scripts\smoke-asr-smart.ps1 -Json                                                    # 端到端 smoke
.\.venv\Scripts\python.exe -B -m zh_asr transcript-readback --audio-sha256 <64-hex> --jobs-snapshot .\outputs\api\jobs.json
```

**逐句时间截证据提醒**：`sentence_info` 仅作定位；时间存疑时先用 ffmpeg 前后多留几秒截出，放独立目录跑 `scripts\transcribe-folder.ps1`（strict）核实后再截取。详细回读、`.relisten.json`、`*.objective-result.json`、本地 API（`127.0.0.1:18666`）与评测见 [docs/transcript-readback-and-evidence.md](docs/transcript-readback-and-evidence.md)。

## Win+H / Ctrl+Win+H 语音输入

单模型 **Qwen3-ASR-1.7B**（`configs/dictation.yaml`，无双模型等待或 LLM 润色），白绿小胶囊 **200×75 实际像素**。登录仅启托盘、首次录音按需启动模型并同步收音，每段后权重回内存并释显卡租约，空闲 20 分钟（`idle_unload_seconds: 1200`）退进程；音频与文本仅驻内存。

- 先点输入框按 **Win+H** / **Ctrl+Win+H** 显隐并续/停录音；小箭头/右键选麦或复制最近文字；**Esc** 依次关前台快捷键速查卡 → 鼠标下局部实时小窗 → 取消未输入部分；按 `panel_monitor_ids` 优先 VDD 回退主屏。
- 管理脚本（`Install` 默认不建开始菜单快捷方式，按需加 `-CreateShortcut`）：
  ```powershell
  .\scripts\dictation.ps1 -Mode Install    # 安装依赖、登录自启并立即启动
  .\scripts\dictation.ps1 -Mode Status     # 查安装与当前会话运行状态
  .\scripts\dictation.ps1 -Mode Stop       # 退出监听与模型
  Start-ScheduledTask -TaskName 'ChineseASR Dictation' -TaskPath '\' # 仅恢复后台托盘
  .\scripts\dictation.ps1 -Mode Start      # 等同按 Win+H
  .\scripts\dictation.ps1 -Mode Restart    # 重启并触发录音
  .\scripts\dictation.ps1 -Mode Uninstall  # 移除登录自启，保留项目与模型
  ```

### 电脑播放声音的实时字幕

托盘运行时按 **Shift+Win+H**（或右键托盘 **实时字幕**）开关 .NET 8 WPF 透明悬浮窗：默认 **浅色磨砂**（85% 透明度，可选切深色半透或无框影院），悬停显露工具栏，支持 0–95% 背景不透明度、矢量描边与 `Ctrl+Shift+L` 鼠标穿透锁。WASAPI 环回监听默认播放设备（兼容 float32 及 PCM 16/24/32），支持点击句子回听前后 2 秒（内存留近 2 分钟）、字号缩放（16–56 px：悬停 `Ctrl+滚轮` 或窗内 `Ctrl+` / `Ctrl-`，含主键盘 `Ctrl+=` / `Ctrl+-`、小键盘 `Ctrl++` / `Ctrl+-` 与 `Ctrl+0` 复位）及复制近 3 分钟定稿。后端进程内在工作线程直接用 **sherpa-onnx** 跑本地 **SenseVoiceSmall INT8**（4 线程 CPU，`models/sherpa-onnx/sense-voice-zh-en-ja-ko-yue-2024-07-17/`），不加载 PyTorch、不占显卡租约、不写输入框。首次准备/修复：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dictation.txt
.\scripts\download-models.ps1 -Engine caption
.\scripts\build-caption-overlay.ps1
```

可直接启动 `.\.venv\Scripts\pythonw.exe -m zh_asr.live_caption`。听写、实时字幕与微信热识别会话（`zh_asr.realtime`）详规见 [docs/dictation-and-live-caption.md](docs/dictation-and-live-caption.md)。

## 重要录音与存疑质量复核云入口

`scripts\asr-professional-cloud.ps1` 是唯一云上传入口：`qwen-audio-3.1-asr-flash`（HTTPS Base64，≤120 s/段，支持说话人分离与保留方言）、`qwen-audio-3.1-asr-flash-message`（WebSocket PCM，≤30 s/段，支持热词与较长录音）；不用 Filetrans。ASR 经 PCConfig `vendor_key_copy.py` 只读本机加密 Key 副本直连，原音与声道不动。

```powershell
.\scripts\asr-professional-cloud.ps1 -Audio '<重要原录音绝对路径>' -CloudFirst -Important -Json
python scripts/cloud-review-state.py status         # 查自动云状态（public-status 为公开投影）
python scripts/cloud-review-state.py pause --reason "暂停原因"
python scripts/cloud-review-state.py resume
python scripts/cloud-review-batch.py --dry-run      # 疑难本地作业批量补跑预览
```

- `-Important` 与 `-QualityReview` 互斥；`-CloudFirst` 与 `-QualityReview` 互斥。免费期只读 `configs/models.yaml` 的 `free_until`（当前登记 `2026-12-21T00:00:00+08:00`），到期后自动不传并改走本地 `strict` + 共用耳朵原音复听。
- **单次付费授权**：仅本人明确同意本次上传及可能费用后，方可将 `-CloudUploadAuthorized` 与 `-Important` 或 `-QualityReview` 之一配合使用。详规见 [docs/cloud-transcription.md](docs/cloud-transcription.md)。

## 默认模型策略与安装

模型注册在 `configs\models.yaml`（临时覆盖设 `$env:ZH_ASR_MODEL_CONFIG`），换模边界见 [docs/architecture.md](docs/architecture.md#引擎策略)。

| 用途 | 默认引擎 | 说明 |
| --- | --- | --- |
| `strict` / `baseline` 主引擎 | `qwen3-asr-1.7b` | 中文主线（`qwen-asr==0.0.6`，`MODEL_RECEIPT.json` 校验） |
| `strict` 对照 / `quick` | `sensevoice` | 快速中文声学锚点（`funasr==1.4.14`） |
| 桌面听写 / 实时字幕 | `qwen3-asr-1.7b` / `sherpa-onnx` SenseVoiceSmall INT8 | 听写单模型 20 分钟释放；字幕 4 线程 CPU 不占显存 |
| 文件云转写与复核 | `qwen-audio-3.1-asr-flash` / `-message` | 按 `configs/models.yaml` 路由与 `free_until` 管控 |

安装（`pyproject.toml` 有意不声明重型依赖）：

```powershell
.\scripts\install-torch-cu128-direct.ps1
.\scripts\setup-core.ps1
.\scripts\download-models.ps1 -Engine sensevoice
.\scripts\setup-qwen.ps1
.\scripts\download-models.ps1 -Engine qwen3-asr-1.7b
.\scripts\download-models.ps1 -Engine qwen3-asr-1.7b -ReceiptOnly  # 已有固定缓存仅核验/生成 MODEL_RECEIPT.json，不下载不加载
```

## 当前状态

`personal-use v0.1` 维护关闭标准：
1. `scripts\doctor.ps1` 确认无代理、CUDA、模型配置和依赖状态。
2. `.\.venv\Scripts\python.exe -m unittest discover -s tests` 无未解释失败（缺可选 fixture 显式 skip）。
3. `scripts\smoke-asr-smart.ps1 -Json` 完成默认 strict smart job。
4. 公开仓库仅含源码、脚本、配置、测试与文档，不含模型权重、用户音频、转写结果或运行收据。

**公开仓库边界**：跟踪 `src\zh_asr\`、`scripts\`、`configs\`（`models.yaml`、`dictation.yaml`、`model-locks\qwen3-forced-aligner-0.6b.json`）、`tests\`、`docs\`；忽略 `.venv\`、`models\`、`outputs\`、`eval\corpus\` 与构建缓存。发布前跑 `git diff --check`、`git status --ignored=matching --short` 并按 [docs/public-release.md](docs/public-release.md) 扫描秘密。软件测试与公开短样例只验集成与故障边界，默认模型升级须同口径 holdout 证据。
