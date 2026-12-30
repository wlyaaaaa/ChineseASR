# 桌面听写、实时字幕与热识别会话

本分册收录 Windows 桌面语音输入（`Win+H` / `Ctrl+Win+H`）、电脑声音实时字幕（`Shift+Win+H`）及所选 WAV 热识别会话（`zh_asr.realtime`）的完整交互、配置与排障说明。项目底线与验收口径见 [AGENTS.md](../AGENTS.md)，命令速查见 [README.md](../README.md#winh--ctrlwinh-语音输入)。

## Win+H / Ctrl+Win+H 桌面语音输入

### 界面、快捷键与多屏定位

- 主界面是 **200×75 实际像素**的白绿小胶囊：麦克风控制录音，旁边小箭头展开设备菜单，× 收起。先点输入框，再按 **Win+H** 或 **Ctrl+Win+H** 显示小窗并录音，再按则隐藏并暂停。长按只切换一次，先松 Win 也不会把连发的 `H` 输入前台。
- 按显示器优先级只显示一个小窗：VDD 接入时优先 VDD，断开后回退主屏；屏幕接回或分辨率变化后自动更新位置，保留手动拖动位置。`configs/dictation.yaml` 的 `panel_monitor_ids` 用硬件型号 ID 选择目标屏，未接入的目标不显示；设为 `null` 则仅跟随 Windows 当前主屏。
- **麦克风按钮**单击录音、再单击暂停，不改变窗口显示；拖动空白处可移动小窗。点**小箭头**或右键麦克风可选择、刷新设备或复制最近文字。录音中复制文字或从托盘释放、恢复快捷键时，麦克风继续录音，图标和提示也保持录音状态。DJI（`DJI Mic Mini`）是默认选择，设备和长说明不占主界面；悬停看状态，错误以状态小点和提示保留。
- 设备菜单使用随 Windows DPI 缩放的字号，外框尺寸固定。插入新设备后点「刷新麦克风」列出；所选设备在下次录音时重新枚举，不会自行切换。
- **×** 隐藏并暂停，尾句继续完成，后台仍待命。托盘「退出」或脚本 `Stop` 一并退出监听程序和模型；文字不自动按回车发送。
- 听写时按 **Esc**，先关前台的「我的快捷键」速查卡；没有前台速查卡时，鼠标指着局部实时小窗就只关小窗，两种情况下听写都继续，长按只处理一次。两处都没命中时，按 **Esc** 取消尚未输入的部分，已输入文字保留；也可随时从托盘选「取消本次听写」。

### 按需加载、权重指纹与有界恢复

- 听写使用现有 **Qwen3-ASR-1.7B**，不做双模型复核或自动润色。登录时只启动托盘监听，不打开麦克风、不加载或预热模型。首次开始录音才启动独立模型进程，直接识别第一段语音。加载期间状态点变黄，悬停可见「正在录音 · 正在准备模型」，点击状态点看详情。
- 暂停或收起后，处理完尾句即把权重移回内存并归还 LocalGpuBroker 显卡租约。默认 20 分钟内再录音复用模型，每段结束后重新计时；到期后模型进程退出，释放内存与剩余显存，托盘继续监听。可在 `configs/dictation.yaml` 设置 `idle_unload_seconds`（正数，默认 `1200` 秒）。
- 每次冷启动核对版本、清单和小文件。权重首次通过 SHA-256 校验后，在 `outputs/dictation/*.safetensors.verified` 保存由 Windows 当前账户保护的指纹，每个分片只留最新一份。文件身份、大小、修改或变更时间、预期摘要、模型配置有变，或指纹不可用时重新校验对应权重；删除指纹仅使下次冷启动重校验。文件转写和微信实时会话的校验方式不变。
- 加载、激活、推理和停放均有有界等待。模型进程失去响应时只清理该进程，尚未返回界面的片段最多重试一次。真正的 GPU 排队、模型准备和麦克风故障分别显示，不用长期「模型准备中」掩盖不同故障。
- 绿色麦克风表示已开始采音。模型首次加载和自动重试与录音并行，声音先留在内存，模型就绪后识别。当前在约 `600 ms` 语音停顿、最长 `20 秒` 或手动暂停时提交整段结果，尚无逐字流式输出。轻量 WebRTC VAD 过滤无有效语音的输入，保留句内音频和前后缓冲；检测未通过或识别为空时不输入文字。默认术语提示（`hotwords`）留空，避免不清晰音频触发提示词复读。

### 管理脚本、输入配置与本机维护注意

```powershell
.\scripts\dictation.ps1 -Mode Install                     # 安装听写依赖、登录自启并立即启动（默认不建开始菜单快捷方式）
.\scripts\dictation.ps1 -Mode Install -CreateShortcut     # 按需额外创建快捷方式
.\scripts\dictation.ps1 -Mode Status                      # 查状态：installed 看任务是否已装，running 看当前会话进程
.\scripts\dictation.ps1 -Mode Stop                        # 退出监听与模型进程
Start-ScheduledTask -TaskName 'ChineseASR Dictation' -TaskPath '\' # 任务已装、进程已退时只恢复后台托盘
.\scripts\dictation.ps1 -Mode Start                       # 等同按一次 Win+H，切换小窗和录音
.\scripts\dictation.ps1 -Mode Restart                     # 重启听写进程后触发录音
.\scripts\dictation.ps1 -Mode Uninstall                   # 移除登录自启，保留项目和模型
```

- 后台维护只需恢复托盘时，启动已安装的计划任务后用 `-Mode Status` 核对。AI 后台桌面与本人桌面分属不同会话，在后台桌面看到 `running=false` 不能说明本人桌面的听写已退出。
- 运行时接管 `Win+H` / `Ctrl+Win+H`，支持本机键盘与远控按键；退出或托盘暂停快捷键后恢复系统行为。键盘监听与界面处理分开，麦克风初始化时仍能接收按键。
- 麦克风与技术词拼写在 `configs/dictation.yaml` 配置；`input_device: null` 跟随 Windows 默认麦克风。指定设备未连接时会提示连接，不切换到其他麦克风；接回后点小窗麦克风重试，换麦点小箭头。输入位置跟随与临时无法输入的处理见 [质量与维护：Desktop dictation reliability](quality-and-model-maintenance.md#desktop-dictation-reliability)。管理员窗口可能拒绝普通权限输入，需手动复制。
- 录音和识别正文不保存为历史文件；`outputs/dictation/runtime.log` 只记运行错误、耗时和字数（含逐段送入状态与首句分阶段耗时）。麦克风选择保存在 `outputs/dictation/preferences.json`，不修改 Windows 默认设备。公开短音频只验集成与速度，实际体验以本人试用为准。

## 电脑播放声音的实时字幕

- **开关**：听写托盘运行时按 **Shift+Win+H** 打开或关闭实时字幕悬浮窗，或右键托盘选 **实时字幕**，或点 × 关闭。**Win+H** 和 **Ctrl+Win+H** 仍只控制麦克风听写；托盘临时释放这两组键时，字幕快捷键仍可用。
- **界面与主题（.NET 8 WPF + WPF-UI + StrokeDecorator）**：真像素透明置顶悬浮窗（适配 `SakiRinn/LiveCaptions-Translator` 的 `OverlayWindow` 与 `StrokeDecorator`），默认隐藏顶栏、鼠标悬停或打开外观浮层时平滑显露工具栏。内置三套一键主题：默认 **浅色磨砂**（85% 透明度暖白纸面），可选切 **深色半透**（72% 深色玻璃）或 **无框影院**（0% 纯透明背景 + 清晰矢量描边）；背景不透明度支持 **0%–95%** 连续滑块与步进调节（文字始终保持 100% 清晰），矢量描边在所有主题均可独立开关；唯一强调色为正绿 `#00A650`。
- **点句回听**：鼠标移到可回听字幕（120 秒内）变为手形，单击播放该句及前后各 2 秒（开头或结尾不足只播已采集部分），正绿浅底标出正在播放的句子并在右侧显示内联 **停止回听 0:xx** 胶囊。再点该句或胶囊停止，点另一句直接切换，播完自动恢复。
- **回听缓冲**：仅在内存保留最近约 2 分钟（`120 秒`）的电脑声音。暂停字幕或关闭悬浮窗立即停止回听并清空原声，继续后只能回听新采集内容。回听期间及结束后约 `0.3 秒` 暂停采集，避免回放被转成字幕（期间电脑播放的其他新内容也不转写）。
- **窗口、字号与鼠标穿透**：启动时加 `WS_EX_NOACTIVATE` 不抢前台视频/游戏/编辑器焦点，默认主屏工作区底部居中置顶，支持八向边缘/四角缩放与拖拽移动；滚轮上翻可停在原处，滚回底部继续跟随。点击锁形按钮进入鼠标穿透（`WS_EX_TRANSPARENT`），弹出短暂提示并注册全局 **Ctrl+Shift+L** 解锁（快捷键被占用时拒绝锁定，避免卡死）。位置、尺寸、主题、不透明度、描边、置顶和字号保存在 `outputs/dictation/caption.json`（v3，自动迁移旧版 v1/v2 并在外接屏拔出时回落主屏）。字号缩放范围 **16–56 px**：悬停用 **Ctrl+滚轮** 或顶栏 **A− / A+**，窗内用 `Ctrl+` / `Ctrl-`（主键盘 `Ctrl+=` / `Ctrl+-`、小键盘 `Ctrl++` / `Ctrl+-`、`Ctrl+0` 复位；中文输入法激活态同样生效）。
- **采集与识别栈（sherpa-onnx CPU 进程内工作线程）**：通过 Windows 原生 WASAPI 环回跟随默认播放设备（兼容 IEEE float32 及 PCM 16/24/32 位混音格式，兼容已有 STA COM 模式，系统静音时提示「系统已静音」），只听电脑混合声音，无需虚拟声卡。说话时约每 `0.4 秒`（20 帧）刷新草稿，停顿约 `0.35 秒` 或一段达约 `3.5 秒` 定稿；模型加载期间照常采集，落后超过 `2.5 秒` 的待识别片段跳过。字幕不写入输入框，仅定稿支持回听或通过 **复制近 3 分钟** 写入剪贴板（按采集片段结束时间取近 `180 秒` 正文）。
- **进程边界**：`zh_asr.live_caption` 独立进程持有 `CaptionSwitch` 与 WASAPI/ASR 会话，在专用工作线程直接运行 **sherpa-onnx** 本地 **SenseVoiceSmall INT8**（4 线程 CPU，不额外 spawn 第三进程，不加载 PyTorch，不申请显卡租约），通过标准输入/输出 UTF-8 JSONL 驱动 `overlay/bin/ChineseASR.CaptionOverlay.exe`。自动识别语言、不翻译、中文转简体；音频与文字仅在内存处理，关窗退出。
- **首次准备或修复**：
  ```powershell
  .\.venv\Scripts\python.exe -m pip install -r requirements-dictation.txt
  .\scripts\download-models.ps1 -Engine caption
  .\scripts\build-caption-overlay.ps1
  ```
  模型脚本校验 `models/sherpa-onnx/sense-voice-zh-en-ja-ko-yue-2024-07-17/` 下的 `model.int8.onnx` 和 `tokens.txt` SHA-256；构建脚本生成框架依赖的 .NET 8 悬浮窗 `overlay/bin/ChineseASR.CaptionOverlay.exe`。准备好后可从托盘打开，或直接运行 `.\.venv\Scripts\pythonw.exe -m zh_asr.live_caption`。

## 所选 WAV 的热识别会话（`zh_asr.realtime`）

- 入口：`python -m zh_asr.realtime`，通过标准输入/输出 JSONL 连续处理所选 WAV，不开端口、不写录音或文字日志。
- **生命周期**：启动先冷加载一次、GPU 预热并回 CPU/RAM；收到 `event=ready` 后才接消息，回执含 `coldLoad`、`warmup`、`park` 耗时和实际 `workerPID`。
- **请求协议**：逐行发送 `{"action":"transcribe","path":"E:/selected.wav","request_id":"opaque","budget_seconds":10}`。同一 worker 按听写配置的 `max_chunk_sec` 连续覆盖最多 60 秒全文；源文件只读，结果绑定 SHA-256、时长、每段起止与真实耗时。
- **租约停放与错误边界**：结果一出即返回，连续 `3 秒`（`IDLE_PARK_SECONDS`）无新请求才把模型放回 CPU/RAM 并释放 GPU 租约，使连续多条语音无需来回搬模型；放回失败清理 worker，下一条返回 `not_ready`。请求共享最多 10 秒预算，失败或超时不返回成功；`partial`/`empty` 不表示无语音或已完整理解。`status` 核验模型已准备且 child 存活；未就绪不自动重载，仅显式 `prepare` 或重启才能准备。`close` 或 stdin EOF 清理 worker。此入口不接答案、热词或润色；独立 worktree 应复用原项目 `models` 目录联接，不复制权重。
