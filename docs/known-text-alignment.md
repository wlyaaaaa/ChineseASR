# 已知文案与音频对齐

用于视频等调用方已经拥有音频与审阅文案，只需要逐词时间位置的场景。它复用本项目对齐器、音频前处理、原有 GPU 租约与可终止 worker，不启动双模型识别、听写服务或新常驻程序，不重新生成音频。

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m zh_asr alignment-info
.\.venv\Scripts\python.exe -X utf8 -B -m zh_asr align C:\Input\voice.mp3 --text-file C:\Input\voice.txt --output C:\Output\aligned.json --timeout-sec 300
```

`alignment-info` 只读配置和路径，不加载模型。当前模型和版本由 configs/models.yaml 和模型锁管理。`align` 默认使用 cuda:0，需要普通登录用户环境及既有 Broker。显式选择 `--device cpu` 时同样有子进程超时与回收，Windows 下只读映射已校验的模型权重，减少加载时的内存占用。

已有云稿只有分块时间时，先用 `transcript-readback` 核对原音哈希和 `artifact.raw_artifact_role=cloud_result`。将返回的 `segments` 按顺序直接拼接各段的 `text`，不加分隔符，去掉首尾空白，写到临时 UTF-8 文案。用上面的 `align` 命令加 `--device cpu`，输出设为同一云稿 `artifact.raw_json.path` 旁的 `*.result.alignment.json`，例如 PowerShell 的 `[IO.Path]::ChangeExtension($raw, 'alignment.json')`。完成后清掉临时文案，保留对齐结果。

再按原音哈希回读。原音、全文、字词覆盖和时间范围均匹配时，返回按原稿标点分句的时间，`artifact.alignment` 指向本地时间文件。最后一帧按实际音长截断。缺少或无法核对的结果仍返回云分块，不覆盖云稿。

输入是单个音频与 UTF-8 文案文件。先在临时目录转换 PCM，再核验模型、对齐结果的覆盖和时间范围，最后重新读取原音频/文案哈希，完整成功才原子替换输出。取消、超时、缺模型、输入变化和覆盖不完整都不覆盖上一份成功结果。调用方不应把输出路径设为任一原件。

结果 `zh_asr.alignment-entry.v1` 包含原音频 hash、文案 hash、逐词 `word/start/end`（秒）、实际模型身份和覆盖；`lexical_truth_verified=false` 始终保留。**强制对齐只找到所给文字在声音中的位置，不证明声音确实逐字正确**。重要内容需另行识别/听审。

单场时长不能超过模型配置的 max_audio_sec（当前 300 秒）；超长时明确报错，应按已审阅分镜切分，不按字符比例猜测音频位置。模型下载、升级与安装仍走现有 model_lifecycle 流程，本入口不会隐式下载。
