# 按需说话人归属与私有 `person:self` 声纹锚

默认转写不是声纹识别：模型输出的 `speaker` 编号只是匿名分段/聚类，不能等同「本人」。只在真实问题需要判断某句话是谁说的时，才对**已有、带起止时间的转写 JSON**做一次小投影。规则边界见 [AGENTS.md](../AGENTS.md)。

## 基础归属投影（不读原音、不启模型）

```powershell
python -m zh_asr attribute-speakers C:\private\call.raw.json `
  --context C:\private\call.speaker-context.json `
  --out C:\private\call.speaker-attribution.json
```

结果只下发逐句文本、匿名说话人、状态、角色、单句中文依据和原转写 JSON pointer，不下发声纹分数、逐项内部线索或目标 embedding。

用 `align` 补时间后，先用 `transcript-readback` 取得同版、已核对的句级 `segments`（`timestamp_granularity=sentence`）。直接传对齐结果时，若 `words` 有文字却提取不到句段，返回 `segments=[]`、`speaker_attribution_gap=true`（空稿不证明无语音）。

填写 `segment_evidence[].index` 时，可先设 `"segment_evidence": []` 试跑一次 `attribute-speakers`，按输出的 `raw_json_pointer`、原句与起止毫秒取该句在输出 `segments` 中从 0 开始的位置（空句和纯标签会被跳过，例如第一项是纯标签时原稿 `sentence_info[1]` 对应 `index=0`；勿照抄原稿下标或 `locate-audio` 段号）。

## 私有 `person:self` 声纹锚（CAM++）

在本机私有边界内仅允许保存**唯一一个**本人的 `person:self` CAM++ profile，不建通用声纹库、第二数据库、服务、队列、他人 profile 或全库重跑。单参考兼容 profile 默认存 Git 忽略的 `outputs\private`（可显式另指私有路径）；跨录音域 profile 仅接受恰好 2–3 条不同源参考，逐向量 L2 归一化求质心再归一化，持久化只保留质心、来源哈希/大小、精确片段与证据选择绑定，不保存源路径、原音或各参考向量。

只对「本人候选」有清晰、无反证依据的有限片段建锚。profile 固定为可撤销的 `inferred`，不能冒充 `confirmed`，可用更强或更新的参考显式替换。**依据参数区分**：仅单参考建锚必传 `--inference-basis`；多参考 `--references` 建锚**禁止同时传** `--inference-basis`（及其他单参考音频/区间参数），须在 manifest 顶层和每个参考项中写 `inference_basis`。

```powershell
# 单参考建锚（必传 --inference-basis）
python -m zh_asr speaker-enroll C:\private\known-self.wav `
  --start-ms 0 --end-ms 12000 --channel mix `
  --inference-basis "该片段有可回查的本人候选依据，且可由更强参考替换。" `
  --profile C:\private\person-self.voice-profile.json --device cpu

# 跨录音域 2–3 参考 manifest 建锚（禁传 --inference-basis；manifest 不入 Git，顶层及每条写 inference_basis 并绑定证据 JSON SHA-256 与 pointer）
python -m zh_asr speaker-enroll `
  --references C:\private\person-self.reference-set.json `
  --profile C:\private\person-self.voice-profile.json --replace --device cpu

# 对单个目标片段生成证据（目标向量只在内存计算并丢弃）
python -m zh_asr speaker-evidence C:\private\call.m4a `
  --start-ms 18400 --end-ms 23100 --channel mix `
  --profile C:\private\person-self.voice-profile.json `
  --out C:\private\call.18400-23100.person-self-evidence.json `
  --require-held-out --device cpu

# 只读回读指定音视频已存在的哈希绑定证据（不加载模型；默认仅查 outputs/private 下 *.voice-evidence.json 与默认 profile；自定义档案用 --profile，点名证据文件用 --evidence；本例两者都在自定义路径，故同时传入）
python -m zh_asr speaker-evidence-readback C:\private\call.m4a `
  --profile C:\private\person-self.voice-profile.json `
  --evidence C:\private\call.18400-23100.person-self-evidence.json

# 显式替换或删除唯一的 person:self profile
python -m zh_asr speaker-enroll C:\private\new-known-self.wav `
  --start-ms 0 --end-ms 12000 `
  --inference-basis "新的可回查本人候选依据；替换旧锚。" `
  --profile C:\private\person-self.voice-profile.json --replace
python -m zh_asr speaker-profile-delete `
  --profile C:\private\person-self.voice-profile.json --confirm-delete person:self
```

- `--require-held-out` 在目标原件曾参与当前 profile 时失败关闭，防止把 enrollment 片段回测成验证；未传该参数时也按源哈希标记 `enrollment_source` / `held_out_source`，归属投影会把同原件分数降为 `unknown` 声学线索，防设备/声道/底噪泄漏。
- `--channel mix` 记为 `mixed_not_channel_evidence`。`left`/`right` 仅在原始输入确为双声道时精确提取，默认单声道产物不能倒推左右声道。小米录音仅在同时满足已验证 cohort、原始右声道精确提取、源文件 SHA-256 与分段时间匹配时，才产生可撤销「本人候选」声道线索。

## 带声纹证据的归属融合与边界

`context.recording_audio.sha256` 必须绑定同一原始音频；CLI 会把转写 JSON、context、每份 voice evidence 的实际文件 SHA-256 及原始音频 SHA-256 写入顶层 `input_binding`（库调用无文件时用 canonical SHA-256）：

```json
{
  "schema": "chinese-asr.speaker-attribution-context.v2",
  "recording_kind": "mono_call",
  "recording_audio": {
    "sha256": "<原始音频 SHA-256>"
  },
  "segment_evidence": [
    {
      "index": 0,
      "dialogue_role": {
        "candidate_role": "self",
        "reason": "该句在快递员询问后回答了本人持有物的故障。"
      }
    }
  ]
}
```

```powershell
# 若档案位于自定义路径，须同传 --voice-profile，否则按默认 profile 校验会把该证据视为非现役
python -m zh_asr attribute-speakers C:\private\call.raw.json `
  --context C:\private\call.speaker-context.json `
  --voice-profile C:\private\person-self.voice-profile.json `
  --voice-evidence C:\private\call.18400-23100.person-self-evidence.json `
  --out C:\private\call.speaker-attribution.json
```

关键边界：
- `contact_role`、`dialogue_role`、`semantic_role`、`cross_recording_role` 与来源上下文都是软线索，可单独或融合形成可撤销 `inferred`。当前无独立可信 receipt adapter，即使 `source_identity` 带 `authority_ref` 也只能形成 `inferred`，不能由 caller 自报升为 `confirmed`。
- CAM++ 相似度、联系人、声道、对话角色、句义和跨录音相同声音均不能单独 `confirmed`。
- `attribute-speakers` 仅让与当前唯一 `person:self` profile 哈希一致的声纹分数参与方向判断；profile 删除或替换后，旧 evidence 自动失效并降为 `unknown` 声纹线索，其余独立依据不受影响。
- 归因器不做固定加权、合成分数或 high/medium/low 等级；单一清晰无反证线索或多项同向线索可直接形成可撤销 `inferred`。当声纹/声道与有具体理由的来源/联系人/对话/句义判断相反时，内部保留两边并在单句依据中说明后者为何暂时压过前者；只有上下文判断自身冲突或只剩无法解释的相反声学线索时，才输出 `unknown` 与 `speaker_attribution_gap=true`。
- 模型阈值固定为 `0.31`（不为样本微调）。`recording_kind=mono_call` 且目标来自 `mix`/`mixed_not_channel_evidence` 时采用更保守的 `±0.04` 风险带，其他类型用 `±0.02` 常规歧义带；落入风险带的分数记为 `unknown` 声学线索，仍可由其他具体依据作可撤销判断。
- 归属只回答「这段语音可能是谁说的」，**不证明**照片、视频、微信媒体或消息由本人发送、拥有或持有；历史转写与云端匿名聚类可能过拆或合并，不能替代 `person:self` 声纹登记。无可用时间戳时只在真实问题需要时先补单条录音时间，不批量把历史录音转成「本人事件」。
