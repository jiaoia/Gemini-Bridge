# Gemini Bridge 1.0.0-alpha.10

## 8791 T2 高峰版

本仓库保留 T2 高峰版的源码。首次安装建议复制 `config.peak.example.json` 为 `config.local.json`；已有部署请先备份旧目录及本地配置，按需合并 limits 和 performance，再更新源码并重启。公开仓库不包含个人部署状态、凭据或本地代理配置。

- 同时生成 2 路，最多另排 3 路、等待 8 秒。若上游频繁限流，先将 max_concurrent_generation 降为 1。
- 连接复用窗口 45 秒。请求体直接使用紧凑 UTF-8，要求上游免压缩返回 SSE，减少压缩缓冲的可能。
- 等响应头 30 秒，首段总预算 50 秒，出字后心跳间隔 5 秒，正文无进展上限 90 秒，总预算 240 秒。客户端和代理若更早超时仍会断开。
- auto_retry_503 和 retry_transient 均为 1，共享一次重试。后者覆盖连接错误、读取中断、提前 EOF、HTTP 502/504，旧配置省略时关闭。遵守 Retry-After，否则随机等待 0.35–1 秒。重发可能增加上游计费。429 和本地超时不重发。出字后中断保留已发内容，报告流内错误。
- 原包未附 tools/summarize_trial.py，相关离线统计测试无法运行。

独立开发的最小反代：接收酒馆的 OpenAI Chat Completions 请求，转换为 Gemini 原生流式请求，再把 Gemini SSE 转回 OpenAI SSE。**没有继承旧反代源码、配置、进程、看门狗、缓存或日志。**

## 范围

实现内容：

- 认证的 `POST /v1/chat/completions`，仅流式文本（第一条走真流式，不在反代里拼整篇）。
- `GET /v1/models`（模型列表只来自本地配置，不触发生成）。
- `GET /health`（只报告本地状态、版本、执行位/队列状态、配置模型）。
- 执行位 1 条、等待 1 条、等待上限默认 3 秒；队满返回 `429` 和本机错误码 `local_busy`。
- 请求校验、Gemini native 映射、SSE 分包解析、单一写入、取消清理、超时、可选的首字前重试、脱敏 JSONL 指标。
- alpha.7 起增加只读诊断：进程生命周期/run_id、HTTP 与流内错误来源、原生 finish/prompt block、正文写出阶段。诊断不改变正文、顺序、终止、重试或超时。
- alpha.8 增加两个独立测试开关：`performance.keepalive_seconds`（可选连接复用期，默认沿用 aiohttp）和 `roleplay.immersive`（可选专用剧情沉浸提示，默认关闭）。另增连接创建/复用追踪与纯正文计数；不增加其他内容干预模块。
- alpha.9 是未部署候选：A 项只补等头预算/请求上下文/实际下游状态等观测与离线统计（`limits.connect_header_timeout_seconds` 默认仍为 12 秒）；B 项在 `roleplay.immersive` 下增加可选 `roleplay.length_strategy`（`legacy` / `beats_v1`），省略时为 Alpha.8 的 `legacy`。不改超时算法、模型、采样、上限、重试、实时正文或原始请求。
- alpha.10 是未部署候选：新增 `roleplay.length_strategy=user_tail_v1`（只在最后一条有效 user 后追加固定末轮提示）、`roleplay.output_budget_tokens=8000`（仅该模式生效的有限预算覆盖）和 `roleplay.history_cleanup=dedupe_v1`（仅清理连续 assistant 的重复完整状态尾块）。不加历史锚点、续写、辅助模型或新内容干预。
- 停止接收后释放执行位；取消在上游等待、退避或流中都会清理上游连接和下游响应。

明确不做：

- 不注入 IVE 或其他内容干预模块；仅按显式开关在 system 末尾追加一枚角色扮演长度策略提示，关闭时不追加。不修改正文，不补代码框/状态栏/阶段存档。
- 不裁剪历史，不自动续写，不跨模型，不轮换密钥，不发后台模型请求。
- 不猜测酒馆的辅助请求；每条入站请求独立处理，不按文本去重。
- 不支持非流式、tool/function、多模态输入、普通消息 `name`、历史中间的 system 消息；仅前置 system 的 `example_user` / `example_assistant` 按决议转换为示例标签，其他 name 返回明确的 4xx。
- 不启动守护服务，不修改旧 RC2（8790）。

## 环境与部署

环境要求：Python 3.12 或更高版本。默认服务仅监听本地回环地址 127.0.0.1:8791，上游代理可按需配置。

安装：

```bash
cd Gemini-Bridge
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
mkdir -p secrets logs
cp config.peak.example.json config.local.json
```

凭据由用户在本机放进 `secrets/`（不随源码包交付）：

- `secrets/local-token`：本机访问令牌。酒馆渠道的 API Key 填同一个值。
- `secrets/gemini-key`：Gemini API Key。

`config.example.json` 是基线样例，`config.peak.example.json` 是 T2 高峰参数样例；两者均不含凭据，默认不使用代理。复制为 `config.local.json` 后按需修改 `upstream.proxy_url` 和模型列表。请勿提交该文件或 `secrets/`。

启动/停止：

```bash
scripts/start.sh [config.json]   # 启动；自动检查 PID、/health、版本和实例身份
scripts/status.sh [config.json]  # 查看 PID 与 /health，自动清理 stale PID
scripts/stop.sh [config.json]    # 校验实例身份后发送停止请求
scripts/run.sh [config.json]     # 前台运行，便于调试；不记录 health_ok
scripts/immersive.sh on|off|status [config.json]  # 只切换 roleplay.immersive
```

运行诊断文件（默认在 `logs/`）：`bridge.jsonl` 为脱敏指标；`lifecycle.jsonl` 为限量轮转的进程事件；`lifecycle-state.json` 为当前/最近运行的原子标记。`run_id` 同时出现在健康检查、指标和生命周期记录中。生命周期文件不可写时只打印一次 `lifecycle diagnostics unavailable`，服务继续运行。

离线高低峰统计工具未包含在当前源码包中。

Alpha.8 可选开关（默认配置不改时为 Alpha.7 行为）：

```json
{
  "performance": {"keepalive_seconds": 120},
  "roleplay": {"immersive": false}
}
```

- `performance.keepalive_seconds` 省略或 null 沿用 aiohttp 默认；正整数（测试值 120）才覆盖；0 不是恢复默认。
- `roleplay.immersive` 只接受布尔值；`scripts/immersive.sh status|on|off [config]` 只改这一项，校验后原子写入并保留文件权限，不显示配置全文。
- 切换需要重启 8791；必须等当前请求空闲（`active_generations=0`）再 `scripts/stop.sh` / `scripts/start.sh`，不要中断在途请求。
- 该实例若承载普通接口、辅助任务或混用渠道，保持 `roleplay.immersive=false`。当前 8791 运行 Alpha.9 `beats_v1` 测试配置（20 秒等头、默认连接复用）；Alpha.10 只交离线候选包，尚未切换。

Alpha.9 候选开关（不自动切换手机运行版本）：

```json
{
  "limits": {"connect_header_timeout_seconds": 12},
  "performance": {"keepalive_seconds": null},
  "roleplay": {"immersive": true, "length_strategy": "beats_v1"}
}
```

- A 项只测试等头预算：A0 为 `limits.connect_header_timeout_seconds=12`，A1 为 20；其余限制、并发、队列、心跳、重试和空闲/总预算不动；默认仍为 12 秒。
- B 项：`roleplay.immersive=false` 时 `length_mode=off`；开启且省略 `length_strategy` 时为 `legacy`（Alpha.8 原文）；显式 `legacy` 或 `beats_v1` 二选一，绝不叠加。`beats_v1` 原文与测试见 `docs/alpha9-implementation-report.md`。
- 切换 Alpha.9 前先对照源码和 `/health`、等待 `active_generations=0` 与 `queued_requests=0`；回退顺序为关闭沉浸、恢复 12 秒、恢复默认连接复用期，旧程序启动前恢复旧版配置并去掉其不认识的新字段。当前 8791 不执行这些切换。

Alpha.10 候选配置（不自动切换手机运行版本）：

```json
{
  "roleplay": {
    "immersive": true,
    "length_strategy": "user_tail_v1",
    "output_budget_tokens": 8000,
    "history_cleanup": "dedupe_v1"
  }
}
```

- 仅 `immersive=true` 且 `user_tail_v1` 时，末轮提示、8000 预算和历史去重才生效；关闭 immersive 时上游请求与旧关闭模式等价。
- `output_budget_tokens` 缺省或 `null` 透传，只接受整数 8000；4000/8000/缺省覆盖到 8000，其他明确上限保留并标记未覆盖。
- `history_cleanup` 缺省或 `off` 不清洗；`dedupe_v1` 只清理较早 assistant 的逐字符相同完整状态尾块，保护最后两条，遇到未知/半截/存档边界跳过。
- 配置与回退见 `docs/alpha10-config-examples.md`；合成对照见 `docs/alpha10-synthetic-before-after.md`。

酒馆渠道（独立测试渠道）：

- Base URL：`http://127.0.0.1:8791/v1`
- API Key：`secrets/local-token` 的内容
- Model：`gemini-3.5-flash-lite`（必须在 `upstream.models` 中；不会改写模型名）
- 请求必须 `stream: true`。当前卡片/预设不要发送 tool/function；不要选非流式。

服务不会自动切换旧渠道；旧 RC2 仍在 8790，用户自行决定何时切换。

## Gemini 上游映射

请求：

- 前置 system 消息合并进 `systemInstruction`；其余 `user` → `user`，`assistant` → `model`。
- 连续同角色消息以两个换行合并，保持文本顺序。
- 支持 `temperature`、`top_p`、`top_k`、`max_tokens`/`max_completion_tokens`（二者不得同时出现）、`presence_penalty`、`frequency_penalty`、`stop`、`seed`。
- URL：`{base_url}/{api_version}/models/{model}:streamGenerateContent?alt=sse`。
- 上游认证：仅使用显式配置的 API key 作为 `x-goog-api-key`，不日志输出。

响应：

- 只转发可见 text part；`thought`、`thoughtSignature`、usage、modelVersion 等内部字段不进入正文。
- `STOP` → `stop`；`MAX_TOKENS` → `length`；安全/拦截类 finishReason → `content_filter`；显式但未映射的 finishReason → `other`；工具/代码/媒体 response part → 错误。
- 只有一个结束原因和一个 `[DONE]`。上游无终止就 EOF 时，已出字则保留已交付内容并发一次流内 error（不发假 stop/[DONE]）；未出字则返回 502。
- 下游在首个有效正文或明确终止前不提交 SSE 响应头；因此首段前的上游 5xx/超时可以返回真实 HTTP 状态。

## 超时与重试

以下为原示例配置。高峰版的运行参数以文首说明和 `config.peak.example.json` 为准。

| 项 | 默认 |
|---|---|
| 获取连接和响应头（单次） | 12 s |
| 首段正文预算（入站起，含排队、连接、等待、重试） | 35 s |
| 正文无进展超时（心跳/注释不算进度） | 60 s |
| 整轮上限 | 240 s |
| 自动重试 | 0 次；可配置为最多 1 次，且只在没有出字、明确 503 时 |
| 队列等待 | 最多 3 s，仅 1 个等待位 |

503 重试遵守有效 `Retry-After`（秒数或 HTTP-date）；没有有效提示时等待配置的 1–3 秒随机值。剩余预算不够就返回原 503。429、401/403、400 不重试；超时 POST 不重放；任何已出字后的失败都不重连、不续写、不切模型。

## 指标与日志

- 每个请求一条 `event=request` 摘要；每次上游尝试一条 `event=attempt`。
- 字段只包含：rid、model、attempt、各项毫秒计时、上游状态码、字符数、结束原因、outcome、错误码、取消来源、attempts、committed、empty 等。
- 不记录密钥、完整 URL、请求/响应正文、角色卡、请求头、原始错误页或异常原文。
- 日志轮转：`logging.file`、`max_bytes`、`backup_count`。

## 自测

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q --ignore=tests/test_summarize_trial.py
```

原始源码包不包含 `tools/summarize_trial.py` 及历史诊断报告，因此离线汇总统计相关测试保留但需暂时跳过。此公开整理版未重新运行完整测试。

## 当前限制

1. 真实 Gemini 直连与 V5.1 酒馆试玩已做，但高峰/低峰和不同内容类别的对照实验未做；alpha.7 的自然试玩全在晚间高峰，低峰未测；alpha.8 晚间高峰 A/B/C 自然试玩已完成（低峰未测）；B 120 秒 keepalive 与沉浸模式均未保留；Alpha.9 B 组已在 8791 收口（20 秒等头、beats_v1）。Alpha.10 只交离线测试包，尚未切换或做真机 T0–T3。真实凭据只保存在项目 `secrets/`，不进入日志或交付包。
2. 酒馆 → mock 上游已实测；酒馆 → 新反代 → 真实 Gemini 已通过简单文本、直连探针形态、酒馆探针实机，以及 V5.1 副本三轮。
3. 首版只有流式纯文本路径。酒馆若发送非流式、tools、普通消息 name、非法示例 name 或历史中间 system，会明确拒绝；本次只放行了两种前置 system 示例 marker。
4. 写出阶段是“桥接成功写到下游”的外观进度，不代表手机已渲染；阶段识别不证明状态栏完整，也不能单独证明 503 的原因。
