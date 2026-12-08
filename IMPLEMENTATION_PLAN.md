# Implementation Plan: `LLM_Client` — Standalone Zero-Dependency LLM Calling & Failover Engine (v1.2.0)

> **Spec 状态**: `CODE_REVIEW`（`v1.2.0` 绝对截止时间读取 P0 热修 + 最小原子化收口已在 `feat/v1.2-deadline-atomic` 实现并自测通过，待 Architect 复核）
> **版本与 Schema**: 模块导出 `__version__ = "1.2.0"`；配置 `"schema_version": 1`（零破坏性变更）
> **仓库与分支**: `/Volumes/OSX ExtNVME/code_projects/Alice-muse-antigravity/LLM_Client`，基线 `main`（`v1.1.0`），目标分支 `feat/v1.2-deadline-atomic`
> **设计定位**: **1 份纯标准库、线程安全的 `llm_client.py` + 多套外部业务 `config.json` + 共享 `providers.json`**，作为全机器所有业务脚本（`nex-next`、QDII、字幕翻译、导读、Horizon 等）的最上游调用模块，坚持**第一性原则、奥卡姆剃刀原则、最小原子化原则**：快速、稳定、无冗余复杂度。

---

## 1. 第一性原则与架构红线（不可妥协）

1. **零依赖、零常驻进程、零后台线程**：`llm_client.py` 严格仅使用 Python 标准库（`dataclasses`, `json`, `os`, `re`, `socket`, `threading`, `time`, `urllib.*`, `pathlib`, `typing`），不引入第三方包、异步框架、连接池或后台 watchdog 线程。
2. **单一规范形态与代码零写死**：仅保留 `secret_names` 数组、`params` 对象、`roles` 有序数组、`bearer` 鉴权；可执行代码中零模型名、零厂商名、零真实 URL、零网关名、零 `max_tokens` 默认值。
3. **配置不可变与临时试新机制**：长期配置只改磁盘文件；试新 Key 用 `os.environ`（最高优先）；试新厂商/模型用 `LLMClient(config, providers=..., roles=...)` 内存覆盖，试完即弃不落盘。
4. **明确 Non-Goals（v1.2.0 仍不做）**：
   - 不改任何对外函数签名、配置 Schema（保持 `schema_version: 1`）或错误分类矩阵；
   - 不支持流式输出（`stream=True` / SSE）；
   - 不支持 Tool Calling（`tools` / `tool_choice` 传入即报错：构造期 `ConfigError`，调用期 `ValueError`）；
   - 不支持 `surrogate` 鉴权；不修改 `nex-next` 等任何下游业务代码。

---

## 2. v1.2.0 核心改动规格

### 2.1 [P0 Bug Fix] 绝对截止时间有界读取 `_read_bounded`
- **根因**：`urllib` 的 `timeout` 仅是单次 socket 空闲超时（inactivity timeout）。`_send_with_retry` 中无界 `resp.read()` 在上游（如 OpenRouter 排队）每隔几秒发送 1-byte 心跳时会不断重置 socket 超时，导致同时击穿 `timeout_s` 和 `max_wall_s`（实测挂死 >950s）。
- **原子函数契约**：抽出纯辅助函数 `_read_bounded(resp, attempt_deadline: float, wall_deadline: float | None, max_bytes: int = 16 * 1024 * 1024) -> bytes`：
  1. `attempt_deadline = min(t0 + cur_timeout, wall_deadline)`（无 `wall_deadline` 时为 `t0 + cur_timeout`）。
  2. 循环执行分块读取 `chunk = resp.read(4096)` 直至 `not chunk`。
  3. **每轮读取前**：
     - 计算 `rem = attempt_deadline - time.monotonic()`；
     - 若 `rem <= 0`：立即 `resp.close()`；若 `wall_deadline is not None and time.monotonic() >= wall_deadline` 抛 **`WallTimeout`**，否则抛 **`TimeoutError`**；
     - 若可获取底层 raw socket（经安全的 `getattr` 链，mock 响应对象无底层 socket 时静默降级为纯 monotonic 截止检查），执行 `sock.settimeout(rem)`，确保单次阻塞 `recv` 绝不越过 `attempt_deadline`。
  4. **响应体上限保护**：累计字节超过 `max_bytes`（默认 `16 MiB`）时立即 `resp.close()` 并抛 `ProviderDown("Response body exceeded max_bytes")`（不重试、换下一槽位）。
- **关键超时分流红线**：
  - `WallTimeout` **必须直接穿透上抛终止整单**，严禁被 `except (TimeoutError, socket.timeout, urllib.error.URLError)` 误捕后进入 `sleep(2)` 重试或换槽。
  - 仅触及单次 `timeout_s`（未触及 `wall_deadline`）时抛 `TimeoutError`，复用既有 transient 重试（`retry_on_transient=True` 且剩余墙钟 `> 2.0s` 时短重试 1 次）与换槽逻辑。
- **`HTTPError` 错误体有界读取**：
  - 将 `e.read()` 改为 `e.read(512)`（若可拿到 `e.fp` 底层 socket，同步收紧超时至剩余时间，上限 `2.0s`），彻底杜绝异常响应体慢速挂死或爆内存。

### 2.2 最小原子化结构收口（奥卡姆剃刀）
在不改变任何公开 API 与行为契约的前提下，消除 `_send_with_retry` 职责过载与热路径重复构建：
1. **拆出 `_read_bounded(...)`**：仅负责网络流有界读取与绝对截止时间控制。
2. **拆出 `_parse_chat_response(raw_bytes: bytes) -> tuple[str, str | None, dict[str, int] | None]`**：纯函数，负责 UTF-8 解码、JSON 解析、`choices` / `message` 校验、`content_filter` / `refusal` 判定、空内容判定与 `_parse_usage`；按既有语义抛 `ProviderDown` / `ContentFilteredError` / `EmptyResponseError`（由调用方补齐 `AttemptRecord` 与 `attempts`）。
3. **模块级复用 `_OPENER`**：将 `urllib.request.build_opener(_NoRedirect())` 提升为模块级只读常量 `_OPENER`，避免每次 `call()` 重复构造。

### 2.3 版本与文档同步
- `llm_client.py`：`__version__ = "1.2.0"`。
- 同步更新 `CHANGELOG.md`（新增 `[1.2.0]` 章节）、`HANDOFF.md`（勾选并更新版本与当前状态）、`INTEGRATION.md` 与 `README.md`（补充绝对截止时间读取与 `max_bytes` 保护说明）。

---

## 3. 既有契约基线（自 v1.1.0 完整保留，不得回归）

- **配置合并与路径解析**：`providers_file` < `config["providers"]` < 构造参数 `providers=`；相对 `providers_file` 按 `config_path.parent` 解析，`dict` 配置含相对路径抛 `ConfigError`。
- **严格参数校验**：`timeout_s` / `defaults.call_timeout_s` 严格 `int`（非 `bool`）且 `1 <= v <= 180`（超界抛 `ConfigError`，不静默 clamp）；`base_url` 仅 `.strip()` 不拼接；`headers` 仅非空字符串键值且不覆盖 `Authorization`；`auth_mode` 仅 `"bearer"`。
- **密钥与 Round-Robin**：`load_secrets` 精确匹配 `secret_names`，优先级 `os.environ` > 显式 `path` > `$LLM_SECRETS_FILE` > `$NEX_SECRETS_FILE` > `~/.config/alice/secrets.md`；`LLMClient` 按 `provider` 锁内维护 `_rr_cursors` 轮转起始 Key，保留原始 0-based `key_index`。
- **错误矩阵与计费安全网**：
  - `400`/`422` → `BadRequestError`（立即中止）；
  - `401`/`402`/`429` → 立即换 Key（不重复计 `calls`/`paid_calls`），全挂换槽；
  - `408`/`5xx`/网络/单次超时 → `retry_on_transient=True` 时短重试 1 次（2s 计入墙钟）后换槽；
  - `403`/`404`/未列 `4xx` / 非 JSON / `ContentFilteredError` / `EmptyResponseError` → 直接换槽；
  - `max_paid_calls` Fail-Closed；`max_wall_s` 为 client 生命周期总预算；`emit()` 异常隔离。
- **数据结构**：不可变 `AttemptRecord`（含 `role`）、`CallResult`（含 `role` 与归一化 `usage`）、`SlotHandle`。

---

## 4. 离线验收标准（`python3 -m unittest discover -s tests -v`）

原有 **20/20** 离线单测全部零回归，并新增覆盖以下场景的离线单元测试（零网络、零真实 Key、总耗时 `< 2s`）：
1. **慢心跳击穿 `timeout_s` 防护**：mock 响应对象每轮 `read(4096)` 返回 `b" "` 并推进时钟（或短延迟），验证在 `timeout_s` 到期时立即 `close()` 并按 `TimeoutError` → `ProviderDown` 触发重试/换槽，而非无限挂起。
2. **慢心跳触及 `max_wall_s` 直接中止**：mock 慢心跳响应在 `wall_deadline` 到期时立即 `close()` 并直接抛出 **`WallTimeout`**（不触发 transient 重试、不换下一槽位）。
3. **`HTTPError` 有界读取**：mock 超长错误体（如 4096 字节），验证只调用 `read(512)`，不无界读取完整错误体。
4. **超大响应体保护**：mock 响应体超过 `max_bytes`，验证立即 `close()` 并按 `ProviderDown` 换槽。
5. **纯函数原子行为**：验证 `_parse_chat_response` 对非法 JSON、`choices: []`、`content_filter`、`refusal`、空内容及正常 `usage` 归一化的独立行为无回归。
