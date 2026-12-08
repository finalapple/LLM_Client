# Implementation Plan: `LLM_Client` — Standalone Zero-Dependency LLM Calling & Failover Engine (v1.2.1)

> **Spec 状态**: `DONE`（`v1.2.1` chunked 慢心跳 `read1()` P0 热修 + `http.client.HTTPException` 断流捕获已于分支 `fix/v1.2.1-chunked-read1` 实现并通过 `28/28` 离线单测）
> **版本与 Schema**: 模块导出 `__version__ = "1.2.1"`；配置 `"schema_version": 1`（零破坏性变更）
> **仓库与分支**: `/Volumes/OSX ExtNVME/code_projects/Alice-muse-antigravity/LLM_Client`，基线 `main`（`v1.2.0` / `5622bcc`），目标分支 `fix/v1.2.1-chunked-read1`
> **设计定位**: **1 份纯标准库、线程安全的 `llm_client.py` + 多套外部业务 `config.json` + 共享 `providers.json`**，坚持**第一性原则、奥卡姆剃刀原则、最小原子化原则**：快速、稳定、零后台线程、无冗余复杂度。

---

## 1. 第一性原则与架构红线（不可妥协）

1. **零依赖、零常驻进程、零后台线程**：`llm_client.py` 严格仅使用 Python 标准库（`dataclasses`, `http.client`, `json`, `os`, `re`, `socket`, `threading`, `time`, `urllib.*`, `pathlib`, `typing`），**不引入** `threading.Timer` 强杀线程或任何后台 watchdog 线程（避免高并发线程开销与 HTTPS/SSL 跨线程 `close()` 竞态）。
2. **单一规范形态与代码零写死**：仅保留 `secret_names` 数组、`params` 对象、`roles` 有序数组、`bearer` 鉴权；可执行代码中零模型名、零厂商名、零真实 URL、零网关名、零 `max_tokens` 默认值。
3. **明确 Non-Goals（v1.2.1 仍不做）**：
   - 不引入后台线程/`Timer`；不改任何对外函数签名、配置 Schema（保持 `schema_version: 1`）或错误分类矩阵；
   - 不支持流式输出（`stream=True` / SSE）、Tool Calling（`tools`/`tool_choice`）、`surrogate` 鉴权；不修改 `nex-next` 等下游业务代码。

---

## 2. v1.2.1 核心改动规格

### 2.1 [P0 Bug Fix] `_read_bounded` 改用 `resp.read1()` 根治 chunked 小块保活挂死
- **根因**：CPython `http.client.HTTPResponse.read(4096)` 底层通过 `readinto(bytearray(4096))` 攒满 4096 字节或收到 EOF 才返回。当上游（如 OpenRouter 非流式长推理排队）在 `Transfer-Encoding: chunked` 下每 10–20s 发送约 25 字节保活块（`: OPENROUTER PROCESSING\n`）时，每块都会重置 `sock.settimeout(rem)`，同时单次 `resp.read(4096)` 永远不返回给 `_read_bounded` 外层循环（需 ~41 分钟才攒满 4096B），导致 `timeout_s` 和 `max_wall_s` 全部失效。
- **最小原子化修复**：
  - 在 `_read_bounded()` 中，获取单次读取函数 `read_fn = getattr(resp, "read1", resp.read)`，循环内调用 `chunk = read_fn(_READ_CHUNK_BYTES)`。
  - CPython `HTTPResponse.read1(n)`（含 `_read1_chunked(n)`）每次最多执行 1 次底层 `fp.read1`，收到 25B 保活块立刻返回给 `_read_bounded`，循环立即重算 `rem = attempt_deadline - time.monotonic()` 并通过 `sock.settimeout(rem)` 动态收紧超时，到期立即 `resp.close()` 并精准分流 `WallTimeout` / `TimeoutError`。
  - 对未实现 `read1` 的测试 mock 对象自动兼容降级为 `resp.read`。

### 2.2 [防坑补漏] `_send_with_retry` 捕获 `http.client.HTTPException`
- **根因**：`_read1_chunked()` 在上游中途断流时会抛出 `http.client.IncompleteRead`（继承自 `http.client.HTTPException`，并非 `URLError` / `TimeoutError` 子类）。若未捕获，会直接把底层标准库异常透出到业务层，无法转成 `ProviderDown` 触发重试与切槽。
- **最小原子化修复**：
  - 顶部引入标准库 `import http.client`；
  - 将 `_send_with_retry` 的网络异常分支扩展为 `except (TimeoutError, socket.timeout, urllib.error.URLError, http.client.HTTPException) as e:`；
  - 保持既有逻辑：若已触及 `deadline` (`max_wall_s`) 直接抛 `WallTimeout`，否则记录 `AttemptRecord` 并按 `retry_on_transient` 重试或抛 `ProviderDown` 触发切槽。

### 2.3 版本与文档同步
- `llm_client.py`：`__version__ = "1.2.1"`。
- 同步更新 `CHANGELOG.md`（新增 `[1.2.1]` 章节）、`HANDOFF.md`（更新版本、单测数量与当前状态）。

---

## 3. 既有契约基线（自 v1.2.0 完整保留，不得回归）

- 配置合并、相对 `providers_file` 解析、严格 `1..180` `timeout_s` 校验、`base_url` 原样不拼接、自定义明文 `headers` 不覆盖 `Authorization`、仅 `auth_mode="bearer"`。
- 显式 `secret_names` 环境变量优先加载、锁内按 provider Round-Robin 起始 Key、保留原始 0-based `key_index`。
- `400/422` 中止（`BadRequestError`）；`401/402/429` 换 Key；`408/5xx`/网络/单次超时/`http.client.HTTPException` 按 `retry_on_transient` 重试 1 次后换槽；未列 `4xx` / 非 JSON / `ContentFilteredError` / `EmptyResponseError` / 超 `16 MiB` 直接换槽；`max_paid_calls` Fail-Closed；`max_wall_s` 全局预算直穿 `WallTimeout`；`HTTPError.read(512)` + `close()`；`emit()` 异常隔离；模块级 `_OPENER` 与纯函数 `_parse_chat_response`。

---

## 4. 离线验收标准（`python3 -m unittest discover -s tests -v`）

原有 **25/25** 离线单测零回归，并新增覆盖真实 HTTP socket 行为的离线单元测试（基于本地 `127.0.0.1` loopback `http.server.HTTPServer`，零外网、零真实 Key、整套总耗时 `< 3s`）：
1. **真实 chunked 25B 保活流触发 `timeout_s` 切槽**：本地 `HTTPServer` 返回 `Transfer-Encoding: chunked`，每 `0.05s` 发送 25 字节保活块（`: OPENROUTER PROCESSING\n`，总字节远小于 4096）；配置 `timeout_s=1`、`retry_on_transient=False`，验证 `invoke_result()` 在硬截止时间附近（`< 1.8s`）精准抛出 `ProviderDown` 并成功切到下一槽位。
2. **真实 chunked 25B 保活流触发 `max_wall_s` 直接中止**：同上真实 chunked 保活流，配置 `timeout_s=10`、`max_wall_s=0.3`，验证 `invoke_result()` 在 `< 0.8s` 内直接抛出 **`WallTimeout`**（不重试、不切槽）。
3. **真实 chunked 中途断流触发 `IncompleteRead` 转 `ProviderDown` 切槽**：本地 `HTTPServer` 返回 `Transfer-Encoding: chunked` 声明一个 100B chunk，只发送 10B 后直接关闭连接（触发 `http.client.IncompleteRead`），验证干净转为 `ProviderDown` 并成功切到下一槽位（不泄漏 `http.client.IncompleteRead`）。
