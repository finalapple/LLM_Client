# Implementation Plan: `LLM_Client` — Standalone Zero-Dependency LLM Calling & Failover Engine (v1.2.2)

> **Spec 状态**: `DONE`（`v1.2.2` 读体阶段 `ConnectionResetError` / socket / TLS 断连异常统一封口，已在 `fix/v1.2.2-conn-reset` 实现、通过 `29/29` 离线单测并合入 `main`）
> **版本与 Schema**: 模块导出 `__version__ = "1.2.2"`；配置 `"schema_version": 1`（零破坏性变更）
> **仓库与分支**: `/Volumes/OSX ExtNVME/code_projects/Alice-muse-antigravity/LLM_Client`，基线 `main`（`v1.2.1` / `a2a5cfe`），目标分支 `fix/v1.2.2-conn-reset`
> **设计定位**: **1 份纯标准库、线程安全的 `llm_client.py` + 多套外部业务 `config.json` + 共享 `providers.json`**，坚持**第一性原则、奥卡姆剃刀原则、最小原子化原则**：快速、稳定、零后台线程、无冗余复杂度。

---

## 1. 第一性原则与架构红线（不可妥协）

1. **零依赖、零常驻进程、零后台线程**：`llm_client.py` 严格仅使用 Python 标准库，不引入第三方包或后台 watchdog/Timer 线程。
2. **单一规范形态与代码零写死**：仅保留 `secret_names` 数组、`params` 对象、`roles` 有序数组、`bearer` 鉴权；代码中零模型名、零厂商名、零真实 URL、零网关名、零 `max_tokens` 默认值。
3. **明确 Non-Goals（v1.2.2 不做）**：不改任何对外函数签名、配置 Schema（保持 `schema_version: 1`）；不支持流式输出、Tool Calling、`surrogate` 鉴权；不修改下游业务代码。

---

## 2. v1.2.2 核心改动规格

### 2.1 [P0 Bug Fix] 统一封口读体阶段底层网络/连接重置异常
- **根因**：`urllib` 仅在 `opener.open()` 握手阶段将底层连接错误包装成 `URLError`；一旦进入 `_read_bounded()` 执行 `resp.read1()`，对端/网关发送 TCP `RST` 重置连接会直接抛出 `ConnectionResetError`（`ConnectionError` -> `OSError` 子类），同理 HTTPS 读体断连可能抛出 `ssl.SSLError`（亦为 `OSError` 子类）。当前 `llm_client.py:487` 仅捕获 `(TimeoutError, socket.timeout, urllib.error.URLError, http.client.HTTPException)`，导致连接重置直接穿透崩溃，不重试也不切槽。
- **最小原子化修复**：
  - 在 `_send_with_retry()` 中，由于 `try:` 块内仅执行网络 I/O（`opener.open` + `_read_bounded`）与纯内存 JSON 解析（`_parse_chat_response`），零本地文件访问，且 `WallTimeout`、`ProviderDown`、`urllib.error.HTTPError` 均已在上方独立分支先捕获，将第 487 行网络异常分支直接收敛为：
    ```python
    except (OSError, http.client.HTTPException) as e:
    ```
    （Python 3 中 `OSError` 天然涵盖 `TimeoutError`、`socket.timeout`、`ConnectionError`/`ConnectionResetError`/`BrokenPipeError`/`ConnectionAbortedError`、`URLError` 及 `ssl.SSLError`）。
  - 行为契约保持不变：若 `deadline` 已到期则记录 `WallTimeout` 并直接上抛终止整单；未到期则记录 `ProviderDown`，当 `retry_on_transient=True` 且 `attempt == 0` 且剩余墙钟 `> 2.0s` 时短重试 1 次，否则抛 `ProviderDown` 触发切槽。

### 2.2 版本与文档同步
- `llm_client.py`：`__version__ = "1.2.2"`。
- 同步更新 `INTEGRATION.md` 与 `README.md` 的错误矩阵（明确 `OSError` / `ConnectionError` / `ConnectionResetError` / `ssl.SSLError` / `http.client.HTTPException` 均走瞬时网络异常路径）、`CHANGELOG.md`（新增 `[1.2.2]` 章节，日期 `2026-12-08`，可顺手修正 `[1.2.1]` 日期）及 `HANDOFF.md`。

---

## 3. 离线验收标准（`python3 -W default -m unittest discover -s tests -v`）

1. 原有 **28/28** 离线与回环单测全部通过（零回归、零警告、零残留线程）。
2. 新增 **1 条定向回归单测**（总计 **29/29 OK**）：模拟读体阶段抛出 `ConnectionResetError`（覆盖 `retry_on_transient=True` 重试与 `retry_on_transient=False` 直接转 `ProviderDown` 切下一槽，且 `wall_deadline` 到期时直穿 `WallTimeout`），验证绝不漏出未捕获 `ConnectionResetError`。
