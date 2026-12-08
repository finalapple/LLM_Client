# Implementation Plan: `LLM_Client` — Standalone Zero-Dependency LLM Calling & Failover Engine

> **Spec 状态**: `OPEN`（v1.0 最终共识契约，待 Builder 审阅确认并直接在当前分支 `feat/v1.0-llm-client` 迭代落地）
> **版本与 Schema**: 模块导出 `__version__ = "1.0.0"`；配置 `"schema_version": 1`
> **仓库与分支**: `/Volumes/OSX ExtNVME/code_projects/Alice-muse-antigravity/LLM_Client`，当前分支 `feat/v1.0-llm-client`（验收 `DONE` 后合入 `main`）
> **设计定位**: **1 份纯标准库、线程安全的 `llm_client.py` + 多套外部业务 `config.json` + 共享 `providers.json`**，供全机器所有业务脚本（`nex-next`、QDII、字幕翻译、导读、Horizon 等）同进程 `import` 复用。

---

## 1. 第一性原则与架构红线

1. **零依赖、零常驻进程**：`llm_client.py` 严格仅使用 Python 标准库（`dataclasses`, `json`, `os`, `re`, `socket`, `threading`, `time`, `urllib.*`, `pathlib`, `typing`），不引入第三方包或常驻代理进程。
2. **零历史债、单一规范形态**：当前零下游接入，**不保留任何旧兼容层**——只保留一种规范形式：`secret_names` 数组、`params` 对象、`roles` 有序数组。
3. **代码零写死**：可执行代码中零模型名、零厂商名、零真实 URL、零网关名（如 `aisix`）、零推理强度字面量、零 `max_tokens` 默认值。
4. **配置不可变与临时试新 Key/新厂商机制**：
   - 长期配置只改磁盘文件（可审查、可回滚），严禁程序在运行时自动改写 `config.json`。
   - 试新 Key（老厂商）：直接用环境变量覆写（`os.environ` 永远最高优先），config 一字不动。
   - 试新厂商/新模型（临时一次）：通过 `LLMClient(config, providers=..., roles=...)` 在**内存中覆盖注入** + 环境变量传 Key，试完即弃、不落盘。
5. **明确 Non-Goals**：
   - 不支持流式输出（`stream=True` / SSE）。
   - **不支持 Tool Calling（`tools` / `tool_choice` / `tool_calls`）**：v1.0 专注文本进文本出；若 `params` 中传入 `tools` 或 `tool_choice`，立即报错提示 v1.0 Non-Goal（1 行护栏，防发出后被误判为空响应）。
   - 不包含任何下游业务逻辑，本任务不修改 `nex-next`。

---

## 2. 外部配置契约（`schema_version: 1`）

### 2.1 共享 `providers.json` + 业务 `config.json` + 内存覆盖注入
- 业务 `config.json` 可通过 `"providers_file"` 引用共享 provider 定义文件。
- **路径解析红线**：当 `config` 以文件路径加载时，相对路径的 `"providers_file"` **必须按 `config` 文件所在目录（`config_path.parent`）解析**，严禁按进程 `cwd` 解析；若 `config` 直接传入 `dict` 且含相对 `providers_file`，直接抛 `ConfigError`（需传绝对路径或改用构造参数 `providers=...`）。
- **合并优先级（后者覆盖前者，全部在内存完成）**：
  - `providers`：`providers_file` < `config["providers"]` < 构造参数 `providers=`（按 provider 名合并字段，便于临时试新厂商不改盘）。
  - `roles`：`config["roles"]` < 构造参数 `roles=`（按 role 名替换覆盖，便于临时试新模型不改盘）。

### 2.2 规范 Schema 示例

**共享 `config/providers.example.json`（纯占位符）**：
```json
{
  "schema_version": 1,
  "providers": {
    "gateway-proxy": {
      "base_url": "https://example.invalid/v1/chat/completions",
      "auth_mode": "bearer",
      "secret_names": ["GATEWAY_API_KEY"],
      "timeout_s": 35,
      "retry_on_transient": false
    },
    "direct-provider-a": {
      "base_url": "https://example.invalid/v1/chat/completions",
      "auth_mode": "bearer",
      "secret_names": ["DIRECT_A_KEY_1", "DIRECT_A_KEY_2"],
      "timeout_s": 90,
      "retry_on_transient": true
    },
    "surrogate-example": {
      "base_url": "https://example.invalid/v1/chat/completions",
      "auth_mode": "surrogate",
      "credential_name": "YOUR_CREDENTIAL_NAME",
      "timeout_s": 60,
      "retry_on_transient": true
    }
  }
}
```

**业务 `config/models.example.json`（纯占位符）**：
```json
{
  "schema_version": 1,
  "providers_file": "providers.example.json",
  "defaults": {
    "call_timeout_s": 90,
    "params": {}
  },
  "roles": {
    "translate": [
      {
        "name": "gw-free",
        "model": "your-gateway-model",
        "provider": "gateway-proxy",
        "tier": "free",
        "params": { "max_tokens": 4096 }
      },
      {
        "name": "direct-free",
        "model": "your-direct-free-model",
        "provider": "direct-provider-a",
        "tier": "free",
        "params": { "max_tokens": 32768 }
      },
      {
        "name": "direct-paid",
        "model": "your-direct-paid-model",
        "provider": "direct-provider-a",
        "tier": "paid",
        "params": { "max_tokens": 65536, "reasoning_effort": "low" }
      }
    ]
  },
  "providers": {}
}
```

- **单一规范约束**：
  - 角色统一放在顶层 `"roles": { "<role_name>": [ ... ] }` 下，每个 `<role_name>` 必须是**非空有序数组**（1 到 N 个槽位按数组顺序降级）。
  - 槽位字段：`model`（必填非空）、`provider`（必填，须存在于合并后的 `providers`）、`tier`（必填，严格为 `"free"` 或 `"paid"`）、`name`（可选，缺省自动命名为 `"slot_0"`, `"slot_1"`, ...，同一 `role` 下槽名不可重复）、`params`（可选 `dict`，逐槽默认请求参数，如 `max_tokens`/`reasoning_effort`/`temperature`/`response_format`；严禁含 `tools` 或 `tool_choice`）。
  - `providers.<name>` 字段：`base_url`（必填非空）、`auth_mode`（默认 `"bearer"`，仅允许 `"bearer" | "surrogate"`）、`secret_names`（`bearer` 必填非空字符串数组）、`credential_name`（`surrogate` 必填非空字符串）、`timeout_s`（可选，裁剪至 `[1, 180]`）、`retry_on_transient`（可选布尔，默认 `True`；走内部已做重试/回退的网关时设 `False`，避免双层叠加等待）。
  - `schema_version`：缺省视为 `1`；若不为 `1` 直接抛 `ConfigError`。

---

## 3. 错误分类与降级策略矩阵

| 类别 / 触发条件 | 异常类型 | 动作 | 是否计入付费帽 |
| :--- | :--- | :--- | :--- |
| 配置缺失/非法、缺 Key、未给付费帽、相对 `providers_file` 无基准目录、`params` 含 `tools`/`tool_choice` | `ConfigError`（调用期传 `tools` 抛 `ValueError`） | `__init__`（或调用前）立即报错，禁止启动/发出 | 否 |
| HTTP `400` / `422`（参数/载荷错） | `BadRequestError` | **整单立即中止**，不换 Key、不换槽 | 已发出则计 1 次 |
| HTTP `401` / `402` / `429`（鉴权/额度/限流） | 内部轮换 → 全挂抛 `ProviderDown` | 同厂立即换下一把 Key（不 `sleep`）；全挂后换下一槽位 | 同槽仅首笔计 1 次，换 Key 不重复扣 |
| HTTP `403` / `404`（权限/策略/地区/上游撤模型） | `ProviderDown` | **直接换下一槽位**（不猜 403 文案、不换 Key、不重试）；`slot_fallback` 与 `AttemptRecord` 必须带 `status_code` 防地址笔误被掩盖 | 已发出则计 1 次 |
| 内容拒绝（`finish_reason == "content_filter"` 或 `message.refusal` 非空） | `ContentFilteredError(ProviderDown)` | **自动换下一槽位**，写入 `attempts` 轨迹 | 已发出则计 1 次 |
| 空响应（`content` 为空或纯空白） | `EmptyResponseError(ProviderDown)` | **自动换下一槽位**，绝不返回空串当成功 | 已发出则计 1 次 |
| HTTP `502` / `503` / `504` / 网络超时 | `ProviderDown` | `retry_on_transient=True` 时同 Key 短重试 1 次（2s 计入墙钟）；为 `False` 不重试直接换槽 | 已发出则计 1 次 |
| 非 JSON 响应体（`json.JSONDecodeError`） | `ProviderDown` | 脱敏后直接换下一槽位（不重试、不换 Key） | 已发出则计 1 次 |
| 命中 `call_cap` / `max_paid_calls` / `max_wall_s` | `CapHit` / `WallTimeout` | **整单立即中止**，不换槽 | 否（发前原子拦截） |

- **已删除空概念**：删除 `BudgetExhausted` 与 `PoolStop`。
- **异常轨迹**：基类 `LLMClientError(Exception)`（所有运行时异常均继承自它）统一携带 `.attempts: tuple[AttemptRecord, ...]`，确保下游 `log_failure(e)` 完整可审计。

---

## 4. 核心数据结构与接口契约

### 4.1 数据结构（不可变 `@dataclass(frozen=True)`）
- **`AttemptRecord`**：`slot: str`, `provider: str`, `model: str`, `tier: str`, `key_index: int | None`, `ok: bool`, `error_type: str | None`, `status_code: int | None`, `reason: str | None`, `latency_s: float`。
- **`CallResult`**：
  - `text: str`
  - `slot: str`、`provider: str`、`model: str`、`tier: str`
  - `finish_reason: str | None`（`finish_reason == "length"` 且有非空 `content` 时**正常返回**，由业务层自行裁决是否接受截断）
  - `usage: dict[str, int] | None`（**可空**；免费厂商未返回 `usage` 时保持 `None`，不伪造 `0`）
  - `latency_s: float`
  - `key_index: int | None`
  - `attempts: tuple[AttemptRecord, ...]`
- **`SlotHandle`（不透明句柄）**：只暴露只读元数据 `role: str`, `name: str`, `tier: str`, `model: str`, `provider: str`。

### 4.2 显式密钥加载与脱敏（无后缀扫描，环境变量永远第一）
- **`scrub(text: str) -> str`**：脱敏 `Bearer <tok>`、`AIza...` 及常见 `api_key/secret/token/password/authorization` 字段。
- **`load_secrets(secret_names: list[str], path: str | Path | None = None) -> list[str]`**：
  - **严格显式精确匹配**：仅查找 `secret_names` 中列出的精确键名，**严禁按后缀自动扫描**（防止付费号误入免费池）。
  - **来源优先级（固定一处，环境变量永远最高）**：
    1. `os.environ`（最高优先，支持命令行临时覆写 Key 排障/试新 Key）；
    2. 密钥文件回退：显式 `path` → `$LLM_SECRETS_FILE` → `$NEX_SECRETS_FILE` → `~/.config/alice/secrets.md`。
  - 忽略空值，按 `secret_names` 声明顺序保序去重返回。

### 4.3 `LLMClient` 构造、全量校验与线程安全
```python
class LLMClient:
    def __init__(
        self,
        config: str | Path | dict[str, Any],
        *,
        providers: str | Path | dict[str, Any] | None = None,
        roles: dict[str, list[dict[str, Any]]] | None = None,
        free_only: bool = False,
        call_cap: int | None = None,
        max_paid_calls: int | None = None,
        max_wall_s: float | None = None,
        on_event: Callable[..., None] | None = None,
        secrets_path: str | Path | None = None,
    ) -> None: ...
```
- **构造时全量校验（全部抛 `ConfigError`）**：
  1. `schema_version == 1`，合并后的 `roles` 为非空字典，每个 `role` 为非空 `list`。
  2. 槽位 `model` 非空、`tier in ("free", "paid")`、同 `role` 下槽名无重复、引用的 `provider` 必须存在、`defaults.params` 与 `slot.params` 不得含 `tools` / `tool_choice`。
  3. 付费帽 **Fail-Closed**：当 `not free_only` 且存在任意启用中的 `tier == "paid"` 槽位，而 `max_paid_calls is None` → 直接抛 `ConfigError`（必须显式传整数，含 `0`）。
  4. 启用中的 `provider` 校验：`base_url` 非空、`auth_mode in ("bearer", "surrogate")`；`bearer` 须有非空 `secret_names` 列表且至少能解析出 1 把有效 Key（`free_only=True` 时跳过已过滤的纯付费槽独用 provider 的 Key 检查）。
- **线程安全（适配 QDII 并发调用）**：
  - 内部维护 `self._lock = threading.Lock()`，所有 `calls` / `paid_calls` / `tokens` 的检查与递增在锁内原子执行（`check-and-increment`）。
  - `paid_calls` 按**已发出的付费尝试次数**计数（发前递增，发出去即可能计费；同槽内遇 `401/402/429` 换 Key 不重复计数）。
- **超时层叠与墙钟**：
  - 单次尝试超时：`attempt_timeout = min(provider_timeout_s, remaining_wall_s)`（配了 `max_wall_s` 时；`remaining_wall_s <= 0` 立即抛 `WallTimeout`）。
  - `retry_on_transient=True` 触发 2 秒退避前检查剩余墙钟：若 `remaining_wall_s <= 2.0`，直接抛 `WallTimeout` 不空等；`sleep(2)` 计入墙钟。

### 4.4 调用方法（统一支持 `prompt` / `messages` / `params`）
- **`invoke_result(role, prompt=None, *, system=None, messages=None, params=None) -> CallResult`**（推荐，线程安全直接拿完整结果对象）。
- **`invoke(role, prompt=None, *, system=None, messages=None, params=None) -> str`**（薄封装：调 `invoke_result`，同步更新 `self.last_result` 并返回 `result.text`）。
- **`iter_slots(role: str) -> list[SlotHandle]`**（返回不透明句柄列表；`free_only=True` 自动过滤 `paid`）。
- **`invoke_slot(handle: SlotHandle, prompt=None, *, system=None, messages=None, params=None) -> CallResult`**（高级路径单槽调用，去掉冗余的 `role, slot_name, slot` 三参数）。
- **入参合并与护栏**：
  - `prompt` 与 `messages` 必须二选一（同时传或都不传抛 `ValueError`）；传 `messages` 时如同时传 `system` 则前置系统消息。
  - 若调用时 `params` 含 `"tools"` 或 `"tool_choice"`，立即抛 `ValueError("tools/tool_choice is a v1.0 Non-Goal")`。
  - 请求体参数合并优先级：`defaults.params` < `slot.params` < 调用时 `params`（含 `max_tokens`、`reasoning_effort`、`temperature`、`response_format` 等自由透传）；值为 `None` 的键不发送。
- **底层无状态 `call(...)`**：保留供单测/底层复用，支持 `secret_names` 显式轮换（`401/402/429`）、`retry_on_transient`、`params`、`timeout_s`、`secrets_path`。

---

## 5. 离线验收标准（`python3 -m unittest discover -s tests -v`）

1. **零兼容债 & 零硬编码**：代码中零模型/厂商/真实 URL/网关名/后缀扫描/403 文案词表/`BudgetExhausted`/`PoolStop`；仅导入 Python 标准库（`dynamic_credentials` 仅在 `surrogate` 分支延迟导入）。
2. **全量构造校验（`ConfigError`）**：缺失 provider、非法 tier、重复槽名、未给 `max_paid_calls` 且含 paid 槽（fail-closed）、`free_only=True` 跳过 paid 槽密钥校验、非法 `schema_version`、`dict` 配置使用相对 `providers_file` 报错、`config` 文件相对 `providers_file` 按 `config_path.parent` 解析（切换 `cwd` 仍成功）、配置或调用 `params` 含 `tools`/`tool_choice` 报错拦截。
3. **内存覆盖注入（试新 Key / 新厂商不改盘）**：`LLMClient(config_path, providers={...}, roles={...})` 内存覆盖生效且不修改原文件；环境变量覆写老 Key 生效。
4. **显式 `load_secrets` 与优先级**：不扫描未列出的后缀 Key（`KEY_0` 不会被 `["KEY"]` 扫进）；`os.environ` 永远优先于显式 `secrets_path` 与默认文件；按声明顺序去重。
5. **完整错误矩阵**：
   - `400`/`422` → `BadRequestError` 立即中止不换槽；
   - `401`/`402`/`429` → 秒切同厂下一 Key（不 `sleep`、不重复计 `paid_calls`），全挂换槽；
   - `403`/`404` → `ProviderDown` 直接换槽（不换 Key、不重试），且 `slot_fallback` 与 `AttemptRecord` 携带 `status_code`；
   - `content_filter` / `refusal` → `ContentFilteredError` 换槽并记入 `attempts`；
   - 空内容 → `EmptyResponseError` 换槽；`finish_reason="length"` 但有部分内容 → 正常返回且 `result.finish_reason == "length"`；`usage` 缺失时 `result.usage is None`；
   - `retry_on_transient=False` 遇 `502`/超时不重试直接换槽；`True` 时重试 1 次且受剩余墙钟层叠约束（`min(timeout_s, remaining_wall_s)`、不足 2s 直接 `WallTimeout`）。
6. **结果、句柄与并发安全**：`CallResult` 与异常 `.attempts` 字段完整；`SlotHandle` + `invoke_slot(handle, ...)` 正常；`params` 合并优先级与 `messages`/`response_format` 透传正常；多线程并发调用压测 `max_paid_calls` / `call_cap` 严格不超帽。
