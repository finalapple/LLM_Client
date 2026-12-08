# Implementation Plan: `LLM_Client` — Standalone Zero-Dependency LLM Calling & Failover Engine (v1.1 Freeze)

> **Spec 状态**: `OPEN`（v1.1 冻结前最终补全，待 Builder 在当前分支 `feat/v1.0-llm-client` 一次补齐并验收后冻结合入 `main`）
> **版本与 Schema**: 模块导出 `__version__ = "1.1.0"`；配置 `"schema_version": 1`
> **仓库与分支**: `/Volumes/OSX ExtNVME/code_projects/Alice-muse-antigravity/LLM_Client`，当前分支 `feat/v1.0-llm-client`
> **设计定位**: **1 份纯标准库、线程安全的 `llm_client.py` + 多套外部业务 `config.json` + 共享 `providers.json`**，供全机器所有业务脚本（`nex-next`、QDII、字幕翻译、导读、Horizon 等）同进程 `import` 复用。

---

## 1. 第一性原则与架构红线

1. **零依赖、零常驻进程**：`llm_client.py` 严格仅使用 Python 标准库（`dataclasses`, `json`, `os`, `re`, `socket`, `threading`, `time`, `urllib.*`, `pathlib`, `typing`），不引入第三方包或常驻代理进程。
2. **零历史债、单一规范形态**：仅保留一种规范形式：`secret_names` 数组、`params` 对象、`roles` 有序数组、`bearer` 鉴权（彻底移除 `surrogate`/`dynamic_credentials` 半截接口）。
3. **代码零写死**：可执行代码中零模型名、零厂商名、零真实 URL、零网关名、零推理强度字面量、零 `max_tokens` 默认值。
4. **配置不可变与临时试新 Key/新厂商机制**：
   - 长期配置只改磁盘文件，严禁程序运行时改写 `config.json`。
   - 试新 Key（老厂商）：直接环境变量覆写（`os.environ` 永远最高优先）。
   - 试新厂商/新模型（临时一次）：通过 `LLMClient(config, providers=..., roles=...)` 内存覆盖注入 + 环境变量传 Key，试完即弃不落盘。
5. **明确 Non-Goals**：
   - 不支持流式输出（`stream=True` / SSE）。
   - 不支持 Tool Calling（`tools` / `tool_choice` / `tool_calls`）；`params` 中传入即报错（构造期 `ConfigError`，调用期 `ValueError`）。
   - 不支持 `surrogate` 鉴权；不包含任何下游业务逻辑；本任务不修改 `nex-next`。

---

## 2. 外部配置契约（`schema_version: 1`）

### 2.1 共享 `providers.json` + 业务 `config.json` + 内存覆盖注入
- 业务 `config.json` 可通过 `"providers_file"` 引用共享 provider 定义文件。
- **路径解析红线**：当 `config` 为文件路径时，相对 `"providers_file"` **必须按 `config` 文件所在目录（`config_path.parent`）解析**，严禁按 `cwd` 解析；`dict` 配置含相对 `providers_file` 直接抛 `ConfigError`。
- **合并优先级（内存完成）**：
  - `providers`：`providers_file` < `config["providers"]` < 构造参数 `providers=`（按 provider 名合并字段）。
  - `roles`：`config["roles"]` < 构造参数 `roles=`（按 role 名替换覆盖）。

### 2.2 正式 Schema 字段定义

- **顶层字段**：
  - `schema_version`（可选 `int`，默认 `1`；非 `1` 或 `bool` 抛 `ConfigError`）。
  - `providers_file`（可选 `str`）。
  - `defaults`（可选 `dict`）：
    - `call_timeout_s`（可选 `int`，范围 `[1, 180]`，超界或非整数抛 `ConfigError`）。
    - `params`（可选 `dict`，所有槽位共享的默认请求参数；严禁含 `tools`/`tool_choice`）。
  - `roles`（必填非空 `dict[str, list[dict]]`）：每个 `<role_name>` 必须是**非空有序数组**，槽位字段：
    - `model`（必填非空 `str`）、`provider`（必填，须存在于合并后 `providers`）、`tier`（必填，严格 `"free" | "paid"`）、`name`（可选 `str`，缺省 `"slot_{idx}"`，同 `role` 下不可重复）、`params`（可选 `dict`）。
  - `providers`（可选 `dict[str, dict]`），单条 provider 形状（亦即底层 `call(..., provider_cfg=...)` 的规范形状）：
    - `base_url`（必填非空 `str`）：**必须填写完整请求端点 URL**（如 `https://.../v1/chat/completions`），引擎仅做 `.strip()` 去首尾空白，**不做任何路径拼接**。
    - `auth_mode`（可选 `str`，默认 `"bearer"`，仅允许 `"bearer"`；其他值抛 `ConfigError`）。
    - `secret_names`（必填非空 `list[str]`）：显式精确密钥名数组。
    - `timeout_s`（可选 `int`，严格校验 `1 <= timeout_s <= 180`，超界直接抛 `ConfigError`，**不再静默 clamp**）。
    - `retry_on_transient`（可选 `bool`，默认 `True`；走内部自带重试/回退的网关时设 `False`）。
    - `headers`（可选 `dict[str, str]`）：**明文非敏感自定义请求头**（如 `HTTP-Referer`、`X-Title`、`X-Version`）；构造时校验键值均为非空字符串，发送时置于默认 `Content-Type` 之上、`Authorization: Bearer ...` 之下（不覆盖 `Authorization`）。

**示例模板**：更新 `config/providers.example.json`（移除 `surrogate-example`，增加 `headers` 示例占位）与 `config/models.example.json`（纯占位符，零真实厂商 URL 或模型名）。

---

## 3. 错误分类与降级策略矩阵

| 类别 / 触发条件 | 异常类型 | 动作 | 是否计入 `call_cap` / `max_paid_calls` |
| :--- | :--- | :--- | :--- |
| 配置缺失/非法、缺 Key、未给付费帽、`timeout_s` 超 `[1,180]`、相对 `providers_file` 无基准目录、`params` 含 `tools`/`tool_choice` | `ConfigError`（调用期传 `tools` 抛 `ValueError`） | `__init__`（或调用前）立即报错 | 否 |
| HTTP `400` / `422`（参数/载荷错） | `BadRequestError` | **整单立即中止**，不换 Key、不换槽 | 已发出计 1 次 |
| HTTP `401` / `402` / `429`（鉴权/额度/限流） | 内部轮换 → 全挂抛 `ProviderDown` | 同厂立即换下一把 Key（不 `sleep`）；全挂后换下一槽位 | 同槽仅首笔计 1 次，换 Key 不重复扣 |
| HTTP `408` 或任意 `5xx`（`500 <= code < 600`，含 `500/502/503/504/520–524`）或网络/超时 | `ProviderDown` | `retry_on_transient=True` 时同 Key 短重试 1 次（2s 计入墙钟）；为 `False` 不重试直接换槽 | 同槽仅首笔计 1 次，重试不重复扣 |
| HTTP `403` / `404` 及其他未列 `4xx` | `ProviderDown` | **直接换下一槽位**（不换 Key、不重试）；`slot_fallback` 与 `AttemptRecord` 必带 `status_code` | 已发出计 1 次 |
| 内容拒绝（`finish_reason == "content_filter"` 或 `message.refusal` 非空） | `ContentFilteredError(ProviderDown)` | **自动换下一槽位**，记入 `attempts` | 已发出计 1 次 |
| 空响应（`choices` 为空/非列表/`choices[0]` 非 dict，或 `content` 为空/纯空白） | `EmptyResponseError(ProviderDown)` | **自动换下一槽位**，绝不返回空串 | 已发出计 1 次 |
| 非 JSON 响应体（`json.JSONDecodeError`） | `ProviderDown` | 脱敏后直接换下一槽位（不重试、不换 Key） | 已发出计 1 次 |
| 命中 `call_cap` / `max_paid_calls` / `max_wall_s` | `CapHit` / `WallTimeout` | **整单立即中止**，不换槽 | 否（发前原子拦截） |

- 所有运行时异常继承自 `LLMClientError(Exception)`，统一携带 `.attempts: tuple[AttemptRecord, ...]` 与 `.status_code: int | None`。

---

## 4. 核心数据结构与接口契约

### 4.1 数据结构（不可变 `@dataclass(frozen=True)`）
- **`AttemptRecord`**：`role: str`, `slot: str`, `provider: str`, `model: str`, `tier: str`, `key_index: int | None`, `ok: bool`, `error_type: str | None`, `status_code: int | None`, `reason: str | None`, `latency_s: float`。
- **`CallResult`**：
  - `text: str`
  - `role: str`, `slot: str`, `provider: str`, `model: str`, `tier: str`
  - `finish_reason: str | None`（`finish_reason == "length"` 且有非空 `content` 时正常返回）
  - `usage: dict[str, int] | None`（**归一化且可空**：`input_tokens` → `prompt_tokens`、`output_tokens` → `completion_tokens`，缺 `total_tokens` 且有前两者时自动求和，其余数值键保留；厂商未返回 `usage` 时保持 `None`）
  - `latency_s: float`, `key_index: int | None`, `attempts: tuple[AttemptRecord, ...]`
- **`SlotHandle`（不透明句柄）**：`role: str`, `name: str`, `tier: str`, `model: str`, `provider: str`。

### 4.2 显式密钥加载与起始 Key Round-Robin
- **`load_secrets(secret_names: list[str], path: str | Path | None = None) -> list[str]`**：
  - 仅精确匹配 `secret_names`，绝不后缀扫描；
  - 优先级：`os.environ` > 显式 `path` > `$LLM_SECRETS_FILE` > `$NEX_SECRETS_FILE` > `~/.config/alice/secrets.md`；
  - 全命中 `os.environ` 时不触碰磁盘；存在缺失键时 `try ... except OSError:` 容错。
- **Round-Robin 起始 Key 轮转**：
  - `LLMClient` 按 `provider` 维护 `self._rr_cursors: dict[str, int]`（在 `self._lock` 内原子取值并自增），每次调用槽位传 `start_key_index` 给 `call()`。
  - `call()` 从 `start = start_key_index % len(secrets)` 开始循环遍历全部 Key（`[start, ..., n-1, 0, ..., start-1]`），失败顺延轮换逻辑不变，`key_index` 始终记录该 Key 在 `secrets` 列表中的**原始 0-based 下标**。

### 4.3 `LLMClient` 作用域、计数语义与安全网
- **`max_wall_s` 作用域**：**client 生命周期总墙钟预算**（自 `__init__` 的 `self.t0 = time.monotonic()` 起算，跨多次 `invoke`/`invoke_slot` 共享）；单次 HTTP 请求超时为 `min(provider_timeout_s, remaining_wall_s)`；2s 重试等待计入墙钟（`remaining_wall_s <= 2.0` 时直接抛 `WallTimeout`）。
- **`call_cap` 与 `max_paid_calls` 语义**：均按**发出的槽位尝试次数（`invoke_slot` 调用次数）**在 `self._lock` 内原子计数（发前 `check-and-increment`），**不含**同槽内 `401/402/429` 换 Key，也**不含**同 Key 的 1 次 transient 重试。
- **`max_paid_calls` Fail-Closed**：`not free_only` 且存在启用中的 `tier == "paid"` 槽位时未传 `max_paid_calls` 直接抛 `ConfigError`。
- **`on_event` 异常隔离**：`emit()` 内部 `try ... except Exception: pass`，回调报错绝不拖死主调用。
- **调用方法**：`invoke_result`、`invoke`（更新 `self.last_result` 并返回 `str`）、`iter_slots`、`invoke_slot(handle, ...)`，以及底层 `call(..., provider_cfg=..., start_key_index=0, role="direct", ...)`。

---

## 5. 离线验收标准（`python3 -m unittest discover -s tests -v`）

在现有 13 条单测基础上补充覆盖以下全部新增/变更契约：
1. **Round-Robin 起始 Key 轮转**：同一多 Key provider 连续调用 3 次，验证起始 Key 按 `0 → 1 → 2 → 0` 轮转，且并发调用下线程安全、`key_index` 准确反映原始下标。
2. **未列状态码 & `choices=[]`**：`408`/`500`/`522` 走 transient 重试（受 `retry_on_transient` 控制）；未列 `4xx`（如 `418` 或 `451`）按 `ProviderDown` 换槽并记 `status_code`；`200` 且 `choices: []` 抛 `EmptyResponseError` 换槽。
3. **`role` 字段**：`AttemptRecord.role` 与 `CallResult.role` 均准确写入。
4. **`surrogate` 已移除**：`auth_mode="surrogate"` 在构造期与 `call()` 均报错，代码中零 `dynamic_credentials` / `surrogate` 残留。
5. **自定义 `headers`**：`providers.<name>.headers` 随请求发出且不覆盖 `Authorization`；非法非字符串头在构造期抛 `ConfigError`。
6. **`usage` 归一化**：`{"input_tokens": 10, "output_tokens": 20}` 归一化为 `prompt_tokens=10, completion_tokens=20, total_tokens=30` 并正确累加至 `client.tokens`；无 `usage` 仍为 `None`。
7. **`on_event` 异常隔离 & `timeout_s` 超界 `ConfigError`**：`on_event` 抛 `RuntimeError` 不影响 `invoke_result` 正常返回；`timeout_s=300` 或 `timeout_s=0` 或 `timeout_s=True` 在 `__init__` 直接抛 `ConfigError`。
8. **`base_url` 不拼接**：按配置原样（仅 `.strip()`）发送请求。
