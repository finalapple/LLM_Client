# Implementation Plan: `LLM_Client` — Standalone Zero-Dependency LLM Calling & Failover Engine

> **Spec 状态**: `OPEN`（`PLAN_REVIEW` 阶段，待新进程 Builder 审阅确认边界并达成 `CONSENSUS`）
> **仓库与分支**: 新建独立项目 `/Volumes/OSX ExtNVME/code_projects/Alice-muse-antigravity/LLM_Client`；由 Builder 初始化 Git（`git init -b main`），在 `main` 提交基线（`.gitignore` + `IMPLEMENTATION_PLAN.md` + `config/models.example.json`），再切出 `feat/v1.0-llm-client` 实现。
> **设计定位**: **1 份纯标准库 `llm_client.py` + 多套外部 `config.json`**，供 `nex-next` 及未来所有业务脚本（翻译、总结、监控、自动化工具等）同进程 `import` 复用，业务脚本彻底不再重写 HTTP 调用、密钥读取与容灾逻辑。

---

## 0. 背景与参考来源（供新进程 Builder 直接对照）

- **前身参考实现**：`/Volumes/OSX ExtNVME/code_projects/Alice-muse-antigravity/nex-next/nex_next.py`（第 1–205 行：现有 `SLOTS`、`RETRY_CODES`、异常类、`_NoRedirect`、`scrub`、`load_secret`、`_resolve_timeout`、`_resolve_max_tokens`、`call`、`Engine.invoke_slot`、`Engine.iter_slots`）。
- **配置结构参考**：`/Volumes/OSX ExtNVME/code_projects/Alice-muse-antigravity/nex-next/config/models.example.json`（必须保持向下兼容，使 `nex-next` 后续可直接切换引用 `llm_client.py` 而无需推翻现有配置格式）。
- **核心演进目标**：在抽离独立模块的同时，新增**通用多账号后缀 `load_secrets`** 与 **`bearer` 模式同厂 `401/402/403/429` 秒级 Key 轮换**，天然支持“代理网关（如 `aisix` VPS）优先负载均衡 + 官方直调多账号 Key 池兜底”的配置分层架构。

---

## 1. 第一性原则与架构红线

1. **零依赖、零常驻进程**：`llm_client.py` 严格仅使用 Python 标准库（`json`, `os`, `re`, `socket`, `time`, `urllib.*`, `pathlib`, `typing` 等），作为同进程可复用模块导入，严禁引入本地 HTTP 代理进程或第三方库。
2. **零业务逻辑**：模块只负责一件事——**按外部配置把请求可靠地发给模型并拿回文本**。不包含任何 `decompose`/`probe`/`repair`/解析/沙箱代码，也不在代码中出现任何网关品牌名（如 `aisix`）。
3. **代码零写死（硬性约束）**：可执行代码中**零模型名、零厂商名、零 URL、零推理强度字面量、零 `max_tokens` 模型参数默认值**。
4. **配置分层实现高可用**：
   - `primary` 槽位可配任意 OpenAI-compatible 代理网关（如 `aisix`），配置偏短 `timeout_s`（如 `30–45s`）以便网关抖动时快速失败切槽；
   - `fallback` / `paid_fallback` 槽位可配官方直调接口，依靠内核多账号 Key 池遇 `401/402/403/429` 秒切兜底。
   - 切换网关或停用代理只改外部 `config.json`，代码零改动。

---

## 2. 外部 `config.json` 标准契约

兼容 `nex-next/config/models.example.json`，同时支持业务脚本自定义任意 `role` 名（如 `decompose`、`executor`、`translate`、`summarize`）：

```json
{
  "defaults": {
    "call_timeout_s": 90,
    "summarize_max_tokens": 2000
  },
  "summarize": {
    "primary": {
      "model": "your-gateway-model",
      "provider": "gateway-proxy",
      "tier": "free"
    },
    "fallback": {
      "model": "your-direct-free-model",
      "provider": "direct-provider-a",
      "tier": "free"
    },
    "paid_fallback": {
      "model": "your-direct-paid-model",
      "provider": "direct-provider-b",
      "tier": "paid",
      "reasoning_effort": "low",
      "max_tokens": 4000
    },
    "paid_fallback_2": {
      "model": "your-direct-paid-model-2",
      "provider": "direct-provider-b",
      "tier": "paid"
    }
  },
  "providers": {
    "gateway-proxy": {
      "base_url": "https://example.invalid/v1/chat/completions",
      "auth_mode": "bearer",
      "secret_name": "GATEWAY_API_KEY",
      "timeout_s": 35
    },
    "direct-provider-a": {
      "base_url": "https://example.invalid/v1/chat/completions",
      "auth_mode": "bearer",
      "secret_name": "DIRECT_A_API_KEY",
      "timeout_s": 90
    },
    "direct-provider-b": {
      "base_url": "https://example.invalid/v1/chat/completions",
      "auth_mode": "bearer",
      "secret_name": "DIRECT_B_API_KEY",
      "timeout_s": 60
    },
    "surrogate-example": {
      "base_url": "https://example.invalid/v1/chat/completions",
      "auth_mode": "surrogate",
      "credential_name": "YOUR_CREDENTIAL_NAME",
      "timeout_s": 60
    }
  }
}
```

- **槽位固定顺序**：`SLOTS = ("primary", "fallback", "paid_fallback", "paid_fallback_2")`，缺失槽位自动跳过。
- **`defaults` 全可选**：
  - `timeout_s` 优先级：`providers.<name>.timeout_s` → `defaults.call_timeout_s` → `$LLM_CALL_TIMEOUT_S` → `$NEX_CALL_TIMEOUT_S` → `90`，结果裁剪在 `[1, 180]`。
  - `max_tokens` 优先级：`slot.max_tokens` → `defaults.<role>_max_tokens` → `None`。若解析为 `None`，**不向 HTTP 请求体写入 `"max_tokens"` 字段**，交由服务端默认上限。

---

## 3. 核心接口契约（下游业务层标准 API）

### 3.1 统一异常体系（业务层不碰 HTTP 状态码）
```python
class ProviderDown(Exception): pass    # 单槽不可用（可触发 slot_fallback；全部槽位耗尽后对外抛出）
class PoolStop(Exception): pass        # 兼容保留，同 ProviderDown 语义可触发 slot_fallback
class BudgetExhausted(Exception): pass # 预算耗尽终态（不切槽，直接上抛）
class CapHit(Exception): pass          # 命中 call_cap 或 max_paid_calls（不切槽，直接上抛）
class WallTimeout(Exception): pass     # 命中 max_wall_s（不切槽，直接上抛）
```

### 3.2 脱敏与通用多账号密钥读取
- **`scrub(text: str) -> str`**：脱敏 `Bearer <token>`、`AIza...` 及常见 `api_key`/`secret`/`token`/`password`/`authorization` 字段。
- **`load_secrets(name: str, path: str | Path | None = None) -> list[str]`**：
  - `name` 为空直接返回 `[]`。
  - **通用后缀匹配**：同时匹配精确名 `^{name}$` 与**任意合法后缀** `^{name}_[A-Za-z0-9._-]+$`（兼容 `_0`, `_1`, `_10`, `_MAIN`, `_BACKUP`, `_A`, `_PRO` 等，严禁只认数字 `0..3`）。
  - **来源与优先级**：
    1. 环境变量 `os.environ`（优先于文件）；
    2. 密钥文件：显式 `path` → `$LLM_SECRETS_FILE` → `$NEX_SECRETS_FILE` → `~/.config/alice/secrets.md`。
  - **行解析**：匹配 `^\s*(?:export\s+)?({re.escape(name)}(?:_[A-Za-z0-9._-]+)?)\s*=\s*(.+?)\s*$`，自动剥离成对单引号或双引号，忽略空值。
  - **确定性排序与去重**：按 `(bucket, key_order, source_rank)` 排序后按密钥值去重保序：
    - `bucket = 0`：精确名 `name`；
    - `bucket = 1`：纯数字后缀（按整数数值升序，如 `_0, _1, _2, _10`）；
    - `bucket = 2`：其他字母/混合后缀（按字典序升序，如 `_A, _BACKUP, _MAIN`）；
    - 同一键名在环境变量与文件同时存在时，环境变量优先（`source_rank=0 < 1`）。
- **`load_secret(name: str, path: str | Path | None = None) -> str | None`**：兼容原签名，等价于返回 `load_secrets(name, path)[0]`（空列表则返回 `None`）。

### 3.3 底层无状态原语 `call(...)`
```python
ROTATE_KEY_CODES = frozenset({401, 402, 403, 429})
RETRY_CODES = frozenset({502, 503, 504})

def call(
    prompt: str,
    purpose: str,
    callog: dict[str, Any],
    max_tokens: int | None,
    model: str,
    reasoning_effort: str | None = None,
    system: str | None = None,
    *,
    provider_cfg: dict[str, Any] | None = None,
    timeout_s: int = 90,
    secrets_path: str | Path | None = None,
) -> str:
```
- **请求构造**：
  - `base_url` 缺失 → `ProviderDown`。
  - `messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]`。
  - `max_tokens is not None` 才写 `body["max_tokens"] = int(max_tokens)`；`reasoning_effort is not None` 才写 `body["reasoning_effort"] = reasoning_effort`。
  - 使用 `_NoRedirect` 禁止 HTTP 重定向。
- **同厂多账号 Key 秒级轮换（`auth_mode == "bearer"`）**：
  - 调用 `load_secrets(str(pcfg.get("secret_name") or ""), path=secrets_path)`；空列表则抛 `ProviderDown(f"Missing secret for {pcfg.get('secret_name')}")`。
  - 遍历 Key 列表发送请求：
    - 遇 **`401/402/403/429`（`ROTATE_KEY_CODES`）**：属于未消费 token 的鉴权/额度/限流错误，**立即切换下一个同厂 Key 重试（不 `sleep`）**；记录脱敏后的错误并继续；若已是最后一个 Key，抛 `ProviderDown`。
    - 遇 **`502/503/504`（`RETRY_CODES`）或 `TimeoutError / socket.timeout / URLError`**：属于服务端或网络瞬态故障，当前 Key 最多短退避重试 **1 次**（`time.sleep(2)`）；仍失败直接抛 `ProviderDown`（不无意义换 Key 放大延迟）。
    - 遇 **`400/404` 其他 HTTP 错误或空内容（含 `finish_reason == "length"`）**：立即抛 `ProviderDown`（不换 Key）。
    - 所有 `HTTPError` 均脱敏截取响应体前 300 字符拼入错误信息便于排障。
  - 成功返回 `content`，写入 `callog["last_tokens"] = int((raw.get("usage") or {}).get("total_tokens") or 0)`，并写入 `callog["key_index"] = idx`（0-based）。
- **`auth_mode == "surrogate"`**：保留 `dynamic_credentials.add_surrogate_to_request(req, pcfg.get("credential_name") or "", allowed_hosts=[host])` 与 5xx/超时 1 次短重试逻辑。

### 3.4 高阶业务入口类 `LLMClient`
```python
class LLMClient:
    def __init__(
        self,
        config: str | Path | dict[str, Any],
        *,
        free_only: bool = False,
        call_cap: int | None = None,
        max_paid_calls: int | None = None,
        max_wall_s: float | None = None,
        on_event: Callable[..., None] | None = None,
        secrets_path: str | Path | None = None,
    ) -> None: ...
```
- **状态与事件**：
  - `config` 支持文件路径（`str | Path`，自动 `json.loads`）或已解析的 `dict`。
  - 维护 `self.calls = 0`、`self.paid_calls = 0`、`self.tokens = 0`、`self.t0 = time.monotonic()`。
  - `on_event` 签名与 `nex_next.Engine.emit(event: str, **kw)` 直接兼容（如 `on_event("call_start", role=..., slot=..., provider=..., model=..., tier=...)`）；未传则静默 no-op。
- **核心方法**：
  - `check_wall() -> None`：当 `max_wall_s is not None` 且 `(time.monotonic() - self.t0) >= self.max_wall_s` 时抛 `WallTimeout`。
  - `iter_slots(role: str) -> list[tuple[str, dict[str, Any]]]`：按 `SLOTS` 返回有效槽位；`free_only=True` 时过滤 `tier == "paid"`。
  - `invoke_slot(role: str, slot_name: str, slot: dict[str, Any], prompt: str, system: str | None = None) -> str`：
    - 依次校验 `check_wall()`、`call_cap`、`max_paid_calls`（仅 `tier == "paid"`）。
    - **计数口径**：单次 `invoke_slot` 内部无论轮换了几个同厂 Key，只计 **1 次** `self.calls`（及 `self.paid_calls`），绝不因 `401/402/403/429` 换 Key 重复扣额度。
    - 发出 `call_start` / `call_end` 事件，成功时累加 `self.tokens`。
  - `invoke(role: str, prompt: str, system: str | None = None) -> str`：
    - 依次遍历 `iter_slots(role)` 调 `invoke_slot`；遇 `(ProviderDown, PoolStop)` 发出 `slot_fallback` 事件（`role=role, from_slot=slot_name, reason=scrub(str(e))`）并切下一槽位；遇 `(BudgetExhausted, CapHit, WallTimeout)` 直接上抛；若无可用槽位或全部槽位失败，抛 `ProviderDown`。

---

## 4. 仓库目录结构与非目标

### 目标目录结构
```text
LLM_Client/
├── .gitignore
├── IMPLEMENTATION_PLAN.md
├── README.md                  # 极简 5 行接入示例与配置说明
├── llm_client.py              # 核心独立模块（纯标准库）
├── config/
│   └── models.example.json    # 含 gateway + direct + surrogate 的占位配置模板
└── tests/
    └── test_llm_client.py     # 全离线零依赖单测
```

### 非目标（Non-Goals）
- 本阶段**不修改 `nex-next/nex_next.py`**（待 `LLM_Client` 验收通过 `DONE` 后，另起步骤将 `nex-next` 切换接入）。
- 不引入任何第三方 Python 包、常驻代理服务、CLI 业务逻辑或具体厂商硬编码。

---

## 5. 验收标准（Acceptance Criteria）

1. **零写死与纯标准库**：`llm_client.py` 仅导入 Python 标准库（`dynamic_credentials` 仅在 `auth_mode == "surrogate"` 分支内延迟导入）；代码中零模型名、零真实 URL、零厂商名、零网关名、零 `max_tokens` 默认值。
2. **全离线单测通过（`python3 -m unittest discover -s tests -v`）**：
   - `load_secrets` / `load_secret`：覆盖精确名 + 数字后缀（含 `_0, _2, _10` 数值升序）+ 任意字母/混合后缀（`_MAIN, _BACKUP, _A`）、环境变量优先于 `secrets.md`、`export` 与引号剥离、去重保序、空值忽略。
   - `call()` 多 Key 秒切：模拟第 1/2 个 Key 返回 `401`/`402`/`403`/`429`、第 3 个 Key 返回 `200`，验证**不调用 `time.sleep`**、自动切至第 3 个 Key 成功并记录 `key_index=2`；全部 Key 耗尽抛 `ProviderDown`。
   - `call()` 非轮换错误：`502/503/504` 与网络超时仅短重试 1 次（不换 Key）；`400/404` 与空内容（含 `finish_reason="length"`）立即抛 `ProviderDown`（不换 Key、不重试）；`HTTPError` 响应体经 `scrub()` 脱敏。
   - `max_tokens` 可选透传：`max_tokens=None` 时请求体不含 `"max_tokens"` 键；有配置时按 `slot > defaults.<role>_max_tokens` 生效。
   - `LLMClient` 编排与安全网：验证 `invoke()` 4 槽位顺序降级（含 `slot_fallback` 事件）、同厂换 Key 不重复递增 `calls`/`paid_calls`、`free_only=True` 跳过付费层、`call_cap` / `max_paid_calls` → `CapHit`、`max_wall_s` → `WallTimeout`、`invoke_slot()` 单槽精细调用与 `on_event` 事件序列。
   - `config` 支持路径与 `dict` 两种传参，且兼容 `nex-next/config/models.example.json` 格式。
