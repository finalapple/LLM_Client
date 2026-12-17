# LLM_Client (`v2.1.0`) — Human Guide

> **面向人类开发者的接入与使用指南**；如果你是 AI Agent，请直接阅读高密度英文契约文档 [INTEGRATION.md](INTEGRATION.md)。

独立、线程安全的 Python LLM 调用与容灾引擎（`llm_client.py`）。供各业务脚本（如 `nex-next`、QDII、翻译、总结等）同进程 `import` 复用，统一处理多 Key 轮换、多槽位降级、安全预算帽、脱敏审计、以及原生 `google_interactions` REST 协议适配。

---

## 0. v2.1.0 升级与下游适配指南

1. **唯一第三方依赖与纯 stdlib 回滚锚点**：
   - `v2.1.0` 将底层 HTTP 传输从 `urllib` 升级为 `requests`（`requirements.txt` 仅含 `requests>=2.32,<3`，零 `google-genai` SDK）。接入方需执行：
     ```bash
     pip install -r requirements.txt
     ```
     若运行环境未安装 `requests`，`client.preflight()` 会显式抛出 `ConfigError` 提示安装。
   - 如需纯 Python 标准库零依赖版本，可随时回滚至 Git tag **`v2.0.0`**。
2. **零代码修改兼容保证**：
   - 所有 `v2.0.0` 公开接口（`LLMClient`、`invoke`、`invoke_result`、`invoke_slot`、`preflight`、`call`）及既有 `openai_chat` 配置**100% 向后兼容**；`AttemptRecord` / `CallResult` 新增审计字段均以 `= None` 追加在末尾，不破坏解包与现有调用方。
3. **`google_interactions` 原生协议配置示例**（`/v1beta/interactions`）：
   ```json
   {
     "google-interactions": {
       "base_url": "https://generativelanguage.googleapis.com/v1beta/interactions",
       "protocol": "google_interactions",
       "auth_mode": "x-goog-api-key",
       "secret_names": ["GEMINI_API_KEY"],
       "timeout_s": 60,
       "max_retries": 1
     }
   }
   ```
   - `protocol: "google_interactions"` 默认使用 `auth_mode: "x-goog-api-key"` 与 `store: true`，自动将 `messages` 映射为 `system_instruction` + `Step` 数组（`user_input` / `model_output`），将 `reasoning_effort` 映射为 `generation_config.thinking_level`、`response_format`（`json_schema` / `json_object`）映射为顶层 `response_format`，并静默忽略 `temperature` / `top_p` / `top_k`。
4. **可选审计账本字段接入（`labels` / `fingerprint` / `interaction_id` / `usage_detail`）**：
   ```python
   from llm_client import LLMClient, compute_fingerprint

   res = client.invoke_result(
       "analyze",
       "总结今日要点",
       labels={"app": "qdii", "env": "prod"},  # 可选；允许 "" 空值，key 须以 [a-z] 开头
   )
   print(res.fingerprint)     # 16位纯内容 sha256（不含 date/role/slot/labels）
   print(res.interaction_id)  # google_interactions 返回的 id，openai_chat 为 None
   print(res.usage_detail)    # google_interactions 完整 raw usage dict
   ```

---

## 1. 下游业务层如何接入

`llm_client.py` 基于 Python 标准库与单一依赖 `requests>=2.32,<3`，无需启动本地代理进程。

### 引入模块
任选一种方式：
- **方式 A（推荐，同仓/相邻目录）**：将 `LLM_Client` 目录加入 `PYTHONPATH` 或 `sys.path`（需在同一 Python 环境中安装 `requests>=2.32,<3`）：
  ```python
  import sys
  from pathlib import Path
  sys.path.insert(0, str(Path("/path/to/LLM_Client")))

  from llm_client import LLMClient
  ```
- **方式 B（单文件拷贝）**：直接将 `llm_client.py` 复制到你的业务项目目录中导入，并在你的项目中包含 `requests>=2.32,<3`。

### 各自维护配置
`LLMClient` **不内置默认模型、URL 或全局配置文件路径**。每个业务项目在自己的目录下维护 `config/*.json`（参考 [config/models.example.json](config/models.example.json)），可按需通过 `"providers_file"` 指向一份共享的厂商定义文件（参考 [config/providers.example.json](config/providers.example.json)）。

---

## 2. 配置文件结构（`schema_version: 1`）

### 共享 `providers.json`（可选）
```json
{
  "schema_version": 1,
  "providers": {
    "gateway-proxy": {
      "base_url": "https://example.invalid/v1/chat/completions",
      "auth_mode": "bearer",
      "secret_names": ["GATEWAY_API_KEY"],
      "timeout_s": 35,
      "max_retries": 0
    },
    "direct-provider-a": {
      "base_url": "https://example.invalid/v1/chat/completions",
      "auth_mode": "bearer",
      "secret_names": ["DIRECT_A_KEY_1", "DIRECT_A_KEY_2"],
      "headers": { "X-Title": "your-app-name" },
      "timeout_s": 90,
      "retry_on_transient": true
    }
  }
}
```

### 业务项目 `config/models.json`
```json
{
  "schema_version": 1,
  "providers_file": "providers.json",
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
        "name": "direct-paid",
        "model": "your-direct-paid-model",
        "provider": "direct-provider-a",
        "tier": "paid",
        "params": { "max_tokens": 32768, "reasoning_effort": "low" }
      }
    ]
  },
  "providers": {}
}
```

关键规则：
- **`defaults`**：顶层可选字典，包含 `call_timeout_s`（全局兜底超时，严格 `[1, 180]` 整数）与 `params`（全局默认请求体参数，不可含 `tools`/`tool_choice`）。
- **`providers_file` 路径基准**：当 `config` 传入文件路径时，相对路径按 `config_path.parent` 解析（与当前工作目录无关）；若 `config` 直接传 `dict`，则禁止使用相对 `providers_file`（会抛 `ConfigError`）。
- **`base_url`、`auth_mode` 与 `headers`**：`base_url` 须填完整端点 URL（含 `/chat/completions` 等完整路径，仅做 `.strip()` 不做路径拼接，勿直接填仅到 `/v1` 的前缀）；`auth_mode` 可选且仅支持 `"bearer"`（预留未来扩展点）；`headers` 可选明文非敏感自定义头（不覆盖 `Authorization`）。
- **多 Key Round-Robin**：同一 provider 配置多个 `secret_names` 时，每次槽位调用自动轮转起始 Key，均匀分摊额度与限流。
- **`timeout_s` 严格校验**：`timeout_s` 与 `defaults.call_timeout_s` 必须为 `[1, 180]` 整数，越界直接抛 `ConfigError`。
- **`roles`**：每个角色是一个**非空有序数组**，按数组顺序依次尝试降级；每个槽位必须指定 `model`、`provider` 和 `tier`（`"free"` 或 `"paid"`）。
- **`retry_on_transient`**：`408` / `5xx` / 网络超时时是否同 Key 重试 1 次（等待 2s，默认 `true`）；对接内部已做重试的网关建议设为 `false`。
- **预算作用域与 Fail-Closed 付费帽**：`max_wall_s` 为 **client 生命周期总墙钟预算**（构造时起算，跨多次调用共享）；`call_cap` 与 `max_paid_calls` 按**已发出的槽位尝试次数（`invoke_slot`）**原子计数（不含同槽换 Key 与 transient 重试）。启用任何 `tier == "paid"` 槽位且未传 `free_only=True` 时，必须显式传入 `max_paid_calls`（如 `0` 或 `N`），否则构造期直接抛 `ConfigError`。

---

## 3. 密钥加载与优先级

`load_secrets(secret_names, path=None)` 采用**显式精确匹配**（不自动扫描未列出的 `_0`/`_1` 后缀，防止付费 Key 误入免费池）：
1. **`os.environ`**（最高优先级；当环境变量已满足全部 `secret_names` 时不触碰磁盘）。
2. **密钥文件回退**：显式 `secrets_path` 参数 → `$LLM_SECRETS_FILE` → `$NEX_SECRETS_FILE` → `~/.config/alice/secrets.md`（支持 `KEY=val`、`export KEY="val"`，自动去引号并按声明顺序去重）。

---

## 4. 业务层常见用法

### 基本调用（推荐 `invoke_result`）
```python
from llm_client import LLMClient, LLMClientError

client = LLMClient(
    "config/models.json",
    free_only=False,
    call_cap=20,
    max_paid_calls=5,   # 含 paid 槽位时必填
    max_wall_s=120.0,
)

try:
    res = client.invoke_result("translate", "请翻译这段话", system="只输出译文")
    print(res.text)
    print(res.slot, res.provider, res.usage, res.latency_s)
except LLMClientError as e:
    # 所有运行时异常均携带完整尝试轨迹
    for att in e.attempts:
        print(att.slot, att.status_code, att.error_type, att.reason)
    raise
```

### 极简文本调用（`invoke`）
```python
text = client.invoke("translate", "Hello")
# 需要元数据可读取 client.last_result
```

### 多轮对话与请求参数透传（`messages` / `params`）
`prompt` 与 `messages` 二选一；`params` 按 `defaults.params < slot.params < 调用时 params` 合并（值为 `None` 的键不发送）：
```python
res = client.invoke_result(
    "translate",
    system="输出合法 JSON",
    messages=[
        {"role": "user", "content": "第一句"},
        {"role": "assistant", "content": "收到"},
        {"role": "user", "content": "第二句"},
    ],
    params={"temperature": 0.1, "response_format": {"type": "json_object"}},
)
```

### 单槽精确调度（`iter_slots` + `invoke_slot`）
```python
for handle in client.iter_slots("translate"):
    print(handle.name, handle.tier, handle.model)

res = client.invoke_slot(client.iter_slots("translate")[0], "Hello")
```

### 临时试新 Key / 新厂商（不改盘）
- **试新 Key**：直接通过环境变量覆盖，如 `GATEWAY_API_KEY=new_key python3 app.py`。
- **试新厂商/新模型**：通过构造参数在内存中覆盖注入：
  ```python
  client = LLMClient(
      "config/models.json",
      providers={"tmp-p": {"base_url": "https://example.invalid/v1/chat/completions", "secret_names": ["TMP_KEY"]}},
      roles={"translate": [{"name": "tmp", "model": "tmp-model", "provider": "tmp-p", "tier": "free"}]},
  )
  ```

### 事件埋点（`on_event`）与多线程并发
- `on_event` 接收 `call_start`、`call_end`、`slot_fallback`（含 `status_code`）事件，签名兼容 `emit(event: str, **kw)`。
- `LLMClient` 内置 `threading.Lock`，`calls` / `paid_calls` / `tokens` 检查与递增原子执行；多线程并发时推荐调用 `invoke_result()` 直接获取独立的 `CallResult`。

---

## 5. 异常与错误策略一览

| 异常 | 触发场景 | 行为 |
| :--- | :--- | :--- |
| `ConfigError` | 配置非法、缺 Key、未传 `max_paid_calls`、`timeout_s` 超界、相对 `providers_file` 配 dict | `__init__` 立即阻断 |
| `BadRequestError` | HTTP `400` / `422` | 立即中止，不换 Key、不切槽 |
| `ProviderDown` | `408`/`5xx`/超时、未列 `4xx`、非 JSON、响应体超 `16 MiB`、同厂 Key 全挂（`401`/`402`/`429` 秒切 Key） | 自动切下一槽位；全挂后上抛 |
| `ContentFilteredError` | `finish_reason == "content_filter"` 或 `message.refusal` 非空 | 继承 `ProviderDown`，自动切槽 |
| `EmptyResponseError` | `choices` 为空或返回空白内容 | 继承 `ProviderDown`，自动切槽 |
| `CapHit` / `WallTimeout` | 命中 `call_cap` / `max_paid_calls` / `max_wall_s`（含流式慢心跳绝对超时穿透） | 立即中止，不切槽 |

> **v1.2 边界与防护**：仅支持 `bearer` 鉴权，不支持流式输出（`stream`）与 Tool Calling（配置或调用期传入 `tools`/`tool_choice` 会立即报错）；`on_event` 回调异常会被安全隔离；响应读取采用绝对截止时间 `read1(4096)` 分块有界读取（`16 MiB` 上限 + `512B` 错误体上限），并统一捕获 `(OSError, http.client.HTTPException)`（含 `ConnectionResetError`、`BrokenPipeError`、`ssl.SSLError`、`TimeoutError`、`URLError`、`IncompleteRead` 等瞬时网络/断流异常），彻底杜绝 chunked 慢心跳挂死与读体断连穿透。

---

## 6. 运行离线单测

```bash
python3 -m unittest discover -s tests -v
```
