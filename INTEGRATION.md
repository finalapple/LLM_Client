# LLM_Client (`v1.3.0`) — Agent Integration Spec

> Machine-oriented contract for coding agents integrating `llm_client.py` into downstream Python projects. Human guide: `README.md`.

## 1. Core Invariants
- **Module**: `llm_client.py` (`__version__ == "1.3.0"`), pure Python stdlib (`collections`, `dataclasses`, `errno`, `fcntl`, `hashlib`, `http.client`, `itertools`, `json`, `os`, `pathlib`, `random`, `re`, `socket`, `tempfile`, `threading`, `time`, `typing`, `urllib.*`).
- **Zero hardcoding**: No built-in models, URLs, vendors, gateway names, or default config paths. Callers own their project `config/*.json`.
- **v1.3 Non-Goals**: No streaming (`stream`/SSE). No `surrogate` auth (`bearer` only). No tool calling (`tools`/`tool_choice` in `defaults.params`, `slot.params`, or runtime `params` raises `ConfigError` at init or `ValueError` at call time).

## 2. Downstream Integration
- Import via `sys.path` / `PYTHONPATH` pointing to `LLM_Client/`, or vendor `llm_client.py` directly.
- Each downstream repo maintains its own `config/*.json` (see `config/models.example.json`) and may reference a shared `providers.json` (see `config/providers.example.json`) via `"providers_file"`.
- Never mutate `config.json` at runtime. For ephemeral overrides (testing new keys/providers/models), use `os.environ` or `LLMClient(config, providers=..., roles=...)`.

## 3. Config Schema (`schema_version: 1`)
- **`providers_file`**: Optional path. If `config` is a file path, relative `providers_file` resolves against `config_path.parent` (never `cwd`). If `config` is a `dict`, relative `providers_file` raises `ConfigError`.
- **Merge precedence** (in-memory only):
  - `providers`: `providers_file` < `config["providers"]` < `LLMClient(..., providers=...)` (shallow merge per provider name).
  - `roles`: `config["roles"]` < `LLMClient(..., roles=...)` (replace per role name).
- **`defaults`** (optional `dict`):
  - `call_timeout_s`: optional `int` strictly in `[1, 180]` (fallback timeout when a provider omits `timeout_s`; non-int/`bool`/out-of-range raises `ConfigError`).
  - `params`: optional `dict` of default request body parameters applied to all slots before `slot.params` and runtime `params` (must not contain `tools`/`tool_choice`).
- **`providers.<name>`**:
  - `base_url`: required non-empty `str` (exact full endpoint URL including path such as `/chat/completions`; `.strip()` only, no path concatenation — do not pass a `/v1`-only prefix).
  - `auth_mode`: optional `str`, `"bearer"` only (default `"bearer"`, kept as an explicit extension point for future auth schemes; any other value raises `ConfigError`).
  - `secret_names`: required non-empty `list[str]`.
  - `headers`: optional plaintext `dict[str, str]` (non-empty keys/values validated at init/call; placed above `Content-Type` and below `Authorization: Bearer ...`, never overrides `Authorization`).
  - `timeout_s`: optional `int` strictly in `[1, 180]` (non-int/`bool`/out-of-range raises `ConfigError`; no silent clamp). Fallback chain: `provider.timeout_s` -> `defaults.call_timeout_s` -> `$LLM_CALL_TIMEOUT_S` -> `$NEX_CALL_TIMEOUT_S` -> `90`.
  - `retry_on_transient`: optional `bool` (default `True`). Set `False` for gateways that already retry internally.
  - `max_concurrency`: optional positive `int` (`>= 1`, non-`bool`). Limits concurrent in-flight requests across threads (FIFO) and processes (`fcntl.flock` under `$LLM_LOCK_DIR`, default `tempfile.gettempdir()/llm_client_locks`), keyed by SHA-256 of `base_url` + sorted resolved secrets.
- **`roles.<role>`**: Non-empty `list` of slot dicts tried in array order:
  - `model`: required non-empty `str`.
  - `provider`: required `str` present in merged `providers`.
  - `tier`: required `"free"` | `"paid"`.
  - `name`: optional unique `str` within role (defaults to `f"slot_{idx}"`).
  - `params`: optional `dict` (merged as `defaults.params` < `slot.params` < runtime `params`; `None` values omitted from request body).
  - `max_concurrency`: optional positive `int` (`>= 1`, non-`bool`). Acquired before provider `max_concurrency` and released in reverse order; waiting shares `wall_deadline` (`WallTimeout` never triggers `slot_fallback`) and emits `slot_wait` when `waited_s > 0.1`. `call_end` includes `latency_s` and `tier`.

## 4. Secrets Resolution (`load_secrets`)
```python
load_secrets(secret_names: list[str], path: str | Path | None = None) -> list[str]
```
- **Exact match only**: No suffix scanning (`["KEY"]` never matches `KEY_0`).
- **Priority**: `os.environ` > explicit `path` > `$LLM_SECRETS_FILE` > `$NEX_SECRETS_FILE` > `~/.config/alice/secrets.md`.
- **Behavior**: Deduplicates preserving `secret_names` order; ignores empty/whitespace values; strips paired `'...'`/`"..."` and `export ` prefix in files. If `os.environ` satisfies all `secret_names`, disk is not touched. `OSError` on fallback file read is ignored.

## 5. Public API & Data Structures
```python
@dataclass(frozen=True)
class AttemptRecord:
    role: str; slot: str; provider: str; model: str; tier: str; key_index: int | None
    ok: bool; error_type: str | None; status_code: int | None
    reason: str | None; latency_s: float

@dataclass(frozen=True)
class CallResult:
    text: str; role: str; slot: str; provider: str; model: str; tier: str
    finish_reason: str | None; usage: dict[str, int] | None  # normalized; None if absent
    latency_s: float; key_index: int | None; attempts: tuple[AttemptRecord, ...]

@dataclass(frozen=True)
class SlotHandle:
    role: str; name: str; tier: str; model: str; provider: str
```
- **`LLMClient.__init__(config, *, providers=None, roles=None, free_only=False, call_cap=None, max_paid_calls=None, max_wall_s=None, on_event=None, secrets_path=None)`**:
  - Validates full config upfront -> `ConfigError`.
  - **Fail-closed paid cap**: If `not free_only` and any enabled slot has `tier == "paid"`, `max_paid_calls` must be provided (e.g. `0` or `N`), else `ConfigError`.
  - **Budget scopes & counting semantics**:
    - `max_wall_s`: **client-lifetime total wall-clock budget** starting at `__init__` (`self.t0 = time.monotonic()`), shared across all `invoke`/`invoke_slot` calls on this client instance (per-request HTTP timeout is `min(provider_timeout_s, remaining_wall_s)`).
    - `call_cap` & `max_paid_calls`: count **issued slot attempts** (`invoke_slot` calls), atomically checked and incremented pre-call under `self._lock`; does **not** double-count intra-slot key rotations (`401`/`402`/`429`) or transient retries.
  - Only validates providers referenced by enabled slots (`free_only=True` skips paid-only providers).
- **Invocation methods**:
  - `invoke_result(role, prompt=None, *, system=None, messages=None, params=None) -> CallResult` (thread-safe; preferred).
  - `invoke(role, prompt=None, *, system=None, messages=None, params=None) -> str` (wraps `invoke_result`, sets `self.last_result`).
  - `iter_slots(role) -> list[SlotHandle]` (filters `tier == "paid"` when `free_only=True`).
  - `invoke_slot(handle, prompt=None, *, system=None, messages=None, params=None) -> CallResult`.
  - `call(prompt=None, *, model, provider_cfg, system=None, messages=None, params=None, timeout_s=90, secrets_path=None, role="direct", start_key_index=0, ...) -> CallResult` (low-level stateless primitive; `provider_cfg` uses the exact same dict schema as `providers.<name>` in Section 3: `base_url`, `secret_names`, optional `auth_mode`, `headers`, `timeout_s`, `retry_on_transient`).
  - **Round-robin key start**: `LLMClient` tracks per-provider `_rr_cursors` under `self._lock`, passing `start_key_index` to `call()`. `key_index` always records the original 0-based index in `secrets`.
  - **Usage normalization**: Maps `input_tokens`->`prompt_tokens`, `output_tokens`->`completion_tokens`, auto-sums `total_tokens` if missing when both exist; preserves other int keys; returns `None` when absent.
  - Input rule: exactly one of `prompt` or non-empty `messages` must be passed (`ValueError` otherwise). `system` prepends `{"role": "system", "content": system}` when `messages` is used.
- **Utilities**: `scrub(text: str) -> str` redacts `Bearer ...`, `AIza...`, and credential key-value pairs.

## 6. Error Matrix & Guards
All exceptions inherit `LLMClientError` and carry `.attempts: tuple[AttemptRecord, ...]` and `.status_code: int | None`.
- **`ConfigError`**: invalid schema/config, missing keys, missing `max_paid_calls`, relative `providers_file` with `dict` config, `tools`/`tool_choice` in config.
- **`BadRequestError` (`400`, `422`)**: abort immediately; no key rotation, no slot fallback.
- **Key rotation (`401`, `402`, `429`)**: rotate immediately to next bearer key (`no sleep`, `paid_calls` counted once per slot attempt); if all keys fail -> `ProviderDown` -> slot fallback.
- **`ProviderDown` (unlisted `4xx` e.g. `403`/`404`/`418`/`451`, non-JSON, `>16 MiB` response body, all-keys-exhausted)**: immediate slot fallback (`no key rotation`, `no retry`); `status_code` recorded on `AttemptRecord` and `slot_fallback` event. Error bodies are capped at `512B` (`e.read(512)` with socket timeout `<= 2.0s`).
- **`ContentFilteredError(ProviderDown)`**: `finish_reason == "content_filter"` or non-empty `message.refusal` -> slot fallback.
- **`EmptyResponseError(ProviderDown)`**: empty/non-list `choices` or empty/whitespace `content` -> slot fallback. (`finish_reason == "length"` with non-empty `content` returns normally).
- **Transient (`408`, any `5xx` `500..599`, `OSError` incl. `ConnectionError` / `ConnectionResetError` / `BrokenPipeError` / `ssl.SSLError` / `TimeoutError` / `socket.timeout` / `URLError`, and `http.client.HTTPException`)**: if `retry_on_transient=True`, sleep `2s` and retry once on same key (aborts with `WallTimeout` if `remaining_wall_s <= 2.0`); if `False`, immediate `ProviderDown` -> slot fallback. Response bodies are read via `read1(4096)` (with `read()` fallback) under absolute `attempt_deadline` / `wall_deadline` (per-chunk socket `settimeout(rem)`), preventing chunked small-frame keepalive hangs, `IncompleteRead`, and mid-read `ConnectionResetError` / TLS disconnect leaks.
- **`CapHit` / `WallTimeout`**: atomic pre-call guard under `threading.Lock`, or `wall_deadline` expiry during open/read; abort immediately, no retry, no slot fallback. Attempt HTTP timeout = `min(provider_timeout_s, remaining_wall_s)`.

## 7. Events & Verification
- `on_event(event_name, **kw)`: emits `slot_wait(role, slot, waited_s)` (when concurrency wait `> 0.1s`), `call_start(role, slot, provider, model, tier)`, `call_end(role, slot, tier, ok, latency_s, tokens|error)`, `slot_fallback(role, from_slot, status_code, reason)`. `emit()` swallows callback exceptions (`try ... except Exception: pass`).
- Offline test suite: `python3 -m unittest discover -s tests -v`.
