# LLM_Client (`v2.1.0`) — Agent Integration Spec

> Machine-oriented contract for coding agents integrating `llm_client.py` into downstream Python projects. Human guide: `README.md`.

## 1. Core Invariants
- **Module**: `llm_client.py` (`__version__ == "2.1.0"`, `<= 950 LOC`), Python stdlib + sole dependency `requests>=2.32,<3` (`requirements.txt`; lazy-imported in transport, checked fail-loud in `preflight()`). Zero `urllib` transport, zero `google-genai` SDK. Pure-stdlib rollback anchor: Git tag `v2.0.0`.
- **Zero hardcoding**: No built-in models, URLs, vendors, gateway names, default timeouts (`90s`/`180s` removed), or personal secret paths. Callers own their `config/*.json`.
- **Non-Goals**: No SSE streaming (`stream=True` is used strictly for bounded HTTP body reading). No `surrogate` auth (`bearer` and `x-goog-api-key` only). No tool calling (`tools`/`tool_choice` raises `ConfigError` at init or `ValueError` at call time). No in-core concurrency/flock (`max_concurrency` removed; wrap externally if needed).

## 2. Downstream Integration
- **Install & Import**:
  - Dedicated venv / project (`QDII`, etc.): `pip install -r /path/to/LLM_Client/requirements.txt` (or add `requests>=2.32,<3` to project `requirements.txt`), then import via `sys.path` / `PYTHONPATH` or vendored `llm_client.py`.
  - Sibling-import runtime (`nex-next`, etc.): install `requests>=2.32,<3` into the caller's active Python runtime (`python3 -m pip install -r ../LLM_Client/requirements.txt`) before `from llm_client import LLMClient`.
- Each downstream repo maintains its own `config/*.json` (see `config/models.example.json`) and may reference a shared `providers.json` (see `config/providers.example.json`) via `"providers_file"`.
- Never mutate `config.json` at runtime. For ephemeral overrides, use `os.environ` or a temporary config file (`providers=`/`roles=` constructor overrides removed).

## 3. Config Schema (`schema_version: 1`, Strict Unknown-Key Rejection)
Any unknown key (including legacy `max_concurrency` and `retry_on_transient`) raises `ConfigError` on all envelope dicts (`config`, `providers_file`, `defaults`, `provider`, `slot`). `params` and `headers` remain passthrough-exempt.
- **Top-level `config`**: `{"schema_version", "providers_file", "providers", "defaults", "roles"}`.
  - If `config` is a file path, relative `providers_file` resolves against `config_path.parent` (never `cwd`). If `config` is a `dict`, relative `providers_file` raises `ConfigError`.
- **`providers_file`**: `{"schema_version", "providers"}` (`providers_file` < `config["providers"]` shallow merge per provider name).
- **`defaults`** (`{"call_timeout_s", "params", "max_retries", "retry_backoff_s", "max_retry_wait_s"}`):
  - `call_timeout_s`: optional finite `int | float > 0` (non-`bool`).
  - `params`: optional `dict` applied before `slot.params` and runtime `params` (must not contain `tools`/`tool_choice`; never injects `max_tokens`).
  - `max_retries`: optional `int >= 0` (default `1`; `0` disables retries).
  - `retry_backoff_s`: optional finite `int | float >= 0` (default `2.0`).
  - `max_retry_wait_s`: optional finite `int | float >= 0` (default `30.0`).
- **`providers.<name>`** (`{"base_url", "protocol", "auth_mode", "secret_names", "headers", "timeout_s", "max_retries", "retry_backoff_s", "max_retry_wait_s"}`):
  - `base_url`: required non-empty `str` (exact full endpoint URL; `.strip()` only, no path concatenation; e.g. `/v1beta/interactions` for Google Interactions).
  - `protocol`: optional `str`, `"openai_chat"` (default) or `"google_interactions"`.
  - `auth_mode`: optional `str`, `"bearer"` or `"x-goog-api-key"` (defaults to `"x-goog-api-key"` when `protocol == "google_interactions"`, else `"bearer"`).
  - `secret_names`: required non-empty `list[str]`.
  - `headers`: optional plaintext `dict[str, str]` (non-empty keys/values; strips both `Authorization` and `x-goog-api-key`).
  - `timeout_s`: optional finite `int | float > 0` (no `180` ceiling). Resolution order: `provider.timeout_s` > `defaults.call_timeout_s` > `$LLM_CALL_TIMEOUT_S` (`float`). If none is set -> `ConfigError` (checked in `preflight()` / `invoke_slot()`).
  - `max_retries`, `retry_backoff_s`, `max_retry_wait_s`: optional overrides of `defaults` (resolved via `is not None` so `0`/`0.0` are honored).
- **`roles.<role>`** (`{"name", "provider", "model", "tier", "params"}`): Non-empty `list` of slot dicts tried in array order.

## 4. Secrets Resolution (`load_secrets`)
```python
load_secrets(secret_names: list[str], path: str | Path | None = None) -> list[str]
```
- **Exact match only**: No suffix scanning (`["KEY"]` never matches `KEY_0`).
- **Priority**: `os.environ` > explicit `path` > `$LLM_SECRETS_FILE` > `None` (no implicit `~/.config/alice/secrets.md` or `NEX_*` fallback).
- **Behavior**: Deduplicates preserving `secret_names` order; ignores empty/whitespace values; strips paired `'...'`/`"..."` and `export ` prefix in files. If `os.environ` satisfies all `secret_names` or no file path is configured, disk is not touched. `OSError` on file read is ignored.

## 5. Public API & Data Structures
```python
@dataclass(frozen=True)
class AttemptRecord:
    role: str; slot: str; provider: str; model: str; tier: str; key_index: int | None
    ok: bool; error_type: str | None; status_code: int | None
    reason: str | None; latency_s: float
    usage_detail: dict[str, Any] | None = None; interaction_id: str | None = None; labels: dict[str, str] | None = None

@dataclass(frozen=True)
class CallResult:
    text: str; role: str; slot: str; provider: str; model: str; tier: str
    finish_reason: str | None; usage: dict[str, int] | None  # normalized; None if absent
    latency_s: float; key_index: int | None; attempts: tuple[AttemptRecord, ...]
    fingerprint: str | None = None; usage_detail: dict[str, Any] | None = None
    interaction_id: str | None = None; labels: dict[str, str] | None = None

@dataclass(frozen=True)
class SlotHandle:
    role: str; name: str; tier: str; model: str; provider: str

compute_fingerprint(model: str, messages: list[dict[str, Any]], params: dict[str, Any] | None = None) -> str
```
- **`LLMClient.__init__(config, *, free_only=False, call_cap=None, max_paid_calls=None, max_wall_s=None, on_event=None, secrets_path=None)`**:
  - Performs **pure static schema validation only** (no secret loading, no failing on unused roles in shared configs).
- **`client.preflight(roles: Iterable[str] | None = None) -> None`**:
  - Explicit fail-fast startup check for targeted `roles` (all roles if `None`; unknown role -> `ConfigError`).
  - Strictly isolates timeout, secret resolution, and fail-closed `max_paid_calls` checks to providers used by targeted roles only.
- **Dual fail-closed paid guard**: Both `preflight()` and `invoke_slot()` enforce `if is_paid and self.max_paid_calls is None: raise ConfigError(...)`.
- **Budget scopes & counting semantics**:
  - `max_wall_s`: **client-lifetime total wall-clock budget** starting at `__init__` (`self.t0 = time.monotonic()`), shared across all `invoke*` calls.
  - `call_cap` & `max_paid_calls`: count **logical `invoke_slot()` calls**, atomically checked and incremented pre-call under `self._lock`; intra-slot key rotations and retries are recorded in `attempts` without double-counting `calls`/`paid_calls`.
- **Invocation methods**:
  - `invoke_result(role, prompt=None, *, system=None, messages=None, params=None, labels=None) -> CallResult`
  - `invoke(role, prompt=None, *, system=None, messages=None, params=None, labels=None) -> str`
  - `iter_slots(role) -> list[SlotHandle]` (filters `tier == "paid"` when `free_only=True`)
  - `invoke_slot(handle, prompt=None, *, system=None, messages=None, params=None, labels=None) -> CallResult`
  - `call(prompt=None, *, model, provider_cfg, system=None, messages=None, params=None, timeout_s: float, secrets_path=None, role="direct", start_key_index=0, deadline=None, labels=None) -> CallResult` (`timeout_s` required; validates `provider_cfg` against allowed provider keys)

## 6. Consumer-Profile Matrix

| Consumer Profile | Typical Caller | Config Shape | Expected v2.1.0 Behavior |
| --- | --- | --- | --- |
| **Multi-Key Free Pool** | `nex-next` (`max_retries=0`) | Multi `secret_names`, `tier="free"`, `max_retries=0` | `401/402/429` rotates keys at 0s wait; exhausted keys -> `ProviderDown` slot fallback; zero retry sleep |
| **Single-Key Paid** | QDII `news_leg` | Single `secret_names`, `tier="paid"`, `max_paid_calls=2`, `max_retries>=1` | `429` honors `Retry-After` (int/HTTP-date) capped by `max_retry_wait_s` & `max_wall_s`; 1 logical `paid_calls`, all real HTTP attempts in `attempts` |
| **Mixed Shared Config** | QDII / multi-app | Shared `models.json` with multiple roles & providers | `__init__` ignores unused roles' keys; `preflight(["news_leg"])` validates only `news_leg` providers; missing `max_paid_calls` blocked in both `preflight()` and `invoke_slot()` |
| **Long Generation** | Reasoning / long-form | `timeout_s=300.5` (`float > 180`), `reasoning_effort` in `params`, no `max_tokens` | Accepted without `180` cap; `reasoning_effort` passed verbatim; `max_tokens` omitted from payload; `iter_content()` + `max_wall_s` still enforced |

## 7. Error Matrix & Events
All exceptions inherit `LLMClientError` and carry `.attempts: tuple[AttemptRecord, ...]` and `.status_code: int | None`.
- **`BadRequestError` (`400`, `422`)**: abort immediately; no key rotation, no slot fallback.
- **Auth failure (`401`, `402`)**: rotate immediately to next bearer key (`0s` wait; never retry same key); if all keys fail -> `ProviderDown` -> slot fallback.
- **Rate limit (`429`)**: in multi-key pools (`n_sec >= 2`), non-last keys rotate immediately at `0s` wait without consuming `max_retries`; on the last/single key, if retries remain (`attempt < max_retries`), sleep `min(retry_after_s if retry_after_s is not None else retry_backoff_s, max_retry_wait_s)` (honoring RFC 9110 integer seconds & HTTP-date; `WallTimeout` if `deadline - now <= wait_s`), then retry.
- **Transient (`408`, `500..599`, `requests.RequestException`, `OSError` incl. `ConnectionResetError`/`TimeoutError`, `http.client.HTTPException`)**: if retries remain, sleep `min(retry_backoff_s, max_retry_wait_s)` (respecting `deadline` -> `WallTimeout`), then retry; otherwise `ProviderDown` -> slot fallback.
- **Unlisted `4xx` / `ContentFilteredError` / `EmptyResponseError` / `>16 MiB` body**: immediate `ProviderDown` -> slot fallback.
- **Events**: `on_event(event_name, **kw)` emits `call_start`, `call_end`, `slot_fallback` (exception-isolated; `slot_wait` removed).
- **Offline test suite**: `python3 -W default -m unittest discover -s tests -v`.
