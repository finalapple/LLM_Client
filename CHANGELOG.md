# Changelog

All notable changes to `LLM_Client` are documented in this file.

## [Unreleased]

### Added
- **`batch_client.py`**: Gemini Batch API inline client (50% cost, non-urgent jobs: weekly/monthly review + backtest drafting; QDII daily stays Standard). `service_tier` (flex/priority) passthrough tested for `google_interactions`.
- **`cache_control` passthrough documented/tested for `google_interactions`**: set slot `params.cache_control={"mode":"off"}` to opt out of Gemini 4 implicit cache writes (paid 1.25x from 2027-01-12); pass on every request, not inherited.

## [2.1.0] - 2026-12-17

### Added
- **Mature `requests` HTTP transport (`requirements.txt`: `requests>=2.32,<3`)**: Replaced `urllib.request`/`urllib.error` with lazy-imported thread-local `requests.Session` + `HTTPAdapter(max_retries=0)`, `allow_redirects=False` (3xx treated as non-retryable `ProviderDown`), `stream=True` bounded chunked reading (`4096B` chunks, `16 MiB` max, per-chunk `sock.settimeout(rem)` on `resp.raw._fp.fp.raw._sock`), bounded `512B` error reading, and `x-goog-api-key` redaction in `scrub()`.
- **Native `protocol: "google_interactions"` REST adapter** (zero SDK): Supports `auth_mode: "x-goog-api-key"` (default for `google_interactions`) / `"bearer"`, `system_instruction` + `Step` array (`user_input` / `model_output`), `store=True` default, `reasoning_effort` -> `generation_config.thinking_level`, `max_tokens`/`max_output_tokens`, `stop`/`stop_sequences`, `seed`, `thinking_summaries`, `response_format` (`json_schema` / `json_object` / `text`), silent omission of `temperature`/`top_p`/`top_k`, fail-fast `BadRequestError` on unsupported params/roles, `labels` normalization (with `""` values allowed, invalid/digit-leading keys rejected fail-fast), and parsing of `id` -> `interaction_id`, `status` -> `finish_reason`, `steps` (`model_output` text) / `output_text`, and `usage_detail` + canonical `usage`.
- **Content-only `compute_fingerprint(model, messages, params)` & ledger enrichment**: Appended optional `= None` fields (`usage_detail`, `interaction_id`, `labels` on `AttemptRecord`; `fingerprint`, `usage_detail`, `interaction_id`, `labels` on `CallResult`) and optional `labels` parameter on `invoke`, `invoke_result`, `invoke_slot`, and `call`.
- **Fail-loud `preflight()` dependency check**: Raises `ConfigError` with install hint if `requests` is not installed.

### Changed
- **Version**: Bumped `__version__` to `"2.1.0"` (`schema_version` remains `1`; 100% backward-compatible with `v2.0.0` contracts; pure-stdlib rollback anchor tagged at `v2.0.0`).

---

## [2.0.0] - 2026-12-16

### Breaking Changes
- **Removed `max_concurrency` & `fcntl.flock` concurrency control**: Deleted `max_concurrency` config keys on `providers` and `roles.<role>[i]`, cross-process `fcntl.flock` lock files, in-process FIFO queues, and the `slot_wait` event. Downstream callers requiring concurrency limits should wrap `invoke*` externally.
- **Removed `LLMClient(..., providers=..., roles=...)` constructor overrides**: Use a temp config file or `os.environ` for ephemeral overrides.
- **Removed `NEX_*` & `~/.config/alice/secrets.md` implicit fallback**: Deleted `NEX_SECRETS_FILE`, `NEX_CALL_TIMEOUT_S`, and implicit `~/.config/alice/secrets.md` lookup. `_resolve_secrets_path()` returns `Path | None` (`secrets_path` > `$LLM_SECRETS_FILE` > `None` env-only).
- **Removed `retry_on_transient`**: Replaced by `max_retries` (default `1`; set `0` to disable), `retry_backoff_s` (default `2.0`), and `max_retry_wait_s` (default `30.0`) on `defaults` and `providers.<name>`.
- **Removed hardcoded `90s` timeout fallback & `180s` ceiling**: Timeout is now required business policy (`provider.timeout_s` > `defaults.call_timeout_s` > `$LLM_CALL_TIMEOUT_S` parsed as `float`), accepting any finite `float > 0` (`ConfigError` if unset). `call(..., timeout_s: float)` now requires `timeout_s` with no default.
- **Strict config schema (`ConfigError` on unknown keys)**: Unknown keys on top-level `config`, `providers_file`, `defaults`, `providers.<name>` (including `call(provider_cfg=...)`), and `roles.<role>[i]` (including legacy `max_concurrency` and `retry_on_transient`) raise `ConfigError`. `params` and `headers` remain passthrough-exempt.
- **Lazy `LLMClient.__init__` + explicit `preflight(roles=None)`**: `__init__` performs pure static schema validation only (never loads secrets or fails on unused roles in shared configs). Call `client.preflight(roles=...)` for fail-fast validation of timeout, secrets, and `max_paid_calls` on target roles only.

### Added
- **Unified RFC 9110 `Retry-After` retry & key-rotation engine (`_execute_slot_http`)**: Shared by `invoke_slot()` and stateless `call()`. In multi-key pools, `429` rotates non-last keys at `0s` wait without consuming `max_retries`; on the last/single key, `429` honors `Retry-After` (integer seconds or HTTP-date, fallback `retry_backoff_s`) capped by `max_retry_wait_s` and `max_wall_s`. `408`/`5xx`/`OSError`/`http.client.HTTPException` retry up to `max_retries` with `min(retry_backoff_s, max_retry_wait_s)`.
- **Dual fail-closed `max_paid_calls` guard**: Enforced in both `preflight()` (target roles) and `invoke_slot()`.
- **4 Consumer-Profile contract tests** in `tests/test_llm_client.py` (`TestV20UniversalCore`).

### Changed
- **Version**: Bumped `__version__` to `"2.0.0"` (`schema_version` remains `1`; `llm_client.py` slimmed to 840 LOC across 3 orthogonal sections: Protocol Transport, Policy Router, Config & Secret Adapter).

---

## [1.3.0] - 2026-12-09

### Added
- **Slot & provider `max_concurrency` control**: Optional positive integer (`>= 1`, non-`bool`) on `providers.<name>` and `roles.<role>[i]` (`ConfigError` on invalid values). Enforces in-process FIFO queueing (`threading.Condition` + `collections.deque`) and cross-process `fcntl.flock` lock pools under `$LLM_LOCK_DIR` (default `tempfile.gettempdir()/llm_client_locks`, `0o700`) keyed by truncated SHA-256 of resolved secrets (`p_`/`s_` prefix), with `50ms + 0~30ms` jittered backoff (capped at `150ms`).
- **Budget & deadline safety**: Concurrency waits share `wall_deadline` (`WallTimeout` never triggers `slot_fallback`), and `calls`/`paid_calls` are incremented only after acquiring permits.
- **Observability**: Emits `slot_wait(role, slot, waited_s)` when `waited_s > 0.1`, and includes `latency_s` and `tier` on `call_end` events.

### Changed
- **Version**: Bumped `__version__` to `"1.3.0"` (`schema_version` remains `1`, zero breaking API/schema changes).

---

## [1.2.2] - 2026-12-09

### Fixed
- **P0: Unified `OSError` catch in `_send_with_retry()`**: Simplified the network exception tuple in `_send_with_retry()` (`llm_client.py:487`) to `except (OSError, http.client.HTTPException) as e:`. Covers `ConnectionResetError`, `ConnectionError`, `BrokenPipeError`, `ConnectionAbortedError`, `ssl.SSLError`, `TimeoutError`, `socket.timeout`, and `urllib.error.URLError` during mid-read socket/TLS disconnects (preserving `WallTimeout` penetration on `deadline` expiry and transient retry -> `ProviderDown` slot fallback).

### Changed
- **Version**: Bumped `__version__` to `"1.2.2"` (`schema_version` remains `1`, zero breaking API/schema changes).

---

## [1.2.1] - 2026-12-08

### Fixed
- **P0: Chunked keepalive `read1()` fix in `_read_bounded()`**: Switched chunk reads from `resp.read(4096)` to `resp.read1(4096)` (when `read1` is defined on the response class/instance, falling back to `resp.read` for mocks). Prevents CPython `HTTPResponse.read(4096)` from blocking inside `readinto(bytearray(4096))` when upstream sends small (~25B) `Transfer-Encoding: chunked` keepalive frames, allowing `sock.settimeout(rem)` and `resp.close()` to enforce `timeout_s` and `max_wall_s` immediately.
- **`http.client.HTTPException` catch in `_send_with_retry()`**: Imported `http.client` and added `http.client.HTTPException` (e.g. `IncompleteRead`) to the network exception tuple so mid-chunk disconnects convert cleanly into `ProviderDown` (or `WallTimeout` if `deadline` expired) instead of leaking raw stdlib exceptions.

### Changed
- **Version**: Bumped `__version__` to `"1.2.1"` (`schema_version` remains `1`, zero breaking API/schema changes).

---

## [1.2.0] - 2026-12-08

### Fixed
- **P0: Absolute-deadline bounded response reading (`_read_bounded`)**: Replaced unbounded `resp.read()` with chunked `resp.read(4096)` under absolute `attempt_deadline` and `wall_deadline`, dynamically tightening raw socket `settimeout(rem)` per chunk (with graceful fallback for mocked responses) and calling `resp.close()` on expiry. Prevents 1-byte heartbeats from resetting socket inactivity timeouts and hanging past `timeout_s` / `max_wall_s`.
- **Direct `WallTimeout` penetration**: Expiry of `wall_deadline` (during `open`, chunked read, or socket timeout) now raises `WallTimeout` directly with full `attempts` history, never triggering transient retry or slot fallback; per-attempt `timeout_s` expiry continues to raise `TimeoutError` -> `ProviderDown`.
- **Bounded `HTTPError` read**: Capped error body reads to `e.read(512)` with `e.fp` socket timeout shrunk to `min(rem, 2.0)` (skipped if `wall_deadline` already expired) and explicit `e.close()`.

### Added
- **Response body cap (`max_bytes = 16 MiB`)**: Responses exceeding `16 MiB` are closed immediately and raise `ProviderDown` to trigger slot fallback.

### Changed
- **Minimal atomic refactor**: Extracted pure `_parse_chat_response()` from `_send_with_retry()` and promoted `_OPENER` to a module-level constant.
- **Version**: Bumped `__version__` to `"1.2.0"` (`schema_version` remains `1`, zero breaking API/schema changes).

---

## [1.1.0] - 2026-12-08

### Added
- **Per-provider round-robin key rotation**: `LLMClient` tracks `_rr_cursors` under `self._lock` and passes `start_key_index` to `call()`, evenly distributing requests across `secret_names` while preserving original 0-based `key_index` in `AttemptRecord` and `CallResult`.
- **Custom plaintext `headers`**: Optional `providers.<name>.headers` (`dict[str, str]`), validated for non-empty string keys/values at `__init__` and `call()`. Applied above default `Content-Type` and never overrides `Authorization` (case-insensitive).
- **`role` tracking**: Added `role: str` to `AttemptRecord` and `CallResult` (defaults to `"direct"` in standalone `call()`).
- **`usage` normalization**: Maps `input_tokens` -> `prompt_tokens` and `output_tokens` -> `completion_tokens`, auto-sums `total_tokens` when both exist and `total_tokens` is omitted, preserves other integer keys, and returns `None` when `usage` is absent.

### Changed
- **HTTP status & empty choices handling**:
  - `408` and all `5xx` (`500..599`) are treated as transient (`ProviderDown` with 1 retry when `retry_on_transient=True`).
  - Unlisted `4xx` codes (in addition to `403`/`404`) fall back immediately as `ProviderDown` with `status_code` recorded (no retry, no key rotation).
  - Empty or invalid `choices` (`choices: []`, non-list, or non-dict `choices[0]`) raises `EmptyResponseError` and triggers slot fallback.
- **Strict timeout validation (Breaking)**: `providers.<name>.timeout_s` and `defaults.call_timeout_s` must be `int` (non-`bool`) in `1..180`; out-of-range or invalid values now raise `ConfigError` at `__init__` instead of silently clamping.
- **`emit()` exception isolation**: Callback exceptions in `on_event` are caught and ignored so telemetry failures never abort LLM calls.
- **Docs & templates**: Split human guide (`README.md`) and agent contract (`INTEGRATION.md`), added `HANDOFF.md` and `CHANGELOG.md`, and updated `config/providers.example.json` with `headers` example.

### Removed
- **`surrogate` auth mode (Breaking)**: Removed `auth_mode="surrogate"`, `credential_name`, and lazy `dynamic_credentials` import. Only `auth_mode="bearer"` is supported; any other value raises `ConfigError`.

---

## [1.0.0] - 2026-12-08

### Added
- Initial standalone, zero-dependency, thread-safe Python stdlib engine (`llm_client.py`) with `schema_version: 1`.
- `LLMClient` with `invoke_result`, `invoke`, `iter_slots`, `invoke_slot`, `call`, `load_secrets`, `scrub`, `SlotHandle`, `CallResult`, `AttemptRecord`, and `LLMClientError` hierarchy.
- Explicit exact-match `load_secrets` (env-first, skips disk when satisfied, `OSError`-tolerant fallback).
- Relative `providers_file` resolution against `config_path.parent` (rejected on `dict` configs) and in-memory `providers=` / `roles=` overrides.
- Fail-closed `max_paid_calls`, `call_cap`, client-lifetime `max_wall_s`, `tools`/`tool_choice` non-goal guard, and 13 offline unit tests.
