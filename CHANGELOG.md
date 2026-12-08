# Changelog

All notable changes to `LLM_Client` are documented in this file.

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
