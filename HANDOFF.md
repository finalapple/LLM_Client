# LLM_Client — Maintenance Handoff (`v1.2.2`)

> **On-demand onboarding index for new maintenance sessions** (intentionally NOT named `AGENTS.md` to avoid auto-injection into unrelated contexts). Read this file first before touching code.

## 1. Current State
- **Version / Schema**: `__version__ = "1.2.2"` | `schema_version = 1`
- **Status**: **`fix/v1.2.2-conn-reset` in `CODE_REVIEW`** (`29/29` offline tests passing, including real loopback `HTTPServer` chunked socket tests and mid-read `ConnectionResetError` regression test).
- **Role**: Machine-wide, zero-dependency, thread-safe Python stdlib LLM calling & failover engine shared across downstream projects (`nex-next`, QDII, subtitle translation, reading guides, Horizon).
- **Non-Goals (v1.2)**: No streaming (`stream`/SSE), no Tool Calling (`tools`/`tool_choice` explicitly rejected), no `surrogate` auth (`bearer` only), no runtime mutation of `config.json`.

## 2. Repository Map
| File | Purpose | Sync Rule |
| :--- | :--- | :--- |
| `llm_client.py` | Core module (`AttemptRecord`, `CallResult`, `SlotHandle`, `LLMClientError` hierarchy, `scrub`, `load_secrets`, `call`, `LLMClient`) | Pure stdlib only; bump `__version__` on contract changes |
| `tests/test_llm_client.py` | Full offline unittest suite (`28` tests, mocked HTTP/env/paths + loopback `HTTPServer` chunked socket tests) | Must pass with zero network & zero real keys |
| `config/providers.example.json` | Placeholder shared provider catalog (`headers`, `retry_on_transient`, `secret_names`) | Keep placeholders only (`example.invalid`, no real keys/URLs) |
| `config/models.example.json` | Placeholder downstream project config referencing `providers_file` | Keep canonical `roles` array + `params` dict only |
| `INTEGRATION.md` | Dense English contract for downstream integration agents | Update whenever public API, schema, or error matrix changes |
| `README.md` | Human developer guide (Chinese) | Keep in sync with `INTEGRATION.md` |
| `CHANGELOG.md` | Version history & breaking-change notes (`Keep a Changelog`) | Update on every version bump (`__version__`) |
| `IMPLEMENTATION_PLAN.md` | Detailed v1.1 architecture spec & acceptance criteria | Historical design Spec of record |
| `COLLAB.md` | Gitignored Architect/Builder blackboard (`<= 1500` chars) | Ephemeral workflow state; never commit |

## 3. Verification Command
```bash
python3 -m unittest discover -s tests -v
```
Expected: `28/28 OK` in `< 3s` (works inside strict sandboxes where `~/.config/alice/secrets.md` is unreadable).

## 4. Non-Negotiable Invariants
1. **Zero hardcoding & zero 3rd-party deps**: No built-in models, real URLs, vendor/gateway names, or `max_tokens` defaults.
2. **Explicit secrets, env-first**: `load_secrets()` matches exact `secret_names` only (NEVER suffix-scan, to prevent paid keys leaking into free pools). Priority: `os.environ` > `secrets_path` > `$LLM_SECRETS_FILE` > `$NEX_SECRETS_FILE` > `~/.config/alice/secrets.md`. Skip disk if `os.environ` satisfies all keys.
3. **Fail-closed guards**: `max_paid_calls` is mandatory when any enabled `paid` slot exists; `timeout_s` / `defaults.call_timeout_s` must be `int` (non-`bool`) in `[1, 180]` (no silent clamp); `base_url` must be a full endpoint URL (`.strip()` only, no path concatenation); relative `providers_file` resolves against `config_path.parent` (rejected on `dict` configs).
4. **Error, usage & budget semantics**: `400`/`422` abort (`BadRequestError`); `401`/`402`/`429` rotate key immediately (per-provider round-robin start under `self._lock`, no double-counting `calls`/`paid_calls`); `408`/`5xx`/network retry once if `retry_on_transient=True`; unlisted `4xx` (`403`/`404`/etc.) fall back immediately with `status_code`; empty `choices` raises `EmptyResponseError`; `usage` normalizes `input_tokens`/`output_tokens` and auto-sums `total_tokens` (`None` when absent). `max_wall_s` is client-lifetime total budget from `__init__`; `_read_bounded` enforces absolute `attempt_deadline`/`wall_deadline` (`4096B` chunks, `16 MiB` max body, `512B` error body, `WallTimeout` penetrates directly without retry/fallback). `emit()` swallows callback exceptions.
5. **Ephemeral trials**: Test new keys via `os.environ`; test new providers/models via `LLMClient(config, providers=..., roles=...)` in-memory overrides.

## 5. Next Steps / Roadmap
- [x] **[P0 Bug — v1.2.2 Fixed]** Mid-read `ConnectionResetError` / `ssl.SSLError` leak: `_send_with_retry()` (`llm_client.py:487`) now catches `(OSError, http.client.HTTPException)` uniformly, preserving `WallTimeout` penetration and transient retry -> `ProviderDown` fallback (`29/29` tests OK).
- [x] **[P0 Bug — v1.2.1 Fixed]** Chunked small-frame keepalive hang & `IncompleteRead` leak: `_read_bounded()` now uses `read1(4096)` (with `MagicMock`-safe fallback to `read`), `_send_with_retry()` catches `http.client.HTTPException`, and 3 real loopback `HTTPServer` chunked tests verify `timeout_s`, `max_wall_s`, and `IncompleteRead`.
- [x] **[P0 Bug — v1.2.0 Fixed]** `resp.read()` in `_send_with_retry` has no absolute deadline: replaced with `_read_bounded` (`4096B` chunks, dynamic raw socket `settimeout`, `16 MiB` cap, direct `WallTimeout` penetration), bounded `HTTPError.read(512)`, and slow-heartbeat unit tests.
- [x] Merge `feat/v1.0-llm-client` into `main` (v1.1.0 freeze).
- [ ] Downstream integration: migrate `nex-next` (`nex_next.py`) to import `LLMClient` (note: ensure `base_url` includes full `/chat/completions`, not `/v1`-only prefix).
- [ ] Downstream integration: wire QDII (concurrent `invoke_result`), reading guides, and Horizon (`free_only=True`).
- [ ] Future `v1.2+` (only when a real downstream needs it): full Tool Calling (`tools` + `tool_calls` protocol).
