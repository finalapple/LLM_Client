"""Standalone, zero-dependency, thread-safe LLM calling & failover kernel (v2.0)."""
from __future__ import annotations

from dataclasses import dataclass
import datetime
from email.utils import parsedate_to_datetime
import http.client
import json
import math
import os
from pathlib import Path
import re
import socket
import threading
import time
from typing import Any, Callable, Iterable
import urllib.error
import urllib.request

__version__ = "2.0.0"

_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
_READ_CHUNK_BYTES = 4096
_ERROR_READ_BYTES = 512
ROTATE_KEY_CODES = frozenset({401, 402, 429})
ABORT_CODES = frozenset({400, 422})
_FORBIDDEN_PARAMS = frozenset({"tools", "tool_choice"})

_ALLOWED_CONFIG_KEYS = frozenset({"schema_version", "providers_file", "providers", "defaults", "roles"})
_ALLOWED_PF_KEYS = frozenset({"schema_version", "providers"})
_ALLOWED_DEFAULTS_KEYS = frozenset({"call_timeout_s", "params", "max_retries", "retry_backoff_s", "max_retry_wait_s"})
_ALLOWED_PROVIDER_KEYS = frozenset({
    "base_url", "auth_mode", "secret_names", "headers",
    "timeout_s", "max_retries", "retry_backoff_s", "max_retry_wait_s",
})
_ALLOWED_SLOT_KEYS = frozenset({"name", "provider", "model", "tier", "params"})


@dataclass(frozen=True)
class AttemptRecord:
    role: str
    slot: str
    provider: str
    model: str
    tier: str
    key_index: int | None
    ok: bool
    error_type: str | None
    status_code: int | None
    reason: str | None
    latency_s: float


@dataclass(frozen=True)
class CallResult:
    text: str
    role: str
    slot: str
    provider: str
    model: str
    tier: str
    finish_reason: str | None
    usage: dict[str, int] | None
    latency_s: float
    key_index: int | None
    attempts: tuple[AttemptRecord, ...]


@dataclass(frozen=True)
class SlotHandle:
    role: str
    name: str
    tier: str
    model: str
    provider: str


class LLMClientError(Exception):
    """Base error for all LLMClient failures, carrying full attempt history."""

    def __init__(self, message: str = "", *, attempts: tuple[AttemptRecord, ...] = (), status_code: int | None = None) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.status_code = status_code


class ConfigError(LLMClientError):
    """Invalid configuration, missing secrets, or fail-closed guard violation."""

class BadRequestError(LLMClientError):
    """Terminal 400/422 client payload error; aborts without key/slot fallback."""

class ProviderDown(LLMClientError):
    """Slot unavailable; triggers slot fallback or surfaces after all slots fail."""

class ContentFilteredError(ProviderDown):
    """Provider refused or filtered content; triggers slot fallback."""

class EmptyResponseError(ProviderDown):
    """Provider returned empty or whitespace-only content; triggers slot fallback."""

class CapHit(LLMClientError):
    """Terminal call_cap or max_paid_calls hit; aborts without slot fallback."""

class WallTimeout(LLMClientError):
    """Terminal max_wall_s timeout; aborts without slot fallback."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(newurl, code, f"Redirect {code} disallowed", headers, fp)


_OPENER = urllib.request.build_opener(_NoRedirect())


def scrub(text: str) -> str:
    """Redact bearer tokens, API keys, and credential fields from text."""
    text = re.sub(r"(?i)(bearer\s+)([A-Za-z0-9._\-+/=]{8,})", r"\1[REDACTED]", text)
    text = re.sub(r"AIza[0-9A-Za-z_\-]{16,}", "[REDACTED]", text)
    return re.sub(
        r"(?i)((?:api[_-]?key|secret|token|password|authorization)[\"']?\s*[:=]\s*[\"']?)([A-Za-z0-9._\-+/=]{12,})",
        r"\1[REDACTED]",
        text,
    )


# ---------------------------------------------------------------------------
# Section 1: Protocol Transport
# ---------------------------------------------------------------------------


def _safe_close(obj: Any) -> None:
    try:
        obj.close()
    except Exception:
        pass


def _set_sock_timeout(fp: Any, timeout_s: float) -> None:
    """Best-effort raw socket timeout update; no-op for mocks."""
    inner = getattr(fp, "fp", None) or fp
    raw = getattr(inner, "raw", None)
    sock = getattr(raw, "_sock", None) if raw is not None else None
    if sock is not None and hasattr(sock, "settimeout"):
        try:
            sock.settimeout(timeout_s)
        except OSError:
            pass


def _parse_usage(raw_usage: Any) -> dict[str, int] | None:
    if not isinstance(raw_usage, dict):
        return None
    parsed = {
        str(k): int(v) for k, v in raw_usage.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    if "prompt_tokens" not in parsed and "input_tokens" in parsed:
        parsed["prompt_tokens"] = parsed.pop("input_tokens")
    if "completion_tokens" not in parsed and "output_tokens" in parsed:
        parsed["completion_tokens"] = parsed.pop("output_tokens")
    if "total_tokens" not in parsed and "prompt_tokens" in parsed and "completion_tokens" in parsed:
        parsed["total_tokens"] = parsed["prompt_tokens"] + parsed["completion_tokens"]
    return parsed or None


def _attempt_timeout(timeout_s: float, deadline: float | None, attempts: list[AttemptRecord]) -> float:
    if deadline is None:
        return float(timeout_s)
    rem = deadline - time.monotonic()
    if rem <= 0:
        raise WallTimeout("Exceeded max_wall_s", attempts=tuple(attempts))
    return min(float(timeout_s), rem)


def _read_bounded(
    resp: Any, attempt_deadline: float, wall_deadline: float | None, max_bytes: int = _MAX_RESPONSE_BYTES
) -> bytes:
    """Read response body in chunks under absolute attempt/wall deadlines and byte cap."""
    chunks: list[bytes] = []
    total = 0
    read_fn = resp.read1 if (callable(getattr(type(resp), "read1", None)) or "read1" in getattr(resp, "__dict__", ())) else resp.read
    while True:
        now = time.monotonic()
        rem = attempt_deadline - now
        if rem <= 0:
            _safe_close(resp)
            if wall_deadline is not None and now >= wall_deadline:
                raise WallTimeout("Exceeded max_wall_s")
            raise TimeoutError("Exceeded attempt timeout_s")
        _set_sock_timeout(resp, rem)
        try:
            chunk = read_fn(_READ_CHUNK_BYTES)
        except (TimeoutError, socket.timeout) as exc:
            _safe_close(resp)
            if wall_deadline is not None and time.monotonic() >= wall_deadline:
                raise WallTimeout("Exceeded max_wall_s") from exc
            raise
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            _safe_close(resp)
            raise ProviderDown("Response body exceeded max_bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def _parse_chat_response(raw_bytes: bytes) -> tuple[str, str | None, dict[str, int] | None]:
    """Decode and validate an OpenAI-compatible chat completion JSON payload."""
    try:
        raw = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    except ValueError as e:
        raise ProviderDown(f"Invalid JSON response: {scrub(str(e))}", status_code=200) from e

    choices = raw.get("choices") if isinstance(raw, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise EmptyResponseError("Empty or invalid choices in response", status_code=200)

    choice = choices[0]
    msg = choice.get("message") or {}
    if not isinstance(msg, dict):
        msg = {}
    finish = choice.get("finish_reason")
    refusal = msg.get("refusal")
    content = msg.get("content")
    text = content if isinstance(content, str) else ""
    if finish == "content_filter" or (isinstance(refusal, str) and refusal.strip()):
        raise ContentFilteredError(f"Content filtered/refused (finish_reason={finish})", status_code=200)
    if not text.strip():
        raise EmptyResponseError(f"Empty content (finish_reason={finish})", status_code=200)
    return text, finish, _parse_usage(raw.get("usage"))


def _parse_retry_after(header_val: str | None) -> float | None:
    """Parse RFC 9110 Retry-After (integer seconds or HTTP-date); None if invalid."""
    if not isinstance(header_val, str) or not header_val.strip():
        return None
    s = header_val.strip()
    if s.isascii() and s.isdigit():
        return float(int(s))
    try:
        dt = parsedate_to_datetime(s)
    except (TypeError, ValueError, OverflowError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return max(0.0, (dt - datetime.datetime.now(datetime.timezone.utc)).total_seconds())


def _send_once(
    opener: urllib.request.OpenerDirector, base_url: str, data: bytes, headers: dict[str, str],
    timeout_s: float, deadline: float | None, role: str, slot_name: str, provider_name: str,
    model: str, tier: str, key_index: int | None, attempts: list[AttemptRecord],
) -> tuple[CallResult | None, dict[str, Any] | None]:
    """Execute one stateless HTTP POST and normalize failures into protocol signals."""
    def _rec(ok: bool, etype: str | None, code: int | None, reason: str | None, lat: float) -> None:
        attempts.append(AttemptRecord(role, slot_name, provider_name, model, tier, key_index, ok, etype, code, reason, lat))

    cur_timeout = _attempt_timeout(timeout_s, deadline, attempts)
    req = urllib.request.Request(base_url, data=data, headers=headers, method="POST")
    t0 = time.monotonic()
    attempt_deadline = min(t0 + float(timeout_s), deadline) if deadline is not None else t0 + float(timeout_s)
    try:
        with opener.open(req, timeout=cur_timeout) as resp:
            raw_bytes = _read_bounded(resp, attempt_deadline, deadline)
        latency = round(time.monotonic() - t0, 4)
        text, finish, usage = _parse_chat_response(raw_bytes)
        _rec(True, None, 200, None, latency)
        return CallResult(
            text=text, role=role, slot=slot_name, provider=provider_name, model=model, tier=tier,
            finish_reason=finish, usage=usage, latency_s=latency, key_index=key_index, attempts=tuple(attempts),
        ), None

    except WallTimeout as e:
        _rec(False, "WallTimeout", None, str(e), round(time.monotonic() - t0, 4))
        raise WallTimeout(str(e), attempts=tuple(attempts)) from e
    except ProviderDown as e:
        _rec(False, type(e).__name__, 200, str(e), round(time.monotonic() - t0, 4))
        raise type(e)(str(e), attempts=tuple(attempts), status_code=200) from e
    except urllib.error.HTTPError as e:
        latency = round(time.monotonic() - t0, 4)
        retry_after_s = _parse_retry_after(e.headers.get("Retry-After") if e.headers else None)
        body_snip = ""
        try:
            rem = (deadline - time.monotonic()) if deadline is not None else float(timeout_s)
            if deadline is None or rem > 0:
                _set_sock_timeout(getattr(e, "fp", None), min(max(rem, 0.05), 2.0))
                raw_b = e.read(_ERROR_READ_BYTES)
                if raw_b:
                    body_snip = f" | {scrub(raw_b[:300].decode('utf-8', errors='replace'))}"
        except Exception:
            pass
        finally:
            _safe_close(e)
        reason = f"HTTP {e.code}: {scrub(e.reason or '')}{body_snip}"
        if e.code in ABORT_CODES:
            _rec(False, "BadRequestError", e.code, reason, latency)
            raise BadRequestError(reason, attempts=tuple(attempts), status_code=e.code) from e
        auth_failed = e.code in (401, 402)
        retryable = e.code == 429 or e.code == 408 or (500 <= e.code < 600)
        _rec(False, "RotateKey" if auth_failed else "ProviderDown", e.code, reason, latency)
        return None, {
            "retryable": retryable, "auth_failed": auth_failed,
            "retry_after_s": retry_after_s, "status_code": e.code, "reason": reason,
        }
    except (OSError, http.client.HTTPException) as e:
        latency = round(time.monotonic() - t0, 4)
        if deadline is not None and time.monotonic() >= deadline:
            _rec(False, "WallTimeout", None, "Exceeded max_wall_s", latency)
            raise WallTimeout("Exceeded max_wall_s", attempts=tuple(attempts)) from e
        reason = f"Net/timeout: {scrub(str(e))}"
        _rec(False, "ProviderDown", None, reason, latency)
        return None, {"retryable": True, "auth_failed": False, "retry_after_s": None, "status_code": None, "reason": reason}


# ---------------------------------------------------------------------------
# Section 2: Policy Router
# ---------------------------------------------------------------------------


def _execute_slot_http(
    base_url: str, data: bytes, base_headers: dict[str, str], secrets: list[str],
    timeout_s: float, max_retries: int, retry_backoff_s: float, max_retry_wait_s: float,
    deadline: float | None, role: str, slot_name: str, provider_name: str,
    model: str, tier: str, start_key_index: int = 0,
) -> CallResult:
    """Unified key-rotation and config-driven retry engine shared by invoke_slot & call."""
    n_sec = len(secrets)
    start = start_key_index % n_sec
    attempts: list[AttemptRecord] = []
    last_err = ""
    last_code: int | None = None

    for offset in range(n_sec):
        idx = (start + offset) % n_sec
        is_last_key = offset == n_sec - 1
        hdrs = {**base_headers, "Authorization": f"Bearer {secrets[idx]}"}
        for attempt in range(max_retries + 1):
            res, sig = _send_once(
                _OPENER, base_url, data, hdrs, timeout_s, deadline,
                role, slot_name, provider_name, model, tier, idx, attempts,
            )
            if res is not None:
                return res
            assert sig is not None
            last_err, last_code = sig["reason"], sig["status_code"]

            if sig["auth_failed"] or (last_code == 429 and not is_last_key):
                break
            if sig["retryable"] and attempt < max_retries:
                raw_wait = sig["retry_after_s"] if (last_code == 429 and sig["retry_after_s"] is not None) else retry_backoff_s
                wait_s = min(raw_wait, max_retry_wait_s)
                if deadline is not None and (deadline - time.monotonic()) <= wait_s:
                    raise WallTimeout("Insufficient wall time for retry", attempts=tuple(attempts))
                if wait_s > 0:
                    time.sleep(wait_s)
                continue
            raise ProviderDown(last_err, attempts=tuple(attempts), status_code=last_code)

    raise ProviderDown(last_err, attempts=tuple(attempts), status_code=last_code)


def _build_payload(
    model: str, msgs: list[dict[str, Any]], merged_params: dict[str, Any], custom_headers: dict[str, str],
) -> tuple[bytes, dict[str, str]]:
    body: dict[str, Any] = {"model": model, "messages": msgs}
    for k, v in merged_params.items():
        if v is not None:
            body[k] = v
    base_headers: dict[str, str] = {"Content-Type": "application/json"}
    for k, v in custom_headers.items():
        if k.lower() != "authorization":
            base_headers[k] = v
    return json.dumps(body).encode("utf-8"), base_headers


# ---------------------------------------------------------------------------
# Section 3: Config & Secret Adapter
# ---------------------------------------------------------------------------


def _check_unknown_keys(d: dict[str, Any], allowed: frozenset[str], ctx: str) -> None:
    unknown = sorted(set(d.keys()) - allowed)
    if unknown:
        raise ConfigError(f"Unknown key(s) in {ctx}: {', '.join(unknown)}")


def _resolve_secrets_path(path: str | Path | None) -> Path | None:
    if path is not None:
        return Path(path)
    env_file = os.environ.get("LLM_SECRETS_FILE")
    return Path(env_file) if env_file else None


def load_secrets(secret_names: list[str], path: str | Path | None = None) -> list[str]:
    """Load exact secret_names in order with env > file priority and deduplication."""
    if not secret_names:
        return []
    env_vals: dict[str, str] = {}
    for name in secret_names:
        if name:
            val = (os.environ.get(name) or "").strip()
            if val:
                env_vals[name] = val
    missing = {n for n in secret_names if n and n not in env_vals}

    file_map: dict[str, str] = {}
    sec_path = _resolve_secrets_path(path) if missing else None
    if sec_path is not None:
        try:
            if sec_path.is_file():
                pat = re.compile(r"^\s*(?:export\s+)?([A-Za-z0-9._-]+)\s*=\s*(.+?)\s*$")
                for line in sec_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    m = pat.match(line)
                    if not m or m.group(1) not in missing or m.group(1) in file_map:
                        continue
                    raw = m.group(2).strip()
                    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
                        raw = raw[1:-1].strip()
                    if raw:
                        file_map[m.group(1)] = raw
        except OSError:
            pass

    seen: set[str] = set()
    result: list[str] = []
    for name in secret_names:
        val = (env_vals.get(name) or file_map.get(name, "")) if name else ""
        if val and val not in seen:
            seen.add(val)
            result.append(val)
    return result


def _validate_params(params: Any, ctx: str, *, runtime: bool = False) -> dict[str, Any]:
    if params is None:
        return {}
    if not isinstance(params, dict):
        raise ConfigError(f"{ctx} params must be a dict")
    bad = _FORBIDDEN_PARAMS.intersection(params.keys())
    if bad:
        msg = f"tools/tool_choice is a Non-Goal ({', '.join(sorted(bad))})"
        if runtime:
            raise ValueError(msg)
        raise ConfigError(msg)
    return dict(params)


def _build_messages(prompt: str | None, system: str | None, messages: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if (prompt is None) == (messages is None):
        raise ValueError("Exactly one of prompt or messages must be provided")
    if messages is not None:
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        out = [dict(m) for m in messages]
        if system is not None:
            out.insert(0, {"role": "system", "content": system})
        return out
    assert prompt is not None
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]


def _validate_timeout(raw: Any, ctx: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or raw <= 0:
        raise ConfigError(f"Invalid {ctx}: {raw!r} (must be finite number > 0)")
    return float(raw)


def _validate_nonneg(raw: Any, ctx: str, *, allow_float: bool = True) -> Any:
    ok_type = (int, float) if allow_float else int
    if isinstance(raw, bool) or not isinstance(raw, ok_type) or (allow_float and not math.isfinite(raw)) or raw < 0:
        kind = "finite number >= 0" if allow_float else "int >= 0"
        raise ConfigError(f"Invalid {ctx}: {raw!r} (must be {kind})")
    return float(raw) if allow_float else raw


def _resolve_timeout(pcfg: dict[str, Any], defaults: dict[str, Any]) -> float:
    if pcfg.get("timeout_s") is not None:
        return _validate_timeout(pcfg["timeout_s"], "provider.timeout_s")
    if defaults.get("call_timeout_s") is not None:
        return _validate_timeout(defaults["call_timeout_s"], "defaults.call_timeout_s")
    env_raw = os.environ.get("LLM_CALL_TIMEOUT_S")
    if env_raw:
        try:
            val = float(env_raw)
        except ValueError as e:
            raise ConfigError(f"Invalid env timeout: {env_raw!r}") from e
        return _validate_timeout(val, "LLM_CALL_TIMEOUT_S")
    raise ConfigError("Timeout required: set provider.timeout_s, defaults.call_timeout_s, or LLM_CALL_TIMEOUT_S")


def _resolve_retry_policy(pcfg: dict[str, Any], defaults: dict[str, Any]) -> tuple[int, float, float]:
    def _pick(key: str, default: Any) -> Any:
        return pcfg[key] if pcfg.get(key) is not None else (defaults[key] if defaults.get(key) is not None else default)

    return (
        _validate_nonneg(_pick("max_retries", 1), "max_retries", allow_float=False),
        _validate_nonneg(_pick("retry_backoff_s", 2.0), "retry_backoff_s"),
        _validate_nonneg(_pick("max_retry_wait_s", 30.0), "max_retry_wait_s"),
    )


def _validate_headers(raw_headers: Any, ctx: str) -> dict[str, str]:
    if raw_headers is None:
        return {}
    if not isinstance(raw_headers, dict):
        raise ConfigError(f"{ctx}.headers must be a dict")
    clean: dict[str, str] = {}
    for k, v in raw_headers.items():
        if not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip():
            raise ConfigError(f"{ctx}.headers keys and values must be non-empty strings")
        clean[k] = v
    return clean


def _validate_provider_static(pcfg: dict[str, Any], ctx: str) -> None:
    _check_unknown_keys(pcfg, _ALLOWED_PROVIDER_KEYS, ctx)
    if not str(pcfg.get("base_url") or "").strip():
        raise ConfigError(f"Missing base_url for {ctx}")
    auth_mode = str(pcfg.get("auth_mode") or "bearer")
    if auth_mode != "bearer":
        raise ConfigError(f"Unsupported auth_mode {auth_mode!r} for {ctx}")
    _validate_headers(pcfg.get("headers"), ctx)
    for k, fn in (("timeout_s", lambda v: _validate_timeout(v, f"{ctx}.timeout_s")),
                  ("max_retries", lambda v: _validate_nonneg(v, f"{ctx}.max_retries", allow_float=False)),
                  ("retry_backoff_s", lambda v: _validate_nonneg(v, f"{ctx}.retry_backoff_s")),
                  ("max_retry_wait_s", lambda v: _validate_nonneg(v, f"{ctx}.max_retry_wait_s"))):
        if pcfg.get(k) is not None:
            fn(pcfg[k])
    snames = pcfg.get("secret_names")
    if not isinstance(snames, list) or not snames or not all(isinstance(x, str) and x for x in snames):
        raise ConfigError(f"{ctx} requires non-empty secret_names list")


def _check_sv(data: dict[str, Any], label: str) -> None:
    sv = data.get("schema_version", 1)
    if isinstance(sv, bool) or sv != 1:
        raise ConfigError(f"Unsupported schema_version in {label}: {sv}")


def _load_json_file(path: Path, label: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ConfigError(f"Failed to load {label} from {path}: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"{label} must be a JSON object")
    _check_sv(data, label)
    return data


def _merge_providers(base: dict[str, dict[str, Any]], override: dict[str, Any]) -> dict[str, dict[str, Any]]:
    merged = {k: dict(v) for k, v in base.items()}
    for pname, pcfg in override.items():
        if not isinstance(pcfg, dict):
            raise ConfigError(f"Provider {pname} config must be a dict")
        merged[pname] = {**merged.get(pname, {}), **pcfg}
    return merged


def call(
    prompt: str | None = None, *, model: str, provider_cfg: dict[str, Any], system: str | None = None,
    messages: list[dict[str, Any]] | None = None, params: dict[str, Any] | None = None, timeout_s: float,
    secrets_path: str | Path | None = None, slot_name: str = "direct", provider_name: str = "direct",
    tier: str = "free", role: str = "direct", start_key_index: int = 0, deadline: float | None = None,
) -> CallResult:
    """Stateless OpenAI-compatible chat completion call with explicit key rotation."""
    if not isinstance(provider_cfg, dict):
        raise ConfigError("provider_cfg must be a dict")
    _check_unknown_keys(provider_cfg, _ALLOWED_PROVIDER_KEYS, f"providers.{provider_name}")
    base_url = str(provider_cfg.get("base_url") or "").strip()
    if not base_url:
        raise ProviderDown("Missing provider base_url")
    auth_mode = str(provider_cfg.get("auth_mode") or "bearer")
    if auth_mode != "bearer":
        raise ConfigError(f"Unsupported auth_mode: {auth_mode!r}")

    clean_timeout = _validate_timeout(timeout_s, "call.timeout_s")
    max_retries, retry_backoff_s, max_retry_wait_s = _resolve_retry_policy(provider_cfg, {})
    clean_params = _validate_params(params, "call", runtime=True)
    custom_headers = _validate_headers(provider_cfg.get("headers"), provider_name)
    msgs = _build_messages(prompt, system, messages)
    data, base_headers = _build_payload(model, msgs, clean_params, custom_headers)

    secret_names = provider_cfg.get("secret_names")
    if not isinstance(secret_names, list) or not secret_names:
        raise ProviderDown(f"Missing secret_names for provider {provider_name}")
    secrets = load_secrets([str(s) for s in secret_names], path=secrets_path)
    if not secrets:
        raise ProviderDown(f"No secrets resolved for {secret_names}")

    return _execute_slot_http(
        base_url, data, base_headers, secrets, clean_timeout, max_retries, retry_backoff_s,
        max_retry_wait_s, deadline, role, slot_name, provider_name, model, tier, start_key_index,
    )


class LLMClient:
    """Thread-safe LLM caller with lazy preflight, slot fallback, safety caps, and event hooks."""

    def __init__(
        self, config: str | Path | dict[str, Any], *, free_only: bool = False, call_cap: int | None = None,
        max_paid_calls: int | None = None, max_wall_s: float | None = None,
        on_event: Callable[..., None] | None = None, secrets_path: str | Path | None = None,
    ) -> None:
        base_dir: Path | None = None
        if isinstance(config, (str, Path)):
            cfg_path = Path(config)
            base_dir = cfg_path.parent
            cfg = _load_json_file(cfg_path, "config")
        elif isinstance(config, dict):
            cfg = dict(config)
            _check_sv(cfg, "config")
        else:
            raise ConfigError("config must be a file path or dict")
        _check_unknown_keys(cfg, _ALLOWED_CONFIG_KEYS, "config")

        merged_providers: dict[str, dict[str, Any]] = {}
        pf_val = cfg.get("providers_file")
        if pf_val:
            pf_path = Path(str(pf_val))
            if not pf_path.is_absolute():
                if base_dir is None:
                    raise ConfigError("Relative providers_file is not allowed with dict config")
                pf_path = base_dir / pf_path
            pf_data = _load_json_file(pf_path, "providers_file")
            _check_unknown_keys(pf_data, _ALLOWED_PF_KEYS, "providers_file")
            pf_provs = pf_data.get("providers") or {}
            if not isinstance(pf_provs, dict):
                raise ConfigError("providers_file.providers must be a dict")
            merged_providers = _merge_providers(merged_providers, pf_provs)

        cfg_provs = cfg.get("providers") or {}
        if not isinstance(cfg_provs, dict):
            raise ConfigError("config.providers must be a dict")
        merged_providers = _merge_providers(merged_providers, cfg_provs)

        defaults = cfg.get("defaults") or {}
        if not isinstance(defaults, dict):
            raise ConfigError("defaults must be a dict")
        _check_unknown_keys(defaults, _ALLOWED_DEFAULTS_KEYS, "defaults")
        for k, fn in (("call_timeout_s", lambda v: _validate_timeout(v, "defaults.call_timeout_s")),
                      ("max_retries", lambda v: _validate_nonneg(v, "defaults.max_retries", allow_float=False)),
                      ("retry_backoff_s", lambda v: _validate_nonneg(v, "defaults.retry_backoff_s")),
                      ("max_retry_wait_s", lambda v: _validate_nonneg(v, "defaults.max_retry_wait_s"))):
            if defaults.get(k) is not None:
                fn(defaults[k])
        _validate_params(defaults.get("params"), "defaults")

        raw_roles = cfg.get("roles") or {}
        if not isinstance(raw_roles, dict) or not raw_roles:
            raise ConfigError("roles must be a non-empty dict")

        self.free_only, self.call_cap, self.max_paid_calls = free_only, call_cap, max_paid_calls
        self.max_wall_s, self._on_event, self.secrets_path = max_wall_s, on_event, secrets_path

        for pname, pcfg in merged_providers.items():
            _validate_provider_static(pcfg, f"providers.{pname}")

        self._roles: dict[str, list[tuple[SlotHandle, dict[str, Any]]]] = {}
        for role_name, slots_raw in raw_roles.items():
            if not isinstance(slots_raw, list) or not slots_raw:
                raise ConfigError(f"roles.{role_name} must be a non-empty list")
            seen_names: set[str] = set()
            role_entries: list[tuple[SlotHandle, dict[str, Any]]] = []
            for idx, raw_slot in enumerate(slots_raw):
                if not isinstance(raw_slot, dict):
                    raise ConfigError(f"roles.{role_name}[{idx}] must be a dict")
                _check_unknown_keys(raw_slot, _ALLOWED_SLOT_KEYS, f"roles.{role_name}[{idx}]")
                sname = str(raw_slot.get("name") or f"slot_{idx}")
                if sname in seen_names:
                    raise ConfigError(f"Duplicate slot name {sname!r} in role {role_name!r}")
                seen_names.add(sname)
                model = str(raw_slot.get("model") or "").strip()
                tier = raw_slot.get("tier")
                pname = str(raw_slot.get("provider") or "").strip()
                if not model:
                    raise ConfigError(f"Missing model in {role_name}.{sname}")
                if tier not in ("free", "paid"):
                    raise ConfigError(f"Invalid tier {tier!r} in {role_name}.{sname}")
                if pname not in merged_providers:
                    raise ConfigError(f"Unknown provider {pname!r} in {role_name}.{sname}")
                _validate_params(raw_slot.get("params"), f"{role_name}.{sname}")
                role_entries.append((SlotHandle(role=role_name, name=sname, tier=tier, model=model, provider=pname), dict(raw_slot)))
            self._roles[role_name] = role_entries

        self._providers, self._defaults = merged_providers, defaults
        self._lock = threading.Lock()
        self._rr_cursors: dict[str, int] = {}
        self.calls = self.paid_calls = self.tokens = 0
        self.t0 = time.monotonic()
        self.last_result: CallResult | None = None

    def preflight(self, roles: Iterable[str] | None = None) -> None:
        """Fail-fast check of timeout, secrets, and paid-slot guard for target roles only."""
        target_roles = list(self._roles.keys()) if roles is None else list(roles)
        target_providers: list[str] = []
        seen_provs: set[str] = set()
        for rname in target_roles:
            if rname not in self._roles:
                raise ConfigError(f"Unknown role {rname!r} in preflight")
            for handle in self.iter_slots(rname):
                if handle.tier == "paid" and self.max_paid_calls is None:
                    raise ConfigError("max_paid_calls is required when paid slots are enabled (fail-closed)")
                if handle.provider not in seen_provs:
                    seen_provs.add(handle.provider)
                    target_providers.append(handle.provider)

        for pname in target_providers:
            pcfg = self._providers[pname]
            _resolve_timeout(pcfg, self._defaults)
            snames = pcfg["secret_names"]
            if not load_secrets(snames, path=self.secrets_path):
                raise ConfigError(f"No secrets resolved for provider {pname!r} ({snames})")

    def emit(self, event: str, **kw: Any) -> None:
        if self._on_event is not None:
            try:
                self._on_event(event, **kw)
            except Exception:
                pass

    def _deadline(self) -> float | None:
        return (self.t0 + self.max_wall_s) if self.max_wall_s is not None else None

    def check_wall(self) -> None:
        if self.max_wall_s is not None and (time.monotonic() - self.t0) >= self.max_wall_s:
            raise WallTimeout(f"Exceeded max_wall_s={self.max_wall_s}")

    def iter_slots(self, role: str) -> list[SlotHandle]:
        entries = self._roles.get(role) or []
        return [h for h, _ in entries if not (self.free_only and h.tier == "paid")]

    def _get_slot_cfg(self, handle: SlotHandle) -> dict[str, Any]:
        for h, scfg in self._roles.get(handle.role) or []:
            if h == handle:
                return scfg
        raise ConfigError(f"Unknown SlotHandle {handle.role}.{handle.name}")

    def _invoke_slot_prepared(
        self, handle: SlotHandle, msgs: list[dict[str, Any]], runtime_params: dict[str, Any],
    ) -> CallResult:
        slot_cfg = self._get_slot_cfg(handle)
        is_paid = handle.tier == "paid"
        if is_paid and self.max_paid_calls is None:
            raise ConfigError("max_paid_calls is required when paid slots are enabled (fail-closed)")

        pcfg = self._providers[handle.provider]
        timeout_s = _resolve_timeout(pcfg, self._defaults)
        max_retries, retry_backoff_s, max_retry_wait_s = _resolve_retry_policy(pcfg, self._defaults)
        secrets = load_secrets(pcfg["secret_names"], path=self.secrets_path)
        if not secrets:
            raise ConfigError(f"No secrets resolved for provider {handle.provider!r} ({pcfg['secret_names']})")
        merged_params = {**(self._defaults.get("params") or {}), **(slot_cfg.get("params") or {}), **runtime_params}
        data, base_headers = _build_payload(handle.model, msgs, merged_params, _validate_headers(pcfg.get("headers"), f"providers.{handle.provider}"))

        with self._lock:
            self.check_wall()
            if self.call_cap is not None and self.calls >= self.call_cap:
                raise CapHit(f"call_cap={self.call_cap} reached")
            if is_paid and self.paid_calls >= self.max_paid_calls:
                raise CapHit(f"max_paid_calls={self.max_paid_calls} reached")
            self.calls += 1
            if is_paid:
                self.paid_calls += 1
            start_key_index = self._rr_cursors.get(handle.provider, 0)
            self._rr_cursors[handle.provider] = start_key_index + 1

        self.emit("call_start", role=handle.role, slot=handle.name, provider=handle.provider, model=handle.model, tier=handle.tier)
        t_call_start = time.monotonic()
        try:
            res = _execute_slot_http(
                str(pcfg["base_url"]).strip(), data, base_headers, secrets, timeout_s, max_retries, retry_backoff_s,
                max_retry_wait_s, self._deadline(), handle.role, handle.name, handle.provider, handle.model, handle.tier, start_key_index,
            )
            tok = int((res.usage or {}).get("total_tokens") or 0)
            if tok:
                with self._lock:
                    self.tokens += tok
            self.emit("call_end", role=handle.role, slot=handle.name, tier=handle.tier, ok=True, tokens=tok, latency_s=round(res.latency_s, 3))
            return res
        except Exception as e:
            self.emit("call_end", role=handle.role, slot=handle.name, tier=handle.tier, ok=False, latency_s=round(time.monotonic() - t_call_start, 3), error=scrub(str(e)))
            raise

    def invoke_slot(
        self, handle: SlotHandle, prompt: str | None = None, *,
        system: str | None = None, messages: list[dict[str, Any]] | None = None, params: dict[str, Any] | None = None,
    ) -> CallResult:
        """Invoke a single slot handle after enforcing wall/call/paid caps."""
        if not isinstance(handle, SlotHandle):
            raise TypeError("handle must be a SlotHandle")
        return self._invoke_slot_prepared(handle, _build_messages(prompt, system, messages), _validate_params(params, "invoke_slot", runtime=True))

    def invoke_result(
        self, role: str, prompt: str | None = None, *,
        system: str | None = None, messages: list[dict[str, Any]] | None = None, params: dict[str, Any] | None = None,
    ) -> CallResult:
        """Invoke slots for role in order and return full CallResult."""
        runtime_params = _validate_params(params, "invoke_result", runtime=True)
        msgs = _build_messages(prompt, system, messages)
        slots = self.iter_slots(role)
        if not slots:
            raise ProviderDown(f"No available slots for role={role}")

        all_attempts: list[AttemptRecord] = []
        last_err: ProviderDown | None = None
        for handle in slots:
            try:
                res = self._invoke_slot_prepared(handle, msgs, runtime_params)
                if all_attempts:
                    return CallResult(
                        text=res.text, role=res.role, slot=res.slot, provider=res.provider, model=res.model,
                        tier=res.tier, finish_reason=res.finish_reason, usage=res.usage, latency_s=res.latency_s,
                        key_index=res.key_index, attempts=tuple(all_attempts) + res.attempts,
                    )
                return res
            except ProviderDown as e:
                all_attempts.extend(e.attempts)
                last_err = e
                self.emit("slot_fallback", role=role, from_slot=handle.name, status_code=e.status_code, reason=scrub(str(e)))
            except LLMClientError as e:
                all_attempts.extend(e.attempts)
                raise type(e)(str(e), attempts=tuple(all_attempts), status_code=e.status_code) from e

        assert last_err is not None
        raise type(last_err)(str(last_err), attempts=tuple(all_attempts), status_code=last_err.status_code) from last_err

    def invoke(
        self, role: str, prompt: str | None = None, *,
        system: str | None = None, messages: list[dict[str, Any]] | None = None, params: dict[str, Any] | None = None,
    ) -> str:
        """Invoke slots for role, store self.last_result, and return result.text."""
        res = self.invoke_result(role, prompt, system=system, messages=messages, params=params)
        self.last_result = res
        return res.text
