"""Standalone, zero-dependency, thread-safe LLM calling & failover engine (v1.2)."""
from __future__ import annotations

import collections
from dataclasses import dataclass
import errno
import fcntl
import hashlib
import http.client
import itertools
import json
import os
from pathlib import Path
import random
import re
import socket
import tempfile
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.request

__version__ = "1.3.0"

_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
_READ_CHUNK_BYTES = 4096
_ERROR_READ_BYTES = 512

ROTATE_KEY_CODES = frozenset({401, 402, 429})
ABORT_CODES = frozenset({400, 422})
_FORBIDDEN_PARAMS = frozenset({"tools", "tool_choice"})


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

    def __init__(
        self,
        message: str = "",
        *,
        attempts: tuple[AttemptRecord, ...] = (),
        status_code: int | None = None,
    ) -> None:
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


def _resolve_secrets_path(path: str | Path | None) -> Path:
    if path is not None:
        return Path(path)
    env_file = os.environ.get("LLM_SECRETS_FILE") or os.environ.get("NEX_SECRETS_FILE")
    if env_file:
        return Path(env_file)
    return Path.home() / ".config/alice/secrets.md"


def load_secrets(secret_names: list[str], path: str | Path | None = None) -> list[str]:
    """Load exact secret_names in order with env > file priority and deduplication."""
    if not secret_names:
        return []

    env_vals: dict[str, str] = {}
    missing: set[str] = set()
    for name in secret_names:
        if not name:
            continue
        val = (os.environ.get(name) or "").strip()
        if val:
            env_vals[name] = val
        else:
            missing.add(name)

    file_map: dict[str, str] = {}
    if missing:
        sec_path = _resolve_secrets_path(path)
        try:
            if sec_path.is_file():
                pat = re.compile(r"^\s*(?:export\s+)?([A-Za-z0-9._-]+)\s*=\s*(.+?)\s*$")
                for line in sec_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    m = pat.match(line)
                    if not m:
                        continue
                    k, raw = m.group(1), m.group(2).strip()
                    if k not in missing or k in file_map:
                        continue
                    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
                        raw = raw[1:-1].strip()
                    if raw:
                        file_map[k] = raw
        except OSError:
            pass

    seen: set[str] = set()
    result: list[str] = []
    for name in secret_names:
        if not name:
            continue
        val = env_vals.get(name) or file_map.get(name, "")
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
        msg = f"tools/tool_choice is a v1.0 Non-Goal ({', '.join(sorted(bad))})"
        if runtime:
            raise ValueError(msg)
        raise ConfigError(msg)
    return dict(params)


def _build_messages(
    prompt: str | None,
    system: str | None,
    messages: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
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
    return ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]


def _validate_timeout(raw: Any, ctx: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ConfigError(f"Invalid {ctx}: {raw!r} (must be int in 1..180)")
    if not (1 <= raw <= 180):
        raise ConfigError(f"Out-of-range {ctx}: {raw} (must be in 1..180)")
    return raw


def _validate_max_concurrency(raw: Any, ctx: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise ConfigError(f"Invalid max_concurrency in {ctx}: {raw!r} (must be positive int)")
    return raw


_CONCURRENCY_GUARD = threading.Lock()
_CONCURRENCY_QUEUES: dict[str, tuple[threading.Condition, collections.deque[int]]] = {}
_TICKET_SEQ = itertools.count(1)


def _get_concurrency_queue(key_prefix: str) -> tuple[threading.Condition, collections.deque[int]]:
    with _CONCURRENCY_GUARD:
        entry = _CONCURRENCY_QUEUES.get(key_prefix)
        if entry is None:
            entry = (threading.Condition(), collections.deque())
            _CONCURRENCY_QUEUES[key_prefix] = entry
        return entry


def _resolve_lock_dir() -> Path:
    raw = os.environ.get("LLM_LOCK_DIR")
    lock_dir = Path(raw) if raw else (Path(tempfile.gettempdir()) / "llm_client_locks")
    lock_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(lock_dir, 0o700)
    except OSError:
        pass
    return lock_dir


def _concurrency_key_prefix(
    base_url: str,
    resolved_secrets: list[str],
    model: str | None = None,
) -> str:
    secret_part = ",".join(sorted(resolved_secrets))
    if model is None:
        raw = f"{base_url}|{secret_part}"
        return f"p_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"
    raw = f"{base_url}|{secret_part}|{model}"
    return f"s_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def _acquire_permit(key_prefix: str, limit: int, deadline: float | None) -> int:
    """Acquire an in-process FIFO + cross-process flock permit within deadline."""
    cond, waiters = _get_concurrency_queue(key_prefix)
    ticket = next(_TICKET_SEQ)
    lock_dir = _resolve_lock_dir()
    with cond:
        waiters.append(ticket)
        try:
            retries = 0
            while True:
                while waiters[0] != ticket:
                    if deadline is not None:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            raise WallTimeout("Exceeded max_wall_s while waiting for concurrency slot")
                        cond.wait(timeout=rem)
                    else:
                        cond.wait()

                for idx in range(limit):
                    lock_path = lock_dir / f"{key_prefix}_{idx}.lock"
                    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        return fd
                    except OSError as e:
                        os.close(fd)
                        if e.errno not in (errno.EACCES, errno.EAGAIN):
                            raise

                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise WallTimeout("Exceeded max_wall_s while waiting for concurrency slot")
                else:
                    rem = None

                backoff = min(0.150, 0.050 * (1.2 ** min(retries, 6)) + random.uniform(0.0, 0.030))
                retries += 1
                cond.wait(timeout=min(backoff, rem) if rem is not None else backoff)
        finally:
            try:
                waiters.remove(ticket)
            except ValueError:
                pass
            cond.notify_all()


def _release_permit(key_prefix: str, fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        os.close(fd)
    cond, _ = _get_concurrency_queue(key_prefix)
    with cond:
        cond.notify_all()


def _resolve_timeout(pcfg: dict[str, Any], defaults: dict[str, Any]) -> int:
    if pcfg.get("timeout_s") is not None:
        return _validate_timeout(pcfg["timeout_s"], "provider.timeout_s")
    if defaults.get("call_timeout_s") is not None:
        return _validate_timeout(defaults["call_timeout_s"], "defaults.call_timeout_s")
    env_raw = os.environ.get("LLM_CALL_TIMEOUT_S") or os.environ.get("NEX_CALL_TIMEOUT_S")
    if env_raw:
        try:
            val = int(env_raw)
        except ValueError as e:
            raise ConfigError(f"Invalid env timeout: {env_raw!r}") from e
        return _validate_timeout(val, "env_timeout_s")
    return 90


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


def _parse_usage(raw_usage: Any) -> dict[str, int] | None:
    if not isinstance(raw_usage, dict):
        return None
    parsed = {
        str(k): int(v)
        for k, v in raw_usage.items()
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


def _get_raw_sock(fp: Any) -> Any | None:
    """Best-effort lookup of raw socket for deadline shrinking; None for mocks."""
    inner = getattr(fp, "fp", None) or fp
    raw = getattr(inner, "raw", None)
    sock = getattr(raw, "_sock", None) if raw is not None else None
    return sock if sock is not None and hasattr(sock, "settimeout") else None


def _read_bounded(
    resp: Any,
    attempt_deadline: float,
    wall_deadline: float | None,
    max_bytes: int = _MAX_RESPONSE_BYTES,
) -> bytes:
    """Read response body in chunks under absolute attempt/wall deadlines and byte cap."""
    chunks: list[bytes] = []
    total = 0
    sock = _get_raw_sock(resp)
    read_fn = (
        resp.read1
        if (callable(getattr(type(resp), "read1", None)) or "read1" in getattr(resp, "__dict__", ()))
        else resp.read
    )
    while True:
        now = time.monotonic()
        rem = attempt_deadline - now
        if rem <= 0:
            try:
                resp.close()
            except Exception:
                pass
            if wall_deadline is not None and now >= wall_deadline:
                raise WallTimeout("Exceeded max_wall_s")
            raise TimeoutError("Exceeded attempt timeout_s")
        if sock is not None:
            try:
                sock.settimeout(rem)
            except OSError:
                pass
        try:
            chunk = read_fn(_READ_CHUNK_BYTES)
        except (TimeoutError, socket.timeout) as exc:
            try:
                resp.close()
            except Exception:
                pass
            if wall_deadline is not None and time.monotonic() >= wall_deadline:
                raise WallTimeout("Exceeded max_wall_s") from exc
            raise
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            try:
                resp.close()
            except Exception:
                pass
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


def _send_with_retry(
    opener: urllib.request.OpenerDirector,
    base_url: str,
    data: bytes,
    headers: dict[str, str],
    timeout_s: float,
    retry_on_transient: bool,
    deadline: float | None,
    role: str,
    slot_name: str,
    provider_name: str,
    model: str,
    tier: str,
    key_index: int | None,
    attempts: list[AttemptRecord],
) -> tuple[CallResult | None, str | None]:
    """Send HTTP request with transient retry. Returns (CallResult, rotate_err)."""
    last_err = ""
    last_code: int | None = None
    max_attempts = 2 if retry_on_transient else 1

    for attempt in range(max_attempts):
        cur_timeout = _attempt_timeout(timeout_s, deadline, attempts)
        req = urllib.request.Request(base_url, data=data, headers=headers, method="POST")
        t0 = time.monotonic()
        attempt_deadline = min(t0 + float(timeout_s), deadline) if deadline is not None else t0 + float(timeout_s)
        try:
            with opener.open(req, timeout=cur_timeout) as resp:
                raw_bytes = _read_bounded(resp, attempt_deadline, deadline)
            latency = round(time.monotonic() - t0, 4)
            text, finish, usage = _parse_chat_response(raw_bytes)

            attempts.append(
                AttemptRecord(role, slot_name, provider_name, model, tier, key_index, True, None, 200, None, latency)
            )
            return (
                CallResult(
                    text=text,
                    role=role,
                    slot=slot_name,
                    provider=provider_name,
                    model=model,
                    tier=tier,
                    finish_reason=finish,
                    usage=usage,
                    latency_s=latency,
                    key_index=key_index,
                    attempts=tuple(attempts),
                ),
                None,
            )

        except WallTimeout as e:
            latency = round(time.monotonic() - t0, 4)
            attempts.append(
                AttemptRecord(role, slot_name, provider_name, model, tier, key_index, False, "WallTimeout", None, str(e), latency)
            )
            raise WallTimeout(str(e), attempts=tuple(attempts)) from e

        except ProviderDown as e:
            latency = round(time.monotonic() - t0, 4)
            attempts.append(
                AttemptRecord(role, slot_name, provider_name, model, tier, key_index, False, type(e).__name__, 200, str(e), latency)
            )
            raise type(e)(str(e), attempts=tuple(attempts), status_code=200) from e

        except urllib.error.HTTPError as e:
            latency = round(time.monotonic() - t0, 4)
            body_snip = ""
            try:
                rem = (deadline - time.monotonic()) if deadline is not None else float(timeout_s)
                if deadline is None or rem > 0:
                    sock = _get_raw_sock(getattr(e, "fp", None))
                    if sock is not None:
                        try:
                            sock.settimeout(min(max(rem, 0.05), 2.0))
                        except OSError:
                            pass
                    raw_b = e.read(_ERROR_READ_BYTES)
                    if raw_b:
                        body_snip = f" | {scrub(raw_b[:300].decode('utf-8', errors='replace'))}"
            except Exception:
                pass
            finally:
                try:
                    e.close()
                except Exception:
                    pass
            last_code = e.code
            last_err = f"HTTP {e.code}: {scrub(e.reason or '')}{body_snip}"

            if e.code in ABORT_CODES:
                attempts.append(
                    AttemptRecord(role, slot_name, provider_name, model, tier, key_index, False, "BadRequestError", e.code, last_err, latency)
                )
                raise BadRequestError(last_err, attempts=tuple(attempts), status_code=e.code) from e

            if key_index is not None and e.code in ROTATE_KEY_CODES:
                attempts.append(
                    AttemptRecord(role, slot_name, provider_name, model, tier, key_index, False, "RotateKey", e.code, last_err, latency)
                )
                return None, last_err

            attempts.append(
                AttemptRecord(role, slot_name, provider_name, model, tier, key_index, False, "ProviderDown", e.code, last_err, latency)
            )
            is_transient = e.code == 408 or (500 <= e.code < 600)
            if is_transient and retry_on_transient and attempt == 0:
                if deadline is not None and (deadline - time.monotonic()) <= 2.0:
                    raise WallTimeout("Insufficient wall time for transient retry", attempts=tuple(attempts)) from e
                time.sleep(2)
                continue
            raise ProviderDown(last_err, attempts=tuple(attempts), status_code=e.code) from e

        except (OSError, http.client.HTTPException) as e:
            latency = round(time.monotonic() - t0, 4)
            if deadline is not None and time.monotonic() >= deadline:
                attempts.append(
                    AttemptRecord(role, slot_name, provider_name, model, tier, key_index, False, "WallTimeout", None, "Exceeded max_wall_s", latency)
                )
                raise WallTimeout("Exceeded max_wall_s", attempts=tuple(attempts)) from e
            last_err = f"Net/timeout: {scrub(str(e))}"
            attempts.append(
                AttemptRecord(role, slot_name, provider_name, model, tier, key_index, False, "ProviderDown", None, last_err, latency)
            )
            if retry_on_transient and attempt == 0:
                if deadline is not None and (deadline - time.monotonic()) <= 2.0:
                    raise WallTimeout("Insufficient wall time for transient retry", attempts=tuple(attempts)) from e
                time.sleep(2)
                continue
            raise ProviderDown(last_err, attempts=tuple(attempts)) from e

    raise ProviderDown(last_err, attempts=tuple(attempts), status_code=last_code)


def call(
    prompt: str | None = None,
    *,
    model: str,
    provider_cfg: dict[str, Any],
    system: str | None = None,
    messages: list[dict[str, Any]] | None = None,
    params: dict[str, Any] | None = None,
    timeout_s: int = 90,
    secrets_path: str | Path | None = None,
    slot_name: str = "direct",
    provider_name: str = "direct",
    tier: str = "free",
    role: str = "direct",
    start_key_index: int = 0,
    deadline: float | None = None,
) -> CallResult:
    """Stateless OpenAI-compatible chat completion call with explicit key rotation."""
    base_url = str(provider_cfg.get("base_url") or "").strip()
    if not base_url:
        raise ProviderDown("Missing provider base_url")
    auth_mode = str(provider_cfg.get("auth_mode") or "bearer")
    if auth_mode != "bearer":
        raise ConfigError(f"Unsupported auth_mode: {auth_mode!r}")
    retry_on_transient = bool(provider_cfg.get("retry_on_transient", True))
    clean_params = _validate_params(params, "call", runtime=True)
    custom_headers = _validate_headers(provider_cfg.get("headers"), provider_name)
    msgs = _build_messages(prompt, system, messages)

    body: dict[str, Any] = {"model": model, "messages": msgs}
    for k, v in clean_params.items():
        if v is not None:
            body[k] = v
    data = json.dumps(body).encode("utf-8")
    base_headers: dict[str, str] = {"Content-Type": "application/json"}
    for k, v in custom_headers.items():
        if k.lower() != "authorization":
            base_headers[k] = v
    opener = _OPENER
    attempts: list[AttemptRecord] = []

    secret_names = provider_cfg.get("secret_names")
    if not isinstance(secret_names, list) or not secret_names:
        raise ProviderDown(f"Missing secret_names for provider {provider_name}")
    secrets = load_secrets([str(s) for s in secret_names], path=secrets_path)
    if not secrets:
        raise ProviderDown(f"No secrets resolved for {secret_names}")
    n_sec = len(secrets)
    start = start_key_index % n_sec
    last_err = ""
    for offset in range(n_sec):
        idx = (start + offset) % n_sec
        sec = secrets[idx]
        hdrs = {**base_headers, "Authorization": f"Bearer {sec}"}
        res, rot_err = _send_with_retry(
            opener,
            base_url,
            data,
            hdrs,
            timeout_s,
            retry_on_transient,
            deadline,
            role,
            slot_name,
            provider_name,
            model,
            tier,
            idx,
            attempts,
        )
        if res is not None:
            return res
        last_err = rot_err or last_err
    last_code = attempts[-1].status_code if attempts else None
    raise ProviderDown(last_err, attempts=tuple(attempts), status_code=last_code)


def _load_json_file(path: Path, label: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ConfigError(f"Failed to load {label} from {path}: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"{label} must be a JSON object")
    sv = data.get("schema_version", 1)
    if isinstance(sv, bool) or sv != 1:
        raise ConfigError(f"Unsupported schema_version in {label}: {sv}")
    return data


def _merge_providers(
    base: dict[str, dict[str, Any]],
    override: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    merged = {k: dict(v) for k, v in base.items()}
    for pname, pcfg in override.items():
        if not isinstance(pcfg, dict):
            raise ConfigError(f"Provider {pname} config must be a dict")
        merged[pname] = {**merged.get(pname, {}), **pcfg}
    return merged


class LLMClient:
    """Thread-safe LLM caller with slot fallback, safety caps, and event hooks."""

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
    ) -> None:
        base_dir: Path | None = None
        if isinstance(config, (str, Path)):
            cfg_path = Path(config)
            base_dir = cfg_path.parent
            cfg = _load_json_file(cfg_path, "config")
        elif isinstance(config, dict):
            cfg = dict(config)
            sv = cfg.get("schema_version", 1)
            if isinstance(sv, bool) or sv != 1:
                raise ConfigError(f"Unsupported schema_version: {sv}")
        else:
            raise ConfigError("config must be a file path or dict")

        merged_providers: dict[str, dict[str, Any]] = {}
        pf_val = cfg.get("providers_file")
        if pf_val:
            pf_path = Path(str(pf_val))
            if not pf_path.is_absolute():
                if base_dir is None:
                    raise ConfigError("Relative providers_file is not allowed with dict config")
                pf_path = base_dir / pf_path
            pf_data = _load_json_file(pf_path, "providers_file")
            pf_provs = pf_data.get("providers") or {}
            if not isinstance(pf_provs, dict):
                raise ConfigError("providers_file.providers must be a dict")
            merged_providers = _merge_providers(merged_providers, pf_provs)

        cfg_provs = cfg.get("providers") or {}
        if not isinstance(cfg_provs, dict):
            raise ConfigError("config.providers must be a dict")
        merged_providers = _merge_providers(merged_providers, cfg_provs)

        if providers is not None:
            if isinstance(providers, (str, Path)):
                ov_data = _load_json_file(Path(providers), "providers")
                ov_provs = ov_data.get("providers", ov_data)
            elif isinstance(providers, dict):
                ov_provs = providers
            else:
                raise ConfigError("providers override must be a file path or dict")
            if not isinstance(ov_provs, dict):
                raise ConfigError("providers override must be a dict")
            merged_providers = _merge_providers(merged_providers, ov_provs)

        defaults = cfg.get("defaults") or {}
        if not isinstance(defaults, dict):
            raise ConfigError("defaults must be a dict")
        if defaults.get("call_timeout_s") is not None:
            _validate_timeout(defaults["call_timeout_s"], "defaults.call_timeout_s")
        _validate_params(defaults.get("params"), "defaults")

        raw_roles = cfg.get("roles") or {}
        if not isinstance(raw_roles, dict):
            raise ConfigError("roles must be a dict")
        merged_roles = dict(raw_roles)
        if roles is not None:
            if not isinstance(roles, dict):
                raise ConfigError("roles override must be a dict")
            merged_roles.update(roles)
        if not merged_roles:
            raise ConfigError("roles must be a non-empty dict")

        self.free_only = free_only
        self.call_cap = call_cap
        self.max_paid_calls = max_paid_calls
        self.max_wall_s = max_wall_s
        self._on_event = on_event
        self.secrets_path = secrets_path

        self._roles: dict[str, list[tuple[SlotHandle, dict[str, Any]]]] = {}
        enabled_providers: set[str] = set()
        has_enabled_paid = False

        for role_name, slots_raw in merged_roles.items():
            if not isinstance(slots_raw, list) or not slots_raw:
                raise ConfigError(f"roles.{role_name} must be a non-empty list")
            seen_slot_names: set[str] = set()
            role_entries: list[tuple[SlotHandle, dict[str, Any]]] = []
            for idx, raw_slot in enumerate(slots_raw):
                if not isinstance(raw_slot, dict):
                    raise ConfigError(f"roles.{role_name}[{idx}] must be a dict")
                sname = str(raw_slot.get("name") or f"slot_{idx}")
                if sname in seen_slot_names:
                    raise ConfigError(f"Duplicate slot name {sname!r} in role {role_name!r}")
                seen_slot_names.add(sname)
                model = str(raw_slot.get("model") or "").strip()
                if not model:
                    raise ConfigError(f"Missing model in {role_name}.{sname}")
                tier = raw_slot.get("tier")
                if tier not in ("free", "paid"):
                    raise ConfigError(f"Invalid tier {tier!r} in {role_name}.{sname}")
                pname = str(raw_slot.get("provider") or "").strip()
                if pname not in merged_providers:
                    raise ConfigError(f"Unknown provider {pname!r} in {role_name}.{sname}")
                _validate_params(raw_slot.get("params"), f"{role_name}.{sname}")
                _validate_max_concurrency(raw_slot.get("max_concurrency"), f"{role_name}.{sname}")

                handle = SlotHandle(role=role_name, name=sname, tier=tier, model=model, provider=pname)
                role_entries.append((handle, dict(raw_slot)))
                if not (self.free_only and tier == "paid"):
                    enabled_providers.add(pname)
                    if tier == "paid":
                        has_enabled_paid = True
            self._roles[role_name] = role_entries

        if has_enabled_paid and self.max_paid_calls is None:
            raise ConfigError("max_paid_calls is required when paid slots are enabled (fail-closed)")

        for pname in enabled_providers:
            pcfg = merged_providers[pname]
            if not str(pcfg.get("base_url") or "").strip():
                raise ConfigError(f"Missing base_url for provider {pname!r}")
            auth_mode = str(pcfg.get("auth_mode") or "bearer")
            if auth_mode != "bearer":
                raise ConfigError(f"Unsupported auth_mode {auth_mode!r} for provider {pname!r}")
            _validate_headers(pcfg.get("headers"), f"providers.{pname}")
            _resolve_timeout(pcfg, defaults)
            _validate_max_concurrency(pcfg.get("max_concurrency"), f"providers.{pname}")
            snames = pcfg.get("secret_names")
            if not isinstance(snames, list) or not snames or not all(isinstance(x, str) and x for x in snames):
                raise ConfigError(f"Provider {pname!r} requires non-empty secret_names list")
            if not load_secrets(snames, path=self.secrets_path):
                raise ConfigError(f"No secrets resolved for provider {pname!r} ({snames})")

        self._providers = merged_providers
        self._defaults = defaults
        self._lock = threading.Lock()
        self._rr_cursors: dict[str, int] = {}
        self.calls = 0
        self.paid_calls = 0
        self.tokens = 0
        self.t0 = time.monotonic()
        self.last_result: CallResult | None = None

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

    def invoke_slot(
        self,
        handle: SlotHandle,
        prompt: str | None = None,
        *,
        system: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        params: dict[str, Any] | None = None,
    ) -> CallResult:
        """Invoke a single slot handle after enforcing wall/call/paid caps."""
        if not isinstance(handle, SlotHandle):
            raise TypeError("handle must be a SlotHandle")
        slot_cfg = self._get_slot_cfg(handle)
        runtime_params = _validate_params(params, "invoke_slot", runtime=True)
        _build_messages(prompt, system, messages)  # Validate input shape before consuming cap

        merged_params: dict[str, Any] = {}
        merged_params.update(self._defaults.get("params") or {})
        merged_params.update(slot_cfg.get("params") or {})
        merged_params.update(runtime_params)

        pcfg = self._providers[handle.provider]
        timeout_s = _resolve_timeout(pcfg, self._defaults)
        is_paid = handle.tier == "paid"

        with self._lock:
            self.check_wall()
            if self.call_cap is not None and self.calls >= self.call_cap:
                raise CapHit(f"call_cap={self.call_cap} reached")
            if is_paid and self.max_paid_calls is not None and self.paid_calls >= self.max_paid_calls:
                raise CapHit(f"max_paid_calls={self.max_paid_calls} reached")

        slot_limit = _validate_max_concurrency(slot_cfg.get("max_concurrency"), f"{handle.role}.{handle.name}")
        prov_limit = _validate_max_concurrency(pcfg.get("max_concurrency"), f"providers.{handle.provider}")
        slot_key: str | None = None
        prov_key: str | None = None
        slot_fd: int | None = None
        prov_fd: int | None = None

        if slot_limit is not None or prov_limit is not None:
            resolved_secrets = load_secrets(pcfg["secret_names"], path=self.secrets_path)
            base_url = str(pcfg["base_url"])
            t_wait_start = time.monotonic()
            deadline = self._deadline()
            try:
                if slot_limit is not None:
                    slot_key = _concurrency_key_prefix(base_url, resolved_secrets, handle.model)
                    slot_fd = _acquire_permit(slot_key, slot_limit, deadline)
                if prov_limit is not None:
                    prov_key = _concurrency_key_prefix(base_url, resolved_secrets)
                    prov_fd = _acquire_permit(prov_key, prov_limit, deadline)
            except Exception:
                if prov_fd is not None and prov_key is not None:
                    _release_permit(prov_key, prov_fd)
                if slot_fd is not None and slot_key is not None:
                    _release_permit(slot_key, slot_fd)
                raise
            waited_s = time.monotonic() - t_wait_start
            if waited_s > 0.1:
                self.emit("slot_wait", role=handle.role, slot=handle.name, waited_s=round(waited_s, 3))

        try:
            with self._lock:
                self.check_wall()
                if self.call_cap is not None and self.calls >= self.call_cap:
                    raise CapHit(f"call_cap={self.call_cap} reached")
                if is_paid and self.max_paid_calls is not None and self.paid_calls >= self.max_paid_calls:
                    raise CapHit(f"max_paid_calls={self.max_paid_calls} reached")
                self.calls += 1
                if is_paid:
                    self.paid_calls += 1
                start_key_index = self._rr_cursors.get(handle.provider, 0)
                self._rr_cursors[handle.provider] = start_key_index + 1

            self.emit(
                "call_start",
                role=handle.role,
                slot=handle.name,
                provider=handle.provider,
                model=handle.model,
                tier=handle.tier,
            )
            t_call_start = time.monotonic()
            try:
                res = call(
                    prompt,
                    model=handle.model,
                    provider_cfg=pcfg,
                    system=system,
                    messages=messages,
                    params=merged_params,
                    timeout_s=timeout_s,
                    secrets_path=self.secrets_path,
                    slot_name=handle.name,
                    provider_name=handle.provider,
                    tier=handle.tier,
                    role=handle.role,
                    start_key_index=start_key_index,
                    deadline=self._deadline(),
                )
                tok = int((res.usage or {}).get("total_tokens") or 0)
                if tok:
                    with self._lock:
                        self.tokens += tok
                self.emit(
                    "call_end",
                    role=handle.role,
                    slot=handle.name,
                    tier=handle.tier,
                    ok=True,
                    tokens=tok,
                    latency_s=round(res.latency_s, 3),
                )
                return res
            except Exception as e:
                self.emit(
                    "call_end",
                    role=handle.role,
                    slot=handle.name,
                    tier=handle.tier,
                    ok=False,
                    latency_s=round(time.monotonic() - t_call_start, 3),
                    error=scrub(str(e)),
                )
                raise
        finally:
            if prov_fd is not None and prov_key is not None:
                _release_permit(prov_key, prov_fd)
            if slot_fd is not None and slot_key is not None:
                _release_permit(slot_key, slot_fd)

    def invoke_result(
        self,
        role: str,
        prompt: str | None = None,
        *,
        system: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        params: dict[str, Any] | None = None,
    ) -> CallResult:
        """Invoke slots for role in order and return full CallResult."""
        _validate_params(params, "invoke_result", runtime=True)
        _build_messages(prompt, system, messages)
        slots = self.iter_slots(role)
        if not slots:
            raise ProviderDown(f"No available slots for role={role}")

        all_attempts: list[AttemptRecord] = []
        last_err: ProviderDown | None = None
        for handle in slots:
            try:
                res = self.invoke_slot(
                    handle, prompt, system=system, messages=messages, params=params
                )
                if len(all_attempts) > 0:
                    combined = tuple(all_attempts) + res.attempts
                    return CallResult(
                        text=res.text,
                        role=res.role,
                        slot=res.slot,
                        provider=res.provider,
                        model=res.model,
                        tier=res.tier,
                        finish_reason=res.finish_reason,
                        usage=res.usage,
                        latency_s=res.latency_s,
                        key_index=res.key_index,
                        attempts=combined,
                    )
                return res
            except ProviderDown as e:
                all_attempts.extend(e.attempts)
                last_err = e
                self.emit(
                    "slot_fallback",
                    role=role,
                    from_slot=handle.name,
                    status_code=e.status_code,
                    reason=scrub(str(e)),
                )
            except LLMClientError as e:
                all_attempts.extend(e.attempts)
                raise type(e)(str(e), attempts=tuple(all_attempts), status_code=e.status_code) from e

        assert last_err is not None
        raise type(last_err)(
            str(last_err), attempts=tuple(all_attempts), status_code=last_err.status_code
        ) from last_err

    def invoke(
        self,
        role: str,
        prompt: str | None = None,
        *,
        system: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        params: dict[str, Any] | None = None,
    ) -> str:
        """Invoke slots for role, store self.last_result, and return result.text."""
        res = self.invoke_result(role, prompt, system=system, messages=messages, params=params)
        self.last_result = res
        return res.text
