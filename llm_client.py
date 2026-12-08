"""Standalone, zero-dependency, thread-safe LLM calling & failover engine (v1.0)."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import socket
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

__version__ = "1.0.0"

ROTATE_KEY_CODES = frozenset({401, 402, 429})
ABORT_CODES = frozenset({400, 422})
FALLBACK_CODES = frozenset({403, 404})
RETRY_CODES = frozenset({502, 503, 504})
_FORBIDDEN_PARAMS = frozenset({"tools", "tool_choice"})


@dataclass(frozen=True)
class AttemptRecord:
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


def _resolve_timeout(pcfg: dict[str, Any], defaults: dict[str, Any]) -> int:
    raw = (
        pcfg.get("timeout_s")
        if pcfg.get("timeout_s") is not None
        else defaults.get("call_timeout_s")
        or os.environ.get("LLM_CALL_TIMEOUT_S")
        or os.environ.get("NEX_CALL_TIMEOUT_S")
        or 90
    )
    try:
        val = int(raw)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"Invalid timeout_s: {raw}") from e
    return min(max(val, 1), 180)


def _parse_usage(raw_usage: Any) -> dict[str, int] | None:
    if not isinstance(raw_usage, dict):
        return None
    parsed = {
        str(k): int(v)
        for k, v in raw_usage.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    return parsed or None


def _attempt_timeout(timeout_s: float, deadline: float | None, attempts: list[AttemptRecord]) -> float:
    if deadline is None:
        return float(timeout_s)
    rem = deadline - time.monotonic()
    if rem <= 0:
        raise WallTimeout("Exceeded max_wall_s", attempts=tuple(attempts))
    return min(float(timeout_s), rem)


def _send_with_retry(
    opener: urllib.request.OpenerDirector,
    base_url: str,
    data: bytes,
    headers: dict[str, str],
    timeout_s: float,
    retry_on_transient: bool,
    deadline: float | None,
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
        try:
            with opener.open(req, timeout=cur_timeout) as resp:
                raw_bytes = resp.read()
            latency = round(time.monotonic() - t0, 4)
            try:
                raw = json.loads(raw_bytes.decode("utf-8", errors="replace"))
            except ValueError as e:
                reason = f"Invalid JSON response: {scrub(str(e))}"
                attempts.append(
                    AttemptRecord(slot_name, provider_name, model, tier, key_index, False, "ProviderDown", 200, reason, latency)
                )
                raise ProviderDown(reason, attempts=tuple(attempts), status_code=200) from e

            choice = (raw.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            finish = choice.get("finish_reason")
            refusal = msg.get("refusal")
            content = msg.get("content")
            text = content if isinstance(content, str) else ""

            if finish == "content_filter" or (isinstance(refusal, str) and refusal.strip()):
                reason = f"Content filtered/refused (finish_reason={finish})"
                attempts.append(
                    AttemptRecord(slot_name, provider_name, model, tier, key_index, False, "ContentFilteredError", 200, reason, latency)
                )
                raise ContentFilteredError(reason, attempts=tuple(attempts), status_code=200)

            if not text.strip():
                reason = f"Empty content (finish_reason={finish})"
                attempts.append(
                    AttemptRecord(slot_name, provider_name, model, tier, key_index, False, "EmptyResponseError", 200, reason, latency)
                )
                raise EmptyResponseError(reason, attempts=tuple(attempts), status_code=200)

            attempts.append(
                AttemptRecord(slot_name, provider_name, model, tier, key_index, True, None, 200, None, latency)
            )
            return (
                CallResult(
                    text=text,
                    slot=slot_name,
                    provider=provider_name,
                    model=model,
                    tier=tier,
                    finish_reason=finish,
                    usage=_parse_usage(raw.get("usage")),
                    latency_s=latency,
                    key_index=key_index,
                    attempts=tuple(attempts),
                ),
                None,
            )

        except urllib.error.HTTPError as e:
            latency = round(time.monotonic() - t0, 4)
            body_snip = ""
            try:
                raw_b = e.read()
                if raw_b:
                    body_snip = f" | {scrub(raw_b[:300].decode('utf-8', errors='replace'))}"
            except Exception:
                pass
            last_code = e.code
            last_err = f"HTTP {e.code}: {scrub(e.reason or '')}{body_snip}"

            if e.code in ABORT_CODES:
                attempts.append(
                    AttemptRecord(slot_name, provider_name, model, tier, key_index, False, "BadRequestError", e.code, last_err, latency)
                )
                raise BadRequestError(last_err, attempts=tuple(attempts), status_code=e.code) from e

            if key_index is not None and e.code in ROTATE_KEY_CODES:
                attempts.append(
                    AttemptRecord(slot_name, provider_name, model, tier, key_index, False, "RotateKey", e.code, last_err, latency)
                )
                return None, last_err

            if e.code in FALLBACK_CODES:
                attempts.append(
                    AttemptRecord(slot_name, provider_name, model, tier, key_index, False, "ProviderDown", e.code, last_err, latency)
                )
                raise ProviderDown(last_err, attempts=tuple(attempts), status_code=e.code) from e

            attempts.append(
                AttemptRecord(slot_name, provider_name, model, tier, key_index, False, "ProviderDown", e.code, last_err, latency)
            )
            if e.code in RETRY_CODES and retry_on_transient and attempt == 0:
                if deadline is not None and (deadline - time.monotonic()) <= 2.0:
                    raise WallTimeout("Insufficient wall time for transient retry", attempts=tuple(attempts)) from e
                time.sleep(2)
                continue
            raise ProviderDown(last_err, attempts=tuple(attempts), status_code=e.code) from e

        except (TimeoutError, socket.timeout, urllib.error.URLError) as e:
            latency = round(time.monotonic() - t0, 4)
            last_err = f"Net/timeout: {scrub(str(e))}"
            attempts.append(
                AttemptRecord(slot_name, provider_name, model, tier, key_index, False, "ProviderDown", None, last_err, latency)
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
    deadline: float | None = None,
) -> CallResult:
    """Stateless OpenAI-compatible chat completion call with explicit key rotation."""
    base_url = str(provider_cfg.get("base_url") or "").strip()
    if not base_url:
        raise ProviderDown("Missing provider base_url")
    auth_mode = str(provider_cfg.get("auth_mode") or "bearer")
    retry_on_transient = bool(provider_cfg.get("retry_on_transient", True))
    clean_params = _validate_params(params, "call", runtime=True)
    msgs = _build_messages(prompt, system, messages)

    body: dict[str, Any] = {"model": model, "messages": msgs}
    for k, v in clean_params.items():
        if v is not None:
            body[k] = v
    data = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    opener = urllib.request.build_opener(_NoRedirect())
    attempts: list[AttemptRecord] = []

    if auth_mode == "bearer":
        secret_names = provider_cfg.get("secret_names")
        if not isinstance(secret_names, list) or not secret_names:
            raise ProviderDown(f"Missing secret_names for provider {provider_name}")
        secrets = load_secrets([str(s) for s in secret_names], path=secrets_path)
        if not secrets:
            raise ProviderDown(f"No secrets resolved for {secret_names}")
        last_err = ""
        for idx, sec in enumerate(secrets):
            hdrs = {**headers, "Authorization": f"Bearer {sec}"}
            res, rot_err = _send_with_retry(
                opener,
                base_url,
                data,
                hdrs,
                timeout_s,
                retry_on_transient,
                deadline,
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

    if auth_mode == "surrogate":
        import dynamic_credentials  # type: ignore

        host = urllib.parse.urlparse(base_url).hostname or ""
        req_tmp = urllib.request.Request(base_url, data=data, headers=headers, method="POST")
        dynamic_credentials.add_surrogate_to_request(
            req_tmp, str(provider_cfg.get("credential_name") or ""), allowed_hosts=[host]
        )
        res, _ = _send_with_retry(
            opener,
            base_url,
            data,
            dict(req_tmp.headers),
            timeout_s,
            retry_on_transient,
            deadline,
            slot_name,
            provider_name,
            model,
            tier,
            None,
            attempts,
        )
        assert res is not None
        return res

    raise ProviderDown(f"Unsupported auth_mode: {auth_mode}")


def _load_json_file(path: Path, label: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ConfigError(f"Failed to load {label} from {path}: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"{label} must be a JSON object")
    if data.get("schema_version", 1) != 1:
        raise ConfigError(f"Unsupported schema_version in {label}: {data.get('schema_version')}")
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
            if cfg.get("schema_version", 1) != 1:
                raise ConfigError(f"Unsupported schema_version: {cfg.get('schema_version')}")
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
            if auth_mode not in ("bearer", "surrogate"):
                raise ConfigError(f"Unsupported auth_mode {auth_mode!r} for provider {pname!r}")
            _resolve_timeout(pcfg, defaults)
            if auth_mode == "bearer":
                snames = pcfg.get("secret_names")
                if not isinstance(snames, list) or not snames or not all(isinstance(x, str) and x for x in snames):
                    raise ConfigError(f"Provider {pname!r} requires non-empty secret_names list")
                if not load_secrets(snames, path=self.secrets_path):
                    raise ConfigError(f"No secrets resolved for provider {pname!r} ({snames})")
            elif not str(pcfg.get("credential_name") or "").strip():
                raise ConfigError(f"Provider {pname!r} requires non-empty credential_name")

        self._providers = merged_providers
        self._defaults = defaults
        self._lock = threading.Lock()
        self.calls = 0
        self.paid_calls = 0
        self.tokens = 0
        self.t0 = time.monotonic()
        self.last_result: CallResult | None = None

    def emit(self, event: str, **kw: Any) -> None:
        if self._on_event is not None:
            self._on_event(event, **kw)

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
            self.calls += 1
            if is_paid:
                self.paid_calls += 1

        self.emit(
            "call_start",
            role=handle.role,
            slot=handle.name,
            provider=handle.provider,
            model=handle.model,
            tier=handle.tier,
        )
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
                deadline=self._deadline(),
            )
            tok = int((res.usage or {}).get("total_tokens") or 0)
            if tok:
                with self._lock:
                    self.tokens += tok
            self.emit("call_end", role=handle.role, slot=handle.name, ok=True, tokens=tok)
            return res
        except Exception as e:
            self.emit("call_end", role=handle.role, slot=handle.name, ok=False, error=scrub(str(e)))
            raise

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
