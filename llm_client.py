"""Standalone zero-dependency LLM calling & failover engine (stdlib only)."""
from __future__ import annotations

import json
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

SLOTS = ("primary", "fallback", "paid_fallback", "paid_fallback_2")
ROTATE_KEY_CODES = frozenset({401, 402, 403, 429})
RETRY_CODES = frozenset({502, 503, 504})

_SUFFIX_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_DIGITS_RE = re.compile(r"^[0-9]+$")


class ProviderDown(Exception):
    """Single slot unavailable; triggers slot fallback or surfaces if all slots fail."""


class PoolStop(Exception):
    """Compatibility alias with ProviderDown semantics for slot fallback."""


class BudgetExhausted(Exception):
    """Terminal budget exhaustion; propagates without slot fallback."""


class CapHit(Exception):
    """Terminal call_cap or max_paid_calls hit; propagates without slot fallback."""


class WallTimeout(Exception):
    """Terminal max_wall_s timeout; propagates without slot fallback."""


class _RotateKeyError(Exception):
    """Internal signal to immediately rotate to the next bearer key."""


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


def _classify_secret_key(key_name: str, base: str) -> tuple[int, int | str] | None:
    """Return (bucket, key_order) if key_name matches base or base_<suffix>, else None."""
    if key_name == base:
        return (0, 0)
    prefix = f"{base}_"
    if not key_name.startswith(prefix):
        return None
    suffix = key_name[len(prefix) :]
    if not _SUFFIX_RE.match(suffix):
        return None
    if _DIGITS_RE.match(suffix):
        return (1, int(suffix))
    return (2, suffix)


def _resolve_secrets_path(path: str | Path | None) -> Path:
    if path is not None:
        return Path(path)
    env_file = os.environ.get("LLM_SECRETS_FILE") or os.environ.get("NEX_SECRETS_FILE")
    if env_file:
        return Path(env_file)
    return Path.home() / ".config/alice/secrets.md"


def load_secrets(name: str, path: str | Path | None = None) -> list[str]:
    """Load and deterministically sort/dedup secrets matching name and name_<suffix>."""
    if not name:
        return []

    by_key: dict[str, tuple[int, int | str, str]] = {}

    for env_key, env_val in os.environ.items():
        classified = _classify_secret_key(env_key, name)
        if classified is None:
            continue
        val = env_val.strip()
        if val:
            bucket, key_order = classified
            by_key[env_key] = (bucket, key_order, val)

    sec_path = _resolve_secrets_path(path)
    if sec_path.is_file():
        pat = re.compile(rf"^\s*(?:export\s+)?({re.escape(name)}(?:_[A-Za-z0-9._-]+)?)\s*=\s*(.+?)\s*$")
        for line in sec_path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = pat.match(line)
            if not m:
                continue
            key_name, raw = m.group(1), m.group(2).strip()
            if key_name in by_key:
                continue  # os.environ overrides file entry for the same key name
            if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
                raw = raw[1:-1].strip()
            if not raw:
                continue
            classified = _classify_secret_key(key_name, name)
            if classified is not None:
                bucket, key_order = classified
                by_key[key_name] = (bucket, key_order, raw)

    ordered = sorted(by_key.values(), key=lambda item: (item[0], item[1]))
    seen: set[str] = set()
    result: list[str] = []
    for _, _, val in ordered:
        if val not in seen:
            seen.add(val)
            result.append(val)
    return result


def load_secret(name: str, path: str | Path | None = None) -> str | None:
    """Return the highest-priority secret for name, or None if unavailable."""
    secrets = load_secrets(name, path=path)
    return secrets[0] if secrets else None


def _resolve_timeout(pcfg: dict[str, Any], defaults: dict[str, Any]) -> int:
    raw = (
        pcfg.get("timeout_s")
        or defaults.get("call_timeout_s")
        or os.environ.get("LLM_CALL_TIMEOUT_S")
        or os.environ.get("NEX_CALL_TIMEOUT_S")
        or 90
    )
    return min(max(int(raw), 1), 180)


def _resolve_max_tokens(slot: dict[str, Any], defaults: dict[str, Any], purpose: str) -> int | None:
    key = f"{purpose}_max_tokens"
    val = slot.get("max_tokens") if slot.get("max_tokens") is not None else defaults.get(key)
    return int(val) if val is not None else None


def _send_with_retry(
    opener: urllib.request.OpenerDirector,
    base_url: str,
    data: bytes,
    headers: dict[str, str],
    timeout_s: int,
    callog: dict[str, Any],
    *,
    key_index: int | None = None,
) -> str:
    last_err = ""
    for attempt in range(2):
        req = urllib.request.Request(base_url, data=data, headers=headers, method="POST")
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                raw_bytes = resp.read()
            try:
                raw = json.loads(raw_bytes.decode("utf-8", errors="replace"))
            except ValueError as e:
                raise ProviderDown(f"Invalid JSON response: {scrub(str(e))}") from e
            choice = (raw.get("choices") or [{}])[0]
            content = (choice.get("message") or {}).get("content") or ""
            finish = choice.get("finish_reason")
            callog["last_tokens"] = int((raw.get("usage") or {}).get("total_tokens") or 0)
            if key_index is not None:
                callog["key_index"] = key_index
            if not content.strip():
                raise ProviderDown(f"Empty content (finish_reason={finish})")
            return content
        except urllib.error.HTTPError as e:
            body_snip = ""
            try:
                raw_b = e.read()
                if raw_b:
                    body_snip = f" | {scrub(raw_b[:300].decode('utf-8', errors='replace'))}"
            except Exception:
                pass
            last_err = f"HTTP {e.code}: {scrub(e.reason or '')}{body_snip}"
            if key_index is not None and e.code in ROTATE_KEY_CODES:
                raise _RotateKeyError(last_err) from e
            if e.code in RETRY_CODES and attempt == 0:
                time.sleep(2)
                continue
            raise ProviderDown(last_err) from e
        except (TimeoutError, socket.timeout, urllib.error.URLError) as e:
            last_err = f"Net/timeout: {scrub(str(e))}"
            if attempt == 0:
                time.sleep(2)
                continue
            raise ProviderDown(last_err) from e
    raise ProviderDown(last_err)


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
    """Stateless OpenAI-compatible chat completion call with bearer key rotation."""
    del purpose  # Kept for signature compatibility with caller callogs/hooks.
    pcfg = provider_cfg or callog.get("provider_cfg") or {}
    base_url = pcfg.get("base_url")
    if not base_url:
        raise ProviderDown("Missing provider base_url")
    auth_mode = pcfg.get("auth_mode") or "bearer"
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    body: dict[str, Any] = {"model": model, "messages": messages}
    if max_tokens is not None:
        body["max_tokens"] = int(max_tokens)
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    data = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    opener = urllib.request.build_opener(_NoRedirect())

    if auth_mode == "bearer":
        secret_name = str(pcfg.get("secret_name") or "")
        secrets = load_secrets(secret_name, path=secrets_path)
        if not secrets:
            raise ProviderDown(f"Missing secret for {pcfg.get('secret_name')}")
        last_err = ""
        for idx, sec in enumerate(secrets):
            hdrs = {**headers, "Authorization": f"Bearer {sec}"}
            try:
                return _send_with_retry(
                    opener, base_url, data, hdrs, timeout_s, callog, key_index=idx
                )
            except _RotateKeyError as e:
                last_err = str(e)
                continue
        raise ProviderDown(last_err)

    if auth_mode == "surrogate":
        import dynamic_credentials  # type: ignore

        host = urllib.parse.urlparse(base_url).hostname or ""
        req_tmp = urllib.request.Request(base_url, data=data, headers=headers, method="POST")
        dynamic_credentials.add_surrogate_to_request(
            req_tmp, pcfg.get("credential_name") or "", allowed_hosts=[host]
        )
        return _send_with_retry(
            opener, base_url, data, dict(req_tmp.headers), timeout_s, callog
        )

    raise ProviderDown(f"Unsupported auth_mode: {auth_mode}")


class LLMClient:
    """Stateful LLM caller with slot fallback, safety caps, and event hooks."""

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
    ) -> None:
        if isinstance(config, (str, Path)):
            self.cfg: dict[str, Any] = json.loads(Path(config).read_text(encoding="utf-8"))
        else:
            self.cfg = dict(config)
        self.free_only = free_only
        self.call_cap = call_cap
        self.max_paid_calls = max_paid_calls
        self.max_wall_s = max_wall_s
        self._on_event = on_event
        self.secrets_path = secrets_path
        self.calls = 0
        self.paid_calls = 0
        self.tokens = 0
        self.t0 = time.monotonic()

    def emit(self, event: str, **kw: Any) -> None:
        if self._on_event is not None:
            self._on_event(event, **kw)

    def check_wall(self) -> None:
        if self.max_wall_s is not None and (time.monotonic() - self.t0) >= self.max_wall_s:
            raise WallTimeout(f"Exceeded max_wall_s={self.max_wall_s}")

    def iter_slots(self, role: str) -> list[tuple[str, dict[str, Any]]]:
        section = self.cfg.get(role) or {}
        return [
            (s, section[s])
            for s in SLOTS
            if section.get(s) and not (self.free_only and section[s].get("tier") == "paid")
        ]

    def invoke_slot(
        self,
        role: str,
        slot_name: str,
        slot: dict[str, Any],
        prompt: str,
        system: str | None = None,
    ) -> str:
        """Invoke a single configured slot after enforcing wall/call/paid caps."""
        self.check_wall()
        if self.call_cap is not None and self.calls >= self.call_cap:
            raise CapHit(f"call_cap={self.call_cap} reached")
        is_paid = slot.get("tier") == "paid"
        if is_paid and self.max_paid_calls is not None and self.paid_calls >= self.max_paid_calls:
            raise CapHit(f"max_paid_calls={self.max_paid_calls} reached")

        pname = str(slot.get("provider") or "")
        pcfg = (self.cfg.get("providers") or {}).get(pname)
        if not pcfg:
            raise ProviderDown(f"Unknown provider {pname}")

        defaults = self.cfg.get("defaults") or {}
        max_tok = _resolve_max_tokens(slot, defaults, role)
        timeout_s = _resolve_timeout(pcfg, defaults)
        model = str(slot.get("model") or "")
        if not model:
            raise ProviderDown(f"Missing model in {role}.{slot_name}")

        self.calls += 1
        if is_paid:
            self.paid_calls += 1

        callog: dict[str, Any] = {"provider_cfg": pcfg}
        self.emit(
            "call_start",
            role=role,
            slot=slot_name,
            provider=pname,
            model=model,
            tier=slot.get("tier", "free"),
        )
        try:
            out = call(
                prompt,
                role,
                callog,
                max_tok,
                model,
                reasoning_effort=slot.get("reasoning_effort"),
                system=system,
                provider_cfg=pcfg,
                timeout_s=timeout_s,
                secrets_path=self.secrets_path,
            )
            tok = int(callog.get("last_tokens") or 0)
            self.tokens += tok
            self.emit("call_end", role=role, slot=slot_name, ok=True, tokens=tok)
            return out
        except Exception as e:
            self.emit("call_end", role=role, slot=slot_name, ok=False, error=scrub(str(e)))
            raise

    def invoke(self, role: str, prompt: str, system: str | None = None) -> str:
        """Invoke slots for role in order, falling back on ProviderDown/PoolStop."""
        slots = self.iter_slots(role)
        if not slots:
            raise ProviderDown(f"No available slots for role={role}")
        last_err: Exception | None = None
        for slot_name, slot in slots:
            try:
                return self.invoke_slot(role, slot_name, slot, prompt, system=system)
            except (ProviderDown, PoolStop) as e:
                last_err = e
                self.emit("slot_fallback", role=role, from_slot=slot_name, reason=scrub(str(e)))
        raise last_err if last_err is not None else ProviderDown(f"All slots failed for role={role}")
