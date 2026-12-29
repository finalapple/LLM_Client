from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import http.server
import io
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import requests

import llm_client
from llm_client import (
    AttemptRecord,
    BadRequestError,
    CallResult,
    CapHit,
    ConfigError,
    ContentFilteredError,
    EmptyResponseError,
    LLMClient,
    LLMClientError,
    ProviderDown,
    SlotHandle,
    WallTimeout,
    __version__,
    call,
    compute_fingerprint,
    load_secrets,
    scrub,
)


class _FakeReq:
    def __init__(self, url: str, data: bytes | None, headers: dict[str, str] | None) -> None:
        self.full_url = url
        self.data = data or b""
        self.headers = dict(headers or {})

    def get_header(self, name: str, default: str | None = None) -> str | None:
        for k, v in self.headers.items():
            if k.lower() == name.lower():
                return v
        return default

    def header_items(self) -> list[tuple[str, str]]:
        return list(self.headers.items())


def _patch_post(opener: mock.MagicMock):
    def _post(_self, url, data=None, headers=None, timeout=None, allow_redirects=False, stream=True):
        return opener.open(_FakeReq(url, data, headers), timeout=timeout)

    return mock.patch("requests.Session.post", autospec=True, side_effect=_post)


def _fake_http_response(payload: dict) -> mock.MagicMock:
    raw = json.dumps(payload).encode("utf-8")
    resp = mock.MagicMock()
    resp.status_code = 200
    resp.reason = "OK"
    resp.headers = {}
    resp.raw = None
    resp.iter_content.side_effect = lambda chunk_size=4096: iter([raw])
    return resp


def _make_http_error(
    code: int, body: str = "", reason: str = "Err", headers: dict[str, str] | None = None
) -> mock.MagicMock:
    resp = mock.MagicMock()
    resp.status_code = code
    resp.reason = reason
    resp.headers = headers or {}
    resp.raw = None
    resp.content = body.encode("utf-8")
    return resp


def _base_cfg() -> dict:
    return {
        "schema_version": 1,
        "defaults": {"call_timeout_s": 45, "params": {"temperature": 0.2}},
        "roles": {
            "translate": [
                {
                    "name": "gw-free",
                    "model": "m-gw",
                    "provider": "p-gw",
                    "tier": "free",
                    "params": {"max_tokens": 1000},
                },
                {
                    "name": "dir-free",
                    "model": "m-dir",
                    "provider": "p-dir",
                    "tier": "free",
                    "params": {"max_tokens": 2000},
                },
                {
                    "name": "dir-paid",
                    "model": "m-paid",
                    "provider": "p-dir",
                    "tier": "paid",
                    "params": {"max_tokens": 4000, "reasoning_effort": "low"},
                },
            ]
        },
        "providers": {
            "p-gw": {
                "base_url": "https://example.invalid/gw",
                "auth_mode": "bearer",
                "secret_names": ["GW_KEY"],
                "timeout_s": 30,
                "max_retries": 0,
            },
            "p-dir": {
                "base_url": "https://example.invalid/dir",
                "auth_mode": "bearer",
                "secret_names": ["DIR_KEY_1", "DIR_KEY_2"],
                "timeout_s": 60,
                "max_retries": 1,
            },
        },
    }


class TestExplicitSecrets(unittest.TestCase):
    def test_no_suffix_scan_env_first_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sec_file = Path(td) / "secrets.md"
            sec_file.write_text(
                "\n".join(
                    [
                        "KEY=from-file",
                        "KEY_0=must-not-be-scanned",
                        'export KEY_2="val-2"',
                        "KEY_DUP='from-file'",
                    ]
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"KEY": "from-env", "KEY_0": "env-0"}, clear=True):
                # KEY_0 must NOT be scanned when only ["KEY", "KEY_2", "KEY_DUP"] are requested
                self.assertEqual(load_secrets(["KEY"], path=sec_file), ["from-env"])
                self.assertEqual(
                    load_secrets(["KEY", "KEY_2", "KEY_DUP"], path=sec_file),
                    ["from-env", "val-2", "from-file"],
                )

    def test_file_fallback_priority(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            llm_f = Path(td) / "llm.md"
            llm_f.write_text("K1=from-llm\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"LLM_SECRETS_FILE": str(llm_f)}, clear=True):
                self.assertEqual(load_secrets(["K1"]), ["from-llm"])
            # Without secrets_path or LLM_SECRETS_FILE, no implicit disk path is read
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(load_secrets(["K1"]), [])

    def test_env_only_skips_disk_and_permission_error_handled(self) -> None:
        # When all secret_names are in os.environ, filesystem must not be touched
        with (
            mock.patch.dict(os.environ, {"K1": "v1", "K2": "v2"}, clear=True),
            mock.patch.object(Path, "is_file", side_effect=AssertionError("disk access forbidden")),
        ):
            self.assertEqual(load_secrets(["K1", "K2"]), ["v1", "v2"])

        # When fallback secrets.md raises PermissionError, env keys still succeed and missing keys don't crash
        with (
            mock.patch.dict(os.environ, {"K1": "v1"}, clear=True),
            mock.patch.object(Path, "is_file", side_effect=PermissionError("sandbox denied")),
        ):
            self.assertEqual(load_secrets(["K1", "K2"]), ["v1"])
            self.assertEqual(load_secrets(["MISSING"]), [])


class TestConfigValidationAndOverrides(unittest.TestCase):
    def test_version_and_no_legacy_symbols(self) -> None:
        self.assertEqual(__version__, "2.1.0")
        self.assertFalse(hasattr(llm_client, "PoolStop"))
        self.assertFalse(hasattr(llm_client, "BudgetExhausted"))
        self.assertFalse(hasattr(llm_client, "_OPENER"))
        self.assertFalse(hasattr(llm_client, "_NoRedirect"))
        src = Path(llm_client.__file__).read_text(encoding="utf-8")
        for forbidden in ("surrogate", "dynamic_credentials", "NEX_SECRETS_FILE", "NEX_CALL_TIMEOUT_S", "fcntl", "slot_wait", "urllib.request", "urllib.error"):
            self.assertNotIn(forbidden, src)

    def test_config_errors(self) -> None:
        env = {"GW_KEY": "g0", "DIR_KEY_1": "d1"}
        with mock.patch.dict(os.environ, env, clear=True):
            # Missing max_paid_calls when paid slot enabled -> fail-closed ConfigError in preflight()
            c_unbounded = LLMClient(_base_cfg())
            with self.assertRaises(ConfigError):
                c_unbounded.preflight()

            # free_only=True skips paid-only provider key check
            cfg_paid_only_prov = _base_cfg()
            cfg_paid_only_prov["roles"]["translate"][2]["provider"] = "p-paid-only"
            cfg_paid_only_prov["providers"]["p-paid-only"] = {
                "base_url": "https://example.invalid/paid",
                "auth_mode": "bearer",
                "secret_names": ["MISSING_PAID_KEY"],
            }
            c = LLMClient(cfg_paid_only_prov, free_only=True)
            c.preflight()
            self.assertEqual([s.name for s in c.iter_slots("translate")], ["gw-free", "dir-free"])

            # Bad schema_version
            bad_ver = _base_cfg()
            bad_ver["schema_version"] = 2
            with self.assertRaises(ConfigError):
                LLMClient(bad_ver, max_paid_calls=1)

            # Duplicate slot name
            dup_slot = _base_cfg()
            dup_slot["roles"]["translate"][1]["name"] = "gw-free"
            with self.assertRaises(ConfigError):
                LLMClient(dup_slot, max_paid_calls=1)

            # Unknown provider
            unk_prov = _base_cfg()
            unk_prov["roles"]["translate"][0]["provider"] = "nope"
            with self.assertRaises(ConfigError):
                LLMClient(unk_prov, max_paid_calls=1)

            # Invalid tier
            bad_tier = _base_cfg()
            bad_tier["roles"]["translate"][0]["tier"] = "vip"
            with self.assertRaises(ConfigError):
                LLMClient(bad_tier, max_paid_calls=1)

            # tools/tool_choice in config params -> ConfigError
            bad_tools = _base_cfg()
            bad_tools["roles"]["translate"][0]["params"]["tools"] = [{"type": "function"}]
            with self.assertRaises(ConfigError):
                LLMClient(bad_tools, max_paid_calls=1)

            # Relative providers_file with dict config -> ConfigError
            rel_dict = _base_cfg()
            rel_dict["providers_file"] = "providers.example.json"
            with self.assertRaises(ConfigError):
                LLMClient(rel_dict, max_paid_calls=1)

    def test_relative_providers_file_independent_of_cwd(self) -> None:
        example_cfg = Path(__file__).resolve().parents[1] / "config" / "models.example.json"
        orig_text = example_cfg.read_text(encoding="utf-8")
        env = {"GATEWAY_API_KEY": "gw", "DIRECT_A_KEY_1": "da1"}
        with tempfile.TemporaryDirectory() as other_cwd:
            old_cwd = os.getcwd()
            try:
                os.chdir(other_cwd)
                with mock.patch.dict(os.environ, env, clear=True):
                    client = LLMClient(example_cfg, max_paid_calls=1)
                    client.preflight()
                    self.assertTrue(len(client.iter_slots("translate")) >= 1)
            finally:
                os.chdir(old_cwd)
        self.assertEqual(example_cfg.read_text(encoding="utf-8"), orig_text)


class TestErrorMatrixAndCallResult(unittest.TestCase):
    def test_400_422_abort_without_fallback(self) -> None:
        for code in (400, 422):
            opener = mock.MagicMock()
            opener.open.return_value = _make_http_error(code, body="Authorization: Bearer secret_abc_123456")
            with (
                mock.patch.dict(os.environ, {"GW_KEY": "g0", "DIR_KEY_1": "d1"}, clear=True),
                _patch_post(opener),
            ):
                client = LLMClient(_base_cfg(), max_paid_calls=1)
                with self.assertRaises(BadRequestError) as ctx:
                    client.invoke_result("translate", "hi")
            self.assertEqual(opener.open.call_count, 1)
            self.assertEqual(len(ctx.exception.attempts), 1)
            self.assertEqual(ctx.exception.attempts[0].status_code, code)
            self.assertNotIn("secret_abc_123456", str(ctx.exception))

    def test_401_402_429_rotate_key_and_403_404_fallback_with_status_code(self) -> None:
        events: list[tuple[str, dict]] = []
        seen_auth: list[str] = []

        def fake_open(req, timeout=90):
            seen_auth.append(req.headers.get("Authorization", ""))
            idx = len(seen_auth) - 1
            if idx == 0:
                return _make_http_error(403, "region blocked")  # p-gw -> direct fallback, no retry
            if idx == 1:
                return _make_http_error(401, "bad key 1")       # p-dir key 0 -> rotate
            if idx == 2:
                return _make_http_error(429, "rate limit")      # p-dir key 1 -> rotate -> all fail -> fallback
            if idx == 3:
                return _make_http_error(402, "quota")           # p-dir paid key 0 -> rotate
            return _fake_http_response(
                {
                    "choices": [{"message": {"content": "partial"}, "finish_reason": "length"}],
                    # No usage field -> must remain None
                }
            )

        opener = mock.MagicMock()
        opener.open.side_effect = fake_open
        env = {"GW_KEY": "gw0", "DIR_KEY_1": "d1", "DIR_KEY_2": "d2"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            _patch_post(opener),
            mock.patch("llm_client.time.sleep") as sleep_mock,
        ):
            cfg = _base_cfg()
            cfg["providers"]["p-dir"]["max_retries"] = 0
            client = LLMClient(cfg, max_paid_calls=2, on_event=lambda ev, **kw: events.append((ev, kw)))
            res = client.invoke_result("translate", "hi")

        sleep_mock.assert_not_called()
        self.assertEqual(res.text, "partial")
        self.assertEqual(res.finish_reason, "length")
        self.assertIsNone(res.usage)
        self.assertEqual(res.slot, "dir-paid")
        self.assertEqual(res.key_index, 0)  # p-dir cursor advanced to 1 on dir-free, 402 rotated 1 -> 0
        self.assertEqual([a.key_index for a in res.attempts], [0, 0, 1, 1, 0])
        self.assertEqual(client.paid_calls, 1)  # 402 key rotation did NOT double-count paid_calls
        self.assertEqual(len(res.attempts), 5)
        fallbacks = [kw for ev, kw in events if ev == "slot_fallback"]
        self.assertEqual(fallbacks[0]["status_code"], 403)
        self.assertEqual(fallbacks[1]["status_code"], 429)

    def test_404_and_non_json_fallback(self) -> None:
        events: list[tuple[str, dict]] = []
        non_json_resp = mock.MagicMock()
        non_json_resp.status_code = 200
        non_json_resp.reason = "OK"
        non_json_resp.headers = {}
        non_json_resp.raw = None
        non_json_resp.iter_content.side_effect = lambda chunk_size=4096: iter([b"<html>bad gateway</html>"])

        opener = mock.MagicMock()
        opener.open.side_effect = [
            _make_http_error(404, "model withdrawn"),
            non_json_resp,
            _fake_http_response({"choices": [{"message": {"content": "ok-404-json"}}]}),
        ]
        env = {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            _patch_post(opener),
            mock.patch("llm_client.time.sleep") as sleep_mock,
        ):
            client = LLMClient(_base_cfg(), max_paid_calls=1, on_event=lambda ev, **kw: events.append((ev, kw)))
            res = client.invoke_result("translate", "hi")

        sleep_mock.assert_not_called()
        self.assertEqual(res.text, "ok-404-json")
        self.assertEqual(res.attempts[0].status_code, 404)
        self.assertEqual(res.attempts[1].error_type, "ProviderDown")
        self.assertIn("Invalid JSON", res.attempts[1].reason or "")
        fallbacks = [kw for ev, kw in events if ev == "slot_fallback"]
        self.assertEqual(fallbacks[0]["status_code"], 404)

    def test_content_filter_refusal_and_empty_fallback(self) -> None:
        opener = mock.MagicMock()
        opener.open.side_effect = [
            _fake_http_response({"choices": [{"message": {"content": ""}, "finish_reason": "content_filter"}]}),
            _fake_http_response({"choices": [{"message": {"content": "   "}, "finish_reason": "stop"}]}),
            _fake_http_response({"choices": [{"message": {"content": "ok-paid"}, "finish_reason": "stop"}], "usage": {"total_tokens": 12}}),
        ]
        env = {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            _patch_post(opener),
        ):
            client = LLMClient(_base_cfg(), max_paid_calls=1)
            text = client.invoke("translate", "hi")

        self.assertEqual(text, "ok-paid")
        self.assertIsNotNone(client.last_result)
        assert client.last_result is not None
        self.assertEqual(client.last_result.attempts[0].error_type, "ContentFilteredError")
        self.assertEqual(client.last_result.attempts[1].error_type, "EmptyResponseError")
        self.assertEqual(client.tokens, 12)

        # Direct call raises typed ContentFilteredError / EmptyResponseError
        opener2 = mock.MagicMock()
        opener2.open.return_value = _fake_http_response(
            {"choices": [{"message": {"content": "sorry", "refusal": "policy"}, "finish_reason": "stop"}]}
        )
        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0"}, clear=True),
            _patch_post(opener2),
        ):
            with self.assertRaises(ContentFilteredError):
                call("hi", model="m", provider_cfg=_base_cfg()["providers"]["p-gw"], timeout_s=30)

    def test_max_retries_and_wall_clock_cascade(self) -> None:
        # max_retries=0 -> no retry on 502
        opener = mock.MagicMock()
        opener.open.side_effect = [_make_http_error(502, "bad gw"), _fake_http_response({"choices": [{"message": {"content": "ok"}}]})]
        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
            _patch_post(opener),
            mock.patch("llm_client.time.sleep") as sleep_mock,
        ):
            client = LLMClient(_base_cfg(), max_paid_calls=1)
            res = client.invoke_result("translate", "hi")
        self.assertEqual(res.slot, "dir-free")
        sleep_mock.assert_not_called()

        # max_retries=1 with max_wall_s <= 2.0 -> WallTimeout before sleep(2)
        opener_to = mock.MagicMock()
        opener_to.open.side_effect = _make_http_error(503, "busy")
        with (
            mock.patch.dict(os.environ, {"DIR_KEY_1": "d1"}, clear=True),
            _patch_post(opener_to),
            mock.patch("llm_client.time.sleep") as sleep_mock2,
        ):
            cfg = _base_cfg()
            cfg["roles"]["translate"] = [cfg["roles"]["translate"][1]]  # p-dir with max_retries=1
            client_w = LLMClient(cfg, max_wall_s=1.5)
            with self.assertRaises(WallTimeout):
                client_w.invoke_result("translate", "hi")
        sleep_mock2.assert_not_called()

    def test_messages_params_merge_slot_handle_and_tools_guard(self) -> None:
        seen_bodies: list[dict] = []

        def fake_open(req, timeout=90):
            seen_bodies.append(json.loads(req.data.decode("utf-8")))
            return _fake_http_response({"choices": [{"message": {"content": '{"ok":true}'}}]})

        opener = mock.MagicMock()
        opener.open.side_effect = fake_open
        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
            _patch_post(opener),
        ):
            client = LLMClient(_base_cfg(), max_paid_calls=1)
            handle = client.iter_slots("translate")[0]
            self.assertIsInstance(handle, SlotHandle)
            client.invoke_slot(
                handle,
                messages=[{"role": "user", "content": "hi"}],
                system="sys",
                params={"response_format": {"type": "json_object"}, "temperature": 0.7},
            )
            with self.assertRaises(ValueError):
                client.invoke_result("translate", "hi", params={"tools": []})
            with self.assertRaises(ValueError):
                client.invoke_result("translate", "hi", messages=[{"role": "user", "content": "x"}])

        self.assertEqual(seen_bodies[0]["messages"], [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])
        self.assertEqual(seen_bodies[0]["temperature"], 0.7)
        self.assertEqual(seen_bodies[0]["max_tokens"], 1000)
        self.assertEqual(seen_bodies[0]["response_format"], {"type": "json_object"})

    def test_thread_safety_caps_never_exceeded(self) -> None:
        def fake_open(req, timeout=90):
            time.sleep(0.01)
            return _fake_http_response({"choices": [{"message": {"content": "ok"}}], "usage": {"total_tokens": 5}})

        opener = mock.MagicMock()
        opener.open.side_effect = fake_open
        cfg = _base_cfg()
        cfg["roles"]["translate"] = [cfg["roles"]["translate"][2]]  # paid slot only
        with (
            mock.patch.dict(os.environ, {"DIR_KEY_1": "d1"}, clear=True),
            _patch_post(opener),
        ):
            client = LLMClient(cfg, max_paid_calls=3, call_cap=5)

            def worker(_):
                try:
                    return client.invoke("translate", "hi")
                except CapHit:
                    return "cap"

            with ThreadPoolExecutor(max_workers=8) as pool:
                outs = list(pool.map(worker, range(12)))

        self.assertEqual(outs.count("ok"), 3)
        self.assertEqual(outs.count("cap"), 9)
        self.assertEqual(client.paid_calls, 3)
        self.assertEqual(client.calls, 3)
        self.assertEqual(client.tokens, 15)


class TestV11FreezeContracts(unittest.TestCase):
    def test_round_robin_start_key_and_concurrency(self) -> None:
        seen_auths: list[str] = []

        def fake_open(req, timeout=90):
            seen_auths.append(req.get_header("Authorization"))
            return _fake_http_response({"choices": [{"message": {"content": "ok"}}]})

        opener = mock.MagicMock()
        opener.open.side_effect = fake_open
        cfg = {
            "schema_version": 1,
            "providers": {
                "p-rr": {
                    "base_url": "https://example.invalid/v1/chat/completions",
                    "secret_names": ["K0", "K1", "K2"],
                    "timeout_s": 30,
                }
            },
            "roles": {"r": [{"name": "s0", "model": "m", "provider": "p-rr", "tier": "free"}]},
        }
        with (
            mock.patch.dict(os.environ, {"K0": "sec0", "K1": "sec1", "K2": "sec2"}, clear=True),
            _patch_post(opener),
        ):
            client = LLMClient(cfg)
            r0 = client.invoke_result("r", "hi")
            r1 = client.invoke_result("r", "hi")
            r2 = client.invoke_result("r", "hi")
            r3 = client.invoke_result("r", "hi")
        self.assertEqual([r0.key_index, r1.key_index, r2.key_index, r3.key_index], [0, 1, 2, 0])
        self.assertEqual(seen_auths, ["Bearer sec0", "Bearer sec1", "Bearer sec2", "Bearer sec0"])

        # Rotation on 429 preserves original 0-based key_index
        opener2 = mock.MagicMock()
        opener2.open.side_effect = [
            _make_http_error(429, "rate"),
            _fake_http_response({"choices": [{"message": {"content": "ok"}}]}),
        ]
        with (
            mock.patch.dict(os.environ, {"K0": "sec0", "K1": "sec1", "K2": "sec2"}, clear=True),
            _patch_post(opener2),
        ):
            c2 = LLMClient(cfg)
            c2._rr_cursors["p-rr"] = 2  # start at K2, 429 wraps to K0
            res = c2.invoke_result("r", "hi")
        self.assertEqual(res.key_index, 0)
        self.assertEqual([a.key_index for a in res.attempts], [2, 0])

    def test_status_defaults_408_5xx_4xx_and_empty_choices(self) -> None:
        for code in (408, 500, 522):
            opener = mock.MagicMock()
            opener.open.side_effect = [
                _make_http_error(code, "transient"),
                _fake_http_response({"choices": [{"message": {"content": "recovered"}}]}),
            ]
            with (
                mock.patch.dict(os.environ, {"DIR_KEY_1": "d1"}, clear=True),
                _patch_post(opener),
                mock.patch("llm_client.time.sleep") as sleep_mock,
            ):
                res = call("hi", model="m", provider_cfg=_base_cfg()["providers"]["p-dir"], timeout_s=30)
            self.assertEqual(res.text, "recovered")
            sleep_mock.assert_called_once_with(2)

        # Unlisted 4xx (e.g. 418 / 451) -> ProviderDown fallback without retry
        for code in (418, 451):
            opener_4xx = mock.MagicMock()
            opener_4xx.open.side_effect = [
                _make_http_error(code, "client-other"),
                _fake_http_response({"choices": [{"message": {"content": "fallback"}}]}),
            ]
            with (
                mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
                _patch_post(opener_4xx),
                mock.patch("llm_client.time.sleep") as sleep_mock,
            ):
                client = LLMClient(_base_cfg(), max_paid_calls=1)
                res = client.invoke_result("translate", "hi")
            self.assertEqual(res.slot, "dir-free")
            self.assertEqual(res.attempts[0].status_code, code)
            sleep_mock.assert_not_called()

        # choices=[] -> EmptyResponseError fallback
        opener_empty = mock.MagicMock()
        opener_empty.open.side_effect = [
            _fake_http_response({"choices": []}),
            _fake_http_response({"choices": [{"message": {"content": "ok"}}]}),
        ]
        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
            _patch_post(opener_empty),
        ):
            client = LLMClient(_base_cfg(), max_paid_calls=1)
            res = client.invoke_result("translate", "hi")
        self.assertEqual(res.attempts[0].error_type, "EmptyResponseError")
        self.assertEqual(res.slot, "dir-free")

    def test_role_field_and_base_url_verbatim(self) -> None:
        seen_urls: list[str] = []

        def fake_open(req, timeout=90):
            seen_urls.append(req.full_url)
            return _fake_http_response({"choices": [{"message": {"content": "ok"}}]})

        opener = mock.MagicMock()
        opener.open.side_effect = fake_open
        cfg = {
            "schema_version": 1,
            "providers": {
                "p": {
                    "base_url": "  https://example.invalid/custom/endpoint  ",
                    "secret_names": ["K1"],
                    "timeout_s": 30,
                }
            },
            "roles": {"summarize": [{"name": "s0", "model": "m", "provider": "p", "tier": "free"}]},
        }
        with (
            mock.patch.dict(os.environ, {"K1": "sec1"}, clear=True),
            _patch_post(opener),
        ):
            client = LLMClient(cfg)
            res = client.invoke_result("summarize", "hi")
            direct = call("hi", model="m", provider_cfg=cfg["providers"]["p"], timeout_s=30)
        self.assertEqual(res.role, "summarize")
        self.assertEqual(res.attempts[0].role, "summarize")
        self.assertEqual(direct.role, "direct")
        self.assertEqual(seen_urls, ["https://example.invalid/custom/endpoint", "https://example.invalid/custom/endpoint"])

    def test_surrogate_removed(self) -> None:
        cfg = {
            "schema_version": 1,
            "providers": {
                "p": {"base_url": "https://example.invalid/v1/chat/completions", "auth_mode": "surrogate", "secret_names": ["K1"]}
            },
            "roles": {"r": [{"model": "m", "provider": "p", "tier": "free"}]},
        }
        with mock.patch.dict(os.environ, {"K1": "sec1"}, clear=True):
            with self.assertRaises(ConfigError):
                LLMClient(cfg)
            with self.assertRaises(ConfigError):
                call("hi", model="m", provider_cfg=cfg["providers"]["p"], timeout_s=30)

    def test_custom_headers_and_validation(self) -> None:
        seen_headers: list[dict[str, str]] = []

        def fake_open(req, timeout=90):
            seen_headers.append({k.lower(): v for k, v in req.header_items()})
            return _fake_http_response({"choices": [{"message": {"content": "ok"}}]})

        opener = mock.MagicMock()
        opener.open.side_effect = fake_open
        cfg = {
            "schema_version": 1,
            "providers": {
                "p": {
                    "base_url": "https://example.invalid/v1/chat/completions",
                    "secret_names": ["K1"],
                    "timeout_s": 30,
                    "headers": {"X-Title": "my-app", "authorization": "Bearer evil"},
                }
            },
            "roles": {"r": [{"model": "m", "provider": "p", "tier": "free"}]},
        }
        with (
            mock.patch.dict(os.environ, {"K1": "real-sec"}, clear=True),
            _patch_post(opener),
        ):
            client = LLMClient(cfg)
            client.invoke("r", "hi")
        self.assertEqual(seen_headers[0]["x-title"], "my-app")
        self.assertEqual(seen_headers[0]["authorization"], "Bearer real-sec")

        bad_cfg = {
            "schema_version": 1,
            "providers": {
                "p": {
                    "base_url": "https://example.invalid/v1/chat/completions",
                    "secret_names": ["K1"],
                    "headers": {"X-Bad": 123},
                }
            },
            "roles": {"r": [{"model": "m", "provider": "p", "tier": "free"}]},
        }
        with mock.patch.dict(os.environ, {"K1": "real-sec"}, clear=True):
            with self.assertRaises(ConfigError):
                LLMClient(bad_cfg)

    def test_usage_normalization_and_tokens(self) -> None:
        opener = mock.MagicMock()
        opener.open.side_effect = [
            _fake_http_response({"choices": [{"message": {"content": "a"}}], "usage": {"input_tokens": 10, "output_tokens": 20}}),
            _fake_http_response({"choices": [{"message": {"content": "b"}}]}),
        ]
        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
            _patch_post(opener),
        ):
            client = LLMClient(_base_cfg(), max_paid_calls=1)
            r1 = client.invoke_result("translate", "hi")
            r2 = client.invoke_result("translate", "hi")
        self.assertEqual(r1.usage, {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30})
        self.assertEqual(client.tokens, 30)
        self.assertIsNone(r2.usage)

    def test_emit_exception_isolation_and_strict_timeout_validation(self) -> None:
        def boom_event(event, **kw):
            raise RuntimeError("telemetry down")

        opener = mock.MagicMock()
        opener.open.return_value = _fake_http_response({"choices": [{"message": {"content": "ok"}}]})
        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
            _patch_post(opener),
        ):
            client = LLMClient(_base_cfg(), max_paid_calls=1, on_event=boom_event)
            res = client.invoke_result("translate", "hi")
        self.assertEqual(res.text, "ok")

        for bad_to in (0, -1.5, True, float("nan"), float("inf")):
            cfg = _base_cfg()
            cfg["providers"]["p-gw"]["timeout_s"] = bad_to
            with mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True):
                with self.assertRaises(ConfigError):
                    LLMClient(cfg, max_paid_calls=1)

        cfg_long = _base_cfg()
        cfg_long["defaults"]["call_timeout_s"] = 300.5
        with mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True):
            c_long = LLMClient(cfg_long, max_paid_calls=1)
            c_long.preflight()


class TestV12DeadlineAndAtomic(unittest.TestCase):
    def test_slow_heartbeat_breaches_timeout_s_closes_and_falls_back(self) -> None:
        clock = [0.0]

        def fake_monotonic() -> float:
            return clock[0]

        class SlowHeartbeatResp:
            status_code = 200
            reason = "OK"
            headers: dict = {}
            raw = None

            def __init__(self) -> None:
                self.closed = False
                self.reads = 0

            def iter_content(self, chunk_size: int = 4096):
                while True:
                    self.reads += 1
                    clock[0] += 0.6
                    yield b" "

            def close(self) -> None:
                self.closed = True

        slow1 = SlowHeartbeatResp()
        slow2 = SlowHeartbeatResp()
        ok_resp = _fake_http_response({"choices": [{"message": {"content": "ok-fallback"}}]})
        opener = mock.MagicMock()
        opener.open.side_effect = [slow1, slow2, ok_resp]

        cfg = _base_cfg()
        cfg["providers"]["p-gw"]["timeout_s"] = 1
        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
            _patch_post(opener),
            mock.patch("llm_client.time.monotonic", side_effect=fake_monotonic),
            mock.patch("llm_client.time.sleep"),
        ):
            client = LLMClient(cfg, max_paid_calls=1)
            res = client.invoke_result("translate", "hi")

        self.assertEqual(res.text, "ok-fallback")
        self.assertEqual(res.slot, "dir-free")
        self.assertTrue(slow1.closed)
        self.assertTrue(slow2.closed)
        self.assertEqual(len(res.attempts), 3)
        self.assertEqual(res.attempts[0].error_type, "ProviderDown")
        self.assertEqual(res.attempts[1].error_type, "ProviderDown")

    def test_slow_heartbeat_breaches_max_wall_s_raises_wall_timeout_directly(self) -> None:
        clock = [0.0]

        def fake_monotonic() -> float:
            return clock[0]

        class SlowHeartbeatResp:
            status_code = 200
            reason = "OK"
            headers: dict = {}
            raw = None

            def __init__(self) -> None:
                self.closed = False

            def iter_content(self, chunk_size: int = 4096):
                while True:
                    clock[0] += 0.8
                    yield b" "

            def close(self) -> None:
                self.closed = True

        slow = SlowHeartbeatResp()
        opener = mock.MagicMock()
        opener.open.side_effect = [slow, _fake_http_response({"choices": [{"message": {"content": "should-not-run"}}]})]

        cfg = _base_cfg()
        cfg["providers"]["p-gw"]["timeout_s"] = 10
        cfg["providers"]["p-gw"]["max_retries"] = 0
        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
            _patch_post(opener),
            mock.patch("llm_client.time.monotonic", side_effect=fake_monotonic),
        ):
            client = LLMClient(cfg, max_paid_calls=1, max_wall_s=1.0)
            with self.assertRaises(WallTimeout) as ctx:
                client.invoke_result("translate", "hi")

        self.assertTrue(slow.closed)
        self.assertEqual(opener.open.call_count, 1)
        self.assertEqual(len(ctx.exception.attempts), 1)
        self.assertEqual(ctx.exception.attempts[0].error_type, "WallTimeout")

    def test_http_error_reads_bounded_512_bytes_and_closes(self) -> None:
        read_sizes: list[int] = []
        closed = [False]

        class LargeErrorFP:
            def read(self, n: int = -1, decode_content: bool = True) -> bytes:
                read_sizes.append(n)
                return (b"X" * 4096)[:n] if n > 0 else b"X" * 4096

        err = _make_http_error(403, reason="Forbidden")
        err.raw = LargeErrorFP()
        err.close.side_effect = lambda: closed.__setitem__(0, True)
        opener = mock.MagicMock()
        opener.open.side_effect = [err, _fake_http_response({"choices": [{"message": {"content": "ok"}}]})]

        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
            _patch_post(opener),
        ):
            client = LLMClient(_base_cfg(), max_paid_calls=1)
            res = client.invoke_result("translate", "hi")

        self.assertEqual(res.text, "ok")
        self.assertEqual(read_sizes, [512])
        self.assertTrue(closed[0])

    def test_response_exceeding_max_bytes_closes_and_falls_back(self) -> None:
        class HugeResp:
            status_code = 200
            reason = "OK"
            headers: dict = {}
            raw = None

            def __init__(self) -> None:
                self.closed = False

            def iter_content(self, chunk_size: int = 4096):
                while True:
                    yield b"A" * 4096

            def close(self) -> None:
                self.closed = True

        huge = HugeResp()
        opener = mock.MagicMock()
        opener.open.side_effect = [huge, _fake_http_response({"choices": [{"message": {"content": "recovered"}}]})]

        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
            _patch_post(opener),
            mock.patch.object(llm_client, "_MAX_RESPONSE_BYTES", 8192),
        ):
            # Re-bind default max_bytes via wrapper since Python evaluates default args at def time
            orig_read_bounded = llm_client._read_bounded
            with mock.patch.object(
                llm_client,
                "_read_bounded",
                side_effect=lambda resp, ad, wd: orig_read_bounded(resp, ad, wd, max_bytes=8192),
            ):
                client = LLMClient(_base_cfg(), max_paid_calls=1)
                res = client.invoke_result("translate", "hi")

        self.assertEqual(res.text, "recovered")
        self.assertEqual(res.slot, "dir-free")
        self.assertTrue(huge.closed)
        self.assertIn("max_bytes", res.attempts[0].reason or "")

    def test_parse_chat_response_atomic_cases(self) -> None:
        with self.assertRaises(ProviderDown):
            llm_client._parse_response("openai_chat", b"{not-json")
        with self.assertRaises(EmptyResponseError):
            llm_client._parse_response("openai_chat", json.dumps({"choices": []}).encode("utf-8"))
        with self.assertRaises(ContentFilteredError):
            llm_client._parse_response(
                "openai_chat",
                json.dumps({"choices": [{"finish_reason": "content_filter", "message": {"content": "x"}}]}).encode("utf-8"),
            )
        with self.assertRaises(ContentFilteredError):
            llm_client._parse_response(
                "openai_chat",
                json.dumps({"choices": [{"message": {"refusal": "nope", "content": ""}}]}).encode("utf-8"),
            )
        with self.assertRaises(EmptyResponseError):
            llm_client._parse_response(
                "openai_chat",
                json.dumps({"choices": [{"message": {"content": "   "}}]}).encode("utf-8"),
            )
        text, finish, usage, _, _ = llm_client._parse_response(
            "openai_chat",
            json.dumps(
                {
                    "choices": [{"finish_reason": "stop", "message": {"content": "hello"}}],
                    "usage": {"input_tokens": 3, "output_tokens": 4},
                }
            ).encode("utf-8"),
        )
        self.assertEqual(text, "hello")
        self.assertEqual(finish, "stop")
        self.assertEqual(usage, {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7})


class TestV121ChunkedLoopback(unittest.TestCase):
    def _start_server(self, stop_event: threading.Event):
        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length > 0:
                    self.rfile.read(length)
                if self.path == "/ok":
                    body = json.dumps({"choices": [{"message": {"content": "loopback-ok"}}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    self.wfile.flush()
                    return
                if self.path == "/slow":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    chunk = b": OPENROUTER PROCESSING\r\n"
                    frame = f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n"
                    try:
                        while not stop_event.is_set():
                            self.wfile.write(frame)
                            self.wfile.flush()
                            if stop_event.wait(0.05):
                                break
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    return
                if self.path == "/drop":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    try:
                        self.wfile.write(b"64\r\n0123456789")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    self.close_connection = True
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        srv.daemon_threads = True
        thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        return srv, thread

    def test_real_chunked_keepalive_breaches_timeout_s_and_falls_back(self) -> None:
        stop_event = threading.Event()
        srv, thread = self._start_server(stop_event)
        try:
            port = srv.server_address[1]
            cfg = {
                "schema_version": 1,
                "defaults": {"call_timeout_s": 5, "max_retries": 0},
                "providers": {
                    "p1": {
                        "base_url": f"http://127.0.0.1:{port}/slow",
                        "secret_names": ["K1"],
                        "timeout_s": 1,
                        "max_retries": 0,
                    },
                    "p2": {
                        "base_url": f"http://127.0.0.1:{port}/ok",
                        "secret_names": ["K2"],
                        "timeout_s": 5,
                    },
                },
                "roles": {
                    "r": [
                        {"name": "s1", "model": "m1", "provider": "p1", "tier": "free"},
                        {"name": "s2", "model": "m2", "provider": "p2", "tier": "free"},
                    ]
                },
            }
            with mock.patch.dict(os.environ, {"K1": "s1", "K2": "s2"}, clear=True):
                client = LLMClient(cfg)
                t0 = time.monotonic()
                res = client.invoke_result("r", "hi")
                elapsed = time.monotonic() - t0
            self.assertEqual(res.text, "loopback-ok")
            self.assertEqual(res.slot, "s2")
            self.assertEqual(res.attempts[0].error_type, "ProviderDown")
            self.assertLess(elapsed, 1.8)
        finally:
            stop_event.set()
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2.0)
            self.assertFalse(thread.is_alive())

    def test_real_chunked_keepalive_breaches_max_wall_s_raises_wall_timeout(self) -> None:
        stop_event = threading.Event()
        srv, thread = self._start_server(stop_event)
        try:
            port = srv.server_address[1]
            cfg = {
                "schema_version": 1,
                "defaults": {"call_timeout_s": 10, "max_retries": 1},
                "providers": {
                    "p1": {
                        "base_url": f"http://127.0.0.1:{port}/slow",
                        "secret_names": ["K1"],
                        "timeout_s": 10,
                    },
                    "p2": {
                        "base_url": f"http://127.0.0.1:{port}/ok",
                        "secret_names": ["K2"],
                        "timeout_s": 5,
                    },
                },
                "roles": {
                    "r": [
                        {"name": "s1", "model": "m1", "provider": "p1", "tier": "free"},
                        {"name": "s2", "model": "m2", "provider": "p2", "tier": "free"},
                    ]
                },
            }
            with mock.patch.dict(os.environ, {"K1": "s1", "K2": "s2"}, clear=True):
                client = LLMClient(cfg, max_wall_s=0.3)
                t0 = time.monotonic()
                with self.assertRaises(WallTimeout) as cm:
                    client.invoke_result("r", "hi")
                elapsed = time.monotonic() - t0
            self.assertEqual(len(cm.exception.attempts), 1)
            self.assertEqual(cm.exception.attempts[0].error_type, "WallTimeout")
            self.assertLess(elapsed, 0.8)
        finally:
            stop_event.set()
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2.0)
            self.assertFalse(thread.is_alive())

    def test_real_chunked_incomplete_read_falls_back_as_provider_down(self) -> None:
        stop_event = threading.Event()
        srv, thread = self._start_server(stop_event)
        try:
            port = srv.server_address[1]
            cfg = {
                "schema_version": 1,
                "defaults": {"call_timeout_s": 5, "max_retries": 0},
                "providers": {
                    "p1": {
                        "base_url": f"http://127.0.0.1:{port}/drop",
                        "secret_names": ["K1"],
                        "timeout_s": 5,
                        "max_retries": 0,
                    },
                    "p2": {
                        "base_url": f"http://127.0.0.1:{port}/ok",
                        "secret_names": ["K2"],
                        "timeout_s": 5,
                    },
                },
                "roles": {
                    "r": [
                        {"name": "s1", "model": "m1", "provider": "p1", "tier": "free"},
                        {"name": "s2", "model": "m2", "provider": "p2", "tier": "free"},
                    ]
                },
            }
            with mock.patch.dict(os.environ, {"K1": "s1", "K2": "s2"}, clear=True):
                client = LLMClient(cfg)
                res = client.invoke_result("r", "hi")
            self.assertEqual(res.text, "loopback-ok")
            self.assertEqual(res.slot, "s2")
            self.assertEqual(res.attempts[0].error_type, "ProviderDown")
            self.assertIn("Net/timeout:", res.attempts[0].reason or "")
        finally:
            stop_event.set()
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2.0)
            self.assertFalse(thread.is_alive())

    def test_chunked_encoding_error_during_iter_content_triggers_fallback(self) -> None:
        class _ChunkedEncodingErrorResponse:
            status_code = 200
            reason = "OK"
            headers: dict = {}
            raw = None

            def __init__(self) -> None:
                self.closed = False

            def iter_content(self, chunk_size: int = 4096):
                yield b'{"choices": [{"message": {"content": "partial"'
                raise requests.exceptions.ChunkedEncodingError("chunked encoding error mid-stream")

            def close(self) -> None:
                self.closed = True

        failing_resp = _ChunkedEncodingErrorResponse()
        fallback_resp = _fake_http_response(
            {"choices": [{"message": {"content": "fallback-after-chunked-error"}}]}
        )
        opener = mock.MagicMock()
        opener.open.side_effect = [failing_resp, fallback_resp]

        cfg = _base_cfg()
        cfg["providers"]["p-gw"]["max_retries"] = 0
        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
            _patch_post(opener),
        ):
            client = LLMClient(cfg, max_paid_calls=1)
            res = client.invoke_result("translate", "hi")

        self.assertEqual(res.text, "fallback-after-chunked-error")
        self.assertEqual(res.slot, "dir-free")
        self.assertEqual(len(res.attempts), 2)
        self.assertEqual(res.attempts[0].error_type, "ProviderDown")
        self.assertTrue(res.attempts[1].ok)
        self.assertTrue(failing_resp.closed)

    def test_chunked_encoding_error_respects_max_retries_then_fallback(self) -> None:
        class _ChunkedEncodingErrorResponse:
            status_code = 200
            reason = "OK"
            headers: dict = {}
            raw = None

            def __init__(self) -> None:
                self.closed = False

            def iter_content(self, chunk_size: int = 4096):
                yield b'{"choices": [{"message": {"content": "partial"'
                raise requests.exceptions.ChunkedEncodingError("chunked encoding error mid-stream")

            def close(self) -> None:
                self.closed = True

        first_resp = _ChunkedEncodingErrorResponse()
        retry_resp = _ChunkedEncodingErrorResponse()
        fallback_resp = _fake_http_response(
            {"choices": [{"message": {"content": "fallback-after-chunked-retries"}}]}
        )
        opener = mock.MagicMock()
        opener.open.side_effect = [first_resp, retry_resp, fallback_resp]

        cfg = _base_cfg()
        cfg["providers"]["p-gw"]["max_retries"] = 1
        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
            _patch_post(opener),
            mock.patch("llm_client.time.sleep") as sleep_mock,
        ):
            client = LLMClient(cfg, max_paid_calls=1)
            res = client.invoke_result("translate", "hi")

        self.assertEqual(res.text, "fallback-after-chunked-retries")
        self.assertEqual(res.slot, "dir-free")
        self.assertEqual(opener.open.call_count, 3)
        self.assertEqual(len(res.attempts), 3)
        self.assertEqual(res.attempts[0].error_type, "ProviderDown")
        self.assertEqual(res.attempts[1].error_type, "ProviderDown")
        self.assertTrue(res.attempts[2].ok)
        self.assertTrue(first_resp.closed)
        self.assertTrue(retry_resp.closed)
        sleep_mock.assert_called_once_with(2)

    def test_connection_error_during_iter_content_triggers_fallback(self) -> None:
        class _ConnectionErrorResponse:
            status_code = 200
            reason = "OK"
            headers: dict = {}
            raw = None

            def __init__(self) -> None:
                self.closed = False

            def iter_content(self, chunk_size: int = 4096):
                yield b'{"choices": [{"message": {"content": "partial"'
                raise ConnectionError("connection dropped mid-stream")

            def close(self) -> None:
                self.closed = True

        failing_resp = _ConnectionErrorResponse()
        fallback_resp = _fake_http_response(
            {"choices": [{"message": {"content": "fallback-after-connection-error"}}]}
        )
        opener = mock.MagicMock()
        opener.open.side_effect = [failing_resp, fallback_resp]

        cfg = _base_cfg()
        cfg["providers"]["p-gw"]["max_retries"] = 0
        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
            _patch_post(opener),
        ):
            client = LLMClient(cfg, max_paid_calls=1)
            res = client.invoke_result("translate", "hi")

        self.assertEqual(res.text, "fallback-after-connection-error")
        self.assertEqual(res.slot, "dir-free")
        self.assertEqual(len(res.attempts), 2)
        self.assertEqual(res.attempts[0].error_type, "ProviderDown")
        self.assertIn("Net/timeout:", res.attempts[0].reason or "")
        self.assertTrue(res.attempts[1].ok)
        self.assertTrue(failing_resp.closed)

    def test_connection_error_respects_max_retries_then_fallback(self) -> None:
        class _ConnectionErrorResponse:
            status_code = 200
            reason = "OK"
            headers: dict = {}
            raw = None

            def __init__(self) -> None:
                self.closed = False

            def iter_content(self, chunk_size: int = 4096):
                yield b'{"choices": [{"message": {"content": "partial"'
                raise ConnectionError("connection dropped mid-stream")

            def close(self) -> None:
                self.closed = True

        first_resp = _ConnectionErrorResponse()
        retry_resp = _ConnectionErrorResponse()
        fallback_resp = _fake_http_response(
            {"choices": [{"message": {"content": "fallback-after-connection-retries"}}]}
        )
        opener = mock.MagicMock()
        opener.open.side_effect = [first_resp, retry_resp, fallback_resp]

        cfg = _base_cfg()
        cfg["providers"]["p-gw"]["max_retries"] = 1
        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
            _patch_post(opener),
            mock.patch("llm_client.time.sleep") as sleep_mock,
        ):
            client = LLMClient(cfg, max_paid_calls=1)
            res = client.invoke_result("translate", "hi")

        self.assertEqual(res.text, "fallback-after-connection-retries")
        self.assertEqual(res.slot, "dir-free")
        self.assertEqual(opener.open.call_count, 3)
        self.assertEqual(len(res.attempts), 3)
        self.assertEqual(res.attempts[0].error_type, "ProviderDown")
        self.assertEqual(res.attempts[1].error_type, "ProviderDown")
        self.assertIn("Net/timeout:", res.attempts[0].reason or "")
        self.assertIn("Net/timeout:", res.attempts[1].reason or "")
        self.assertTrue(res.attempts[2].ok)
        self.assertTrue(first_resp.closed)
        self.assertTrue(retry_resp.closed)
        sleep_mock.assert_called_once_with(2)

    def test_mid_read_connection_reset_retry_fallback_and_wall_timeout(self) -> None:
        class _ResetResp:
            status_code = 200
            reason = "OK"
            headers: dict = {}
            raw = None

            def __init__(self, delay_s: float = 0.0) -> None:
                self.delay_s = delay_s
                self.closed = False

            def iter_content(self, chunk_size: int = 4096):
                if self.delay_s > 0:
                    time.sleep(self.delay_s)
                raise ConnectionResetError(54, "Connection reset by peer")
                yield b""  # pragma: no cover

            def close(self) -> None:
                self.closed = True

        cfg = _base_cfg()
        cfg["providers"]["p-gw"]["max_retries"] = 1
        env = {"GW_KEY": "k1", "DIR_KEY_1": "k2", "DIR_KEY_2": "k3"}
        with mock.patch.dict(os.environ, env, clear=True):
            client = LLMClient(cfg, max_paid_calls=5)
            with mock.patch("llm_client.time.sleep") as sleep_mock, mock.patch(
                "requests.Session.post",
                autospec=True,
                side_effect=[
                    _ResetResp(),
                    _ResetResp(),
                    _fake_http_response({"choices": [{"message": {"content": "recovered-after-reset"}}]}),
                ],
            ):
                res = client.invoke_result("translate", "hi")

        self.assertEqual(res.text, "recovered-after-reset")
        self.assertEqual(res.slot, "dir-free")
        self.assertEqual(len(res.attempts), 3)
        self.assertEqual(res.attempts[0].error_type, "ProviderDown")
        self.assertEqual(res.attempts[1].error_type, "ProviderDown")
        self.assertTrue(res.attempts[2].ok)
        sleep_mock.assert_called_once_with(2)

        with mock.patch.dict(os.environ, env, clear=True):
            client = LLMClient(cfg, max_paid_calls=5, max_wall_s=0.02)
            with mock.patch(
                "requests.Session.post",
                autospec=True,
                side_effect=[
                    _ResetResp(delay_s=0.05),
                    _fake_http_response({"choices": [{"message": {"content": "should-not-fallback"}}]}),
                ],
            ):
                with self.assertRaises(WallTimeout) as ctx:
                    client.invoke_result("translate", "hi")

        self.assertEqual(len(ctx.exception.attempts), 1)
        self.assertEqual(ctx.exception.attempts[0].error_type, "WallTimeout")


class TestV20UniversalCore(unittest.TestCase):
    def test_strict_unknown_keys_and_no_legacy_overrides(self) -> None:
        cfg = _base_cfg()
        with self.assertRaises(TypeError):
            LLMClient(cfg, providers={})  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            LLMClient(cfg, roles={})  # type: ignore[call-arg]

        bad_cases = [
            ("top", {**cfg, "extra_top": 1}),
            ("defaults", {**cfg, "defaults": {**cfg["defaults"], "unknown_def": 1}}),
            ("provider_mc", {**cfg, "providers": {**cfg["providers"], "p-gw": {**cfg["providers"]["p-gw"], "max_concurrency": 2}}}),
            ("provider_rot", {**cfg, "providers": {**cfg["providers"], "p-gw": {**cfg["providers"]["p-gw"], "retry_on_transient": True}}}),
            ("slot_mc", {**cfg, "roles": {"translate": [{**cfg["roles"]["translate"][0], "max_concurrency": 1}]}}),
        ]
        for label, bad_cfg in bad_cases:
            with self.subTest(label=label), self.assertRaises(ConfigError):
                LLMClient(bad_cfg, max_paid_calls=1)

        with tempfile.TemporaryDirectory() as td:
            pf = Path(td) / "providers.json"
            pf.write_text(json.dumps({"schema_version": 1, "providers": cfg["providers"], "bogus": True}), encoding="utf-8")
            with self.assertRaises(ConfigError):
                LLMClient({**cfg, "providers_file": str(pf)}, max_paid_calls=1)

    def test_parse_retry_after_rfc9110(self) -> None:
        self.assertEqual(llm_client._parse_retry_after("7"), 7.0)
        self.assertEqual(llm_client._parse_retry_after(" 0 "), 0.0)
        self.assertIsNone(llm_client._parse_retry_after("-5"))
        self.assertIsNone(llm_client._parse_retry_after("not-a-date"))
        self.assertIsNone(llm_client._parse_retry_after(None))
        # Past HTTP-date -> clamped to 0.0
        self.assertEqual(llm_client._parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT"), 0.0)
        # Future HTTP-date (both GMT and timezone-naive)
        import datetime
        from email.utils import format_datetime
        fut = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=5)
        parsed = llm_client._parse_retry_after(format_datetime(fut, usegmt=True))
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertGreater(parsed, 1.0)
        self.assertLessEqual(parsed, 6.0)
        naive_str = fut.strftime("%a, %d %b %Y %H:%M:%S")
        parsed_naive = llm_client._parse_retry_after(naive_str)
        self.assertIsNotNone(parsed_naive)
        assert parsed_naive is not None
        self.assertGreater(parsed_naive, 1.0)

    def test_call_requires_timeout_s_and_no_default_90(self) -> None:
        with self.assertRaises(TypeError):
            call("hi", model="m", provider_cfg=_base_cfg()["providers"]["p-gw"])  # type: ignore[call-arg]
        cfg_no_to = {
            "schema_version": 1,
            "providers": {"p": {"base_url": "https://example.invalid/v1", "secret_names": ["K1"]}},
            "roles": {"r": [{"name": "s", "model": "m", "provider": "p", "tier": "free"}]},
        }
        with mock.patch.dict(os.environ, {"K1": "secret-1"}, clear=True):
            c = LLMClient(cfg_no_to)
            with self.assertRaises(ConfigError):
                c.preflight()
            with self.assertRaises(ConfigError):
                c.invoke("r", "hi")

    def test_profile_1_multi_key_free_pool_zero_wait_rotation(self) -> None:
        cfg = {
            "schema_version": 1,
            "defaults": {"call_timeout_s": 30, "max_retries": 0},
            "providers": {
                "p-free": {"base_url": "https://example.invalid/free", "secret_names": ["FK1", "FK2"]},
                "p-bak": {"base_url": "https://example.invalid/bak", "secret_names": ["BK1"]},
            },
            "roles": {
                "batch": [
                    {"name": "free-pool", "model": "m1", "provider": "p-free", "tier": "free"},
                    {"name": "free-bak", "model": "m2", "provider": "p-bak", "tier": "free"},
                ]
            },
        }
        opener = mock.MagicMock()
        opener.open.side_effect = [
            _make_http_error(401, "bad key"),
            _make_http_error(429, "rate limit"),
            _fake_http_response({"choices": [{"message": {"content": "from-bak"}}]}),
        ]
        with (
            mock.patch.dict(os.environ, {"FK1": "s1", "FK2": "s2", "BK1": "b1"}, clear=True),
            _patch_post(opener),
            mock.patch("llm_client.time.sleep") as sleep_mock,
        ):
            client = LLMClient(cfg)
            client.preflight(["batch"])
            res = client.invoke_result("batch", "hi")
        self.assertEqual(res.slot, "free-bak")
        self.assertEqual(res.text, "from-bak")
        self.assertEqual([a.status_code for a in res.attempts], [401, 429, 200])
        sleep_mock.assert_not_called()

    def test_profile_2_single_key_paid_429_retry_after_and_accounting(self) -> None:
        cfg = {
            "schema_version": 1,
            "defaults": {"call_timeout_s": 30, "max_retries": 1, "retry_backoff_s": 2.0, "max_retry_wait_s": 5.0},
            "providers": {
                "p-paid": {"base_url": "https://example.invalid/paid", "secret_names": ["PK1"]},
            },
            "roles": {
                "news_leg": [{"name": "paid-slot", "model": "gpt-paid", "provider": "p-paid", "tier": "paid"}]
            },
        }
        err_429 = _make_http_error(429, "slow down", "Too Many", headers={"Retry-After": "12"})
        opener = mock.MagicMock()
        opener.open.side_effect = [err_429, _fake_http_response({"choices": [{"message": {"content": "paid-ok"}}]})]
        with (
            mock.patch.dict(os.environ, {"PK1": "pk-secret"}, clear=True),
            _patch_post(opener),
            mock.patch("llm_client.time.sleep") as sleep_mock,
        ):
            client = LLMClient(cfg, max_paid_calls=2)
            client.preflight(["news_leg"])
            res = client.invoke_result("news_leg", "analyze")
        self.assertEqual(res.text, "paid-ok")
        self.assertEqual(client.paid_calls, 1)
        self.assertEqual(len(res.attempts), 2)
        self.assertEqual([a.status_code for a in res.attempts], [429, 200])
        sleep_mock.assert_called_once_with(5.0)  # Retry-After=12 capped by max_retry_wait_s=5.0

    def test_profile_3_mixed_shared_config_preflight_isolation_and_dual_paid_guard(self) -> None:
        cfg = {
            "schema_version": 1,
            "providers": {
                "p-free": {"base_url": "https://example.invalid/free", "secret_names": ["FK1"], "timeout_s": 15},
                "p-unused": {"base_url": "https://example.invalid/unused", "secret_names": ["MISSING_UNUSED"]},
                "p-paid": {"base_url": "https://example.invalid/paid", "secret_names": ["PK1"], "timeout_s": 20},
            },
            "roles": {
                "free_role": [{"name": "f1", "model": "m-f", "provider": "p-free", "tier": "free"}],
                "unused_role": [{"name": "u1", "model": "m-u", "provider": "p-unused", "tier": "paid"}],
                "news_leg": [{"name": "p1", "model": "m-p", "provider": "p-paid", "tier": "paid"}],
            },
        }
        with mock.patch.dict(os.environ, {"FK1": "fk-1", "PK1": "pk-1"}, clear=True):
            # __init__ succeeds even though unused_role has missing secret, no timeout, and max_paid_calls=None
            client = LLMClient(cfg, max_paid_calls=None)
            client.preflight(["free_role"])  # Isolates to free_role only
            with self.assertRaises(ConfigError):
                client.preflight(["nonexistent_role"])
            with self.assertRaises(ConfigError):
                client.preflight(["news_leg"])  # Dual guard #1: preflight blocks uncapped paid
            paid_handle = client.iter_slots("news_leg")[0]
            with self.assertRaises(ConfigError):
                client.invoke_slot(paid_handle, "hi")  # Dual guard #2: invoke_slot blocks uncapped paid

    def test_profile_4_long_generation_float_timeout_and_params_passthrough(self) -> None:
        cfg = {
            "schema_version": 1,
            "providers": {
                "p-long": {"base_url": "https://example.invalid/long", "secret_names": ["LK1"], "timeout_s": 300.5},
            },
            "roles": {
                "reasoning": [
                    {
                        "name": "r1",
                        "model": "reasoner",
                        "provider": "p-long",
                        "tier": "free",
                        "params": {"reasoning_effort": "high"},
                    }
                ]
            },
        }
        seen_bodies: list[dict] = []
        seen_timeouts: list[float] = []

        def fake_open(req, timeout=None):
            seen_bodies.append(json.loads(req.data.decode("utf-8")))
            seen_timeouts.append(timeout)
            return _fake_http_response({"choices": [{"message": {"content": "deep-answer"}}]})

        opener = mock.MagicMock()
        opener.open.side_effect = fake_open
        with (
            mock.patch.dict(os.environ, {"LK1": "lk-1"}, clear=True),
            _patch_post(opener),
        ):
            client = LLMClient(cfg)
            client.preflight(["reasoning"])
            res = client.invoke_result("reasoning", "think hard")
        self.assertEqual(res.text, "deep-answer")
        self.assertEqual(seen_timeouts, [300.5])
        self.assertEqual(seen_bodies[0].get("reasoning_effort"), "high")
        self.assertNotIn("max_tokens", seen_bodies[0])


class TestV21RequestsAndInteractions(unittest.TestCase):
    def test_preflight_missing_requests_raises_config_error(self) -> None:
        cfg = _base_cfg()
        with mock.patch.dict(os.environ, {"GW_KEY": "k1", "DIR_KEY_1": "k2"}, clear=True):
            client = LLMClient(cfg, max_paid_calls=1)
            real_import = __import__

            def fake_import(name, *args, **kwargs):
                if name == "requests" or name.startswith("requests."):
                    raise ImportError("No module named 'requests'")
                return real_import(name, *args, **kwargs)

            with mock.patch("builtins.__import__", side_effect=fake_import):
                with self.assertRaises(ConfigError) as ctx:
                    client.preflight(["translate"])
            self.assertIn("requests", str(ctx.exception))

    def test_compute_fingerprint_content_only(self) -> None:
        msgs = [{"role": "user", "content": "hello"}]
        fp1 = compute_fingerprint("gemini-3.8-flash", msgs, {"seed": 7, "thinking_level": "low"})
        fp2 = compute_fingerprint("gemini-3.8-flash", msgs, {"thinking_level": "low", "seed": 7})
        fp3 = compute_fingerprint("gemini-3.8-flash", [{"role": "user", "content": "hello!"}], {"seed": 7})
        self.assertEqual(len(fp1), 16)
        self.assertEqual(fp1, fp2)
        self.assertNotEqual(fp1, fp3)

    def test_google_interactions_payload_auth_labels_and_response(self) -> None:
        seen_reqs: list[_FakeReq] = []
        events: list[tuple[str, dict]] = []

        def fake_open(req: _FakeReq, timeout=None):
            seen_reqs.append(req)
            return _fake_http_response(
                {
                    "id": "v1beta_inter_123",
                    "status": "completed",
                    "steps": [
                        {"type": "thought", "content": [{"type": "thought", "summary": "hmm"}]},
                        {"type": "model_output", "content": [{"type": "text", "text": '{"ok":'}, {"type": "text", "text": "true}"}]},
                    ],
                    "usage": {"total_input_tokens": 11, "total_output_tokens": 7, "total_tokens": 18, "total_thought_tokens": 3},
                }
            )

        opener = mock.MagicMock()
        opener.open.side_effect = fake_open
        cfg = {
            "schema_version": 1,
            "defaults": {"call_timeout_s": 30},
            "providers": {
                "g-inter": {
                    "base_url": "https://generativelanguage.googleapis.com/v1beta/interactions",
                    "protocol": "google_interactions",
                    "secret_names": ["GEMINI_KEY"],
                    "headers": {"x-goog-api-key": "should-be-stripped", "X-Custom": "yes"},
                }
            },
            "roles": {
                "analyze": [{"name": "g0", "model": "gemini-3.8-flash", "provider": "g-inter", "tier": "free"}]
            },
        }
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
        msgs = [
            {"role": "system", "content": "sys1"},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": [{"type": "text", "text": "q2"}]},
        ]
        with (
            mock.patch.dict(os.environ, {"GEMINI_KEY": "AIzaSyTestSecretKey12345678"}, clear=True),
            _patch_post(opener),
        ):
            client = LLMClient(cfg, on_event=lambda ev, **kw: events.append((ev, kw)))
            client.preflight(["analyze"])
            res = client.invoke_result(
                "analyze",
                messages=msgs,
                params={
                    "temperature": 0.4,
                    "top_p": 0.9,
                    "top_k": 40,
                    "reasoning_effort": "high",
                    "max_tokens": 512,
                    "stop": "END",
                    "seed": 42,
                    "response_format": {"type": "json_schema", "json_schema": {"name": "Out", "schema": schema}},
                    "previous_interaction_id": "prev_1",
                    "cache_control": {"mode": "off"},
                    "service_tier": "flex",
                },
                labels={"Env.Name": "Prod 01", "empty_val": ""},
            )

        self.assertEqual(res.text, '{"ok":true}')
        self.assertEqual(res.interaction_id, "v1beta_inter_123")
        self.assertEqual(res.finish_reason, "completed")
        self.assertEqual(res.usage, {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18, "total_thought_tokens": 3})
        self.assertEqual(res.usage_detail["total_thought_tokens"], 3)
        self.assertEqual(res.labels, {"Env.Name": "Prod 01", "empty_val": ""})
        self.assertEqual(len(res.fingerprint or ""), 16)
        self.assertEqual(res.attempts[0].interaction_id, "v1beta_inter_123")
        self.assertEqual(res.attempts[0].labels, {"Env.Name": "Prod 01", "empty_val": ""})
        self.assertEqual(client.tokens, 18)

        body = json.loads(seen_reqs[0].data.decode("utf-8"))
        self.assertEqual(body["model"], "gemini-3.8-flash")
        self.assertTrue(body["store"])
        self.assertEqual(body["system_instruction"], "sys1")
        self.assertEqual(body["previous_interaction_id"], "prev_1")
        self.assertEqual(body["cache_control"], {"mode": "off"})
        self.assertEqual(body["service_tier"], "flex")
        self.assertEqual(body["input"], [
            {"type": "user_input", "content": [{"type": "text", "text": "q1"}]},
            {"type": "model_output", "content": [{"type": "text", "text": "a1"}]},
            {"type": "user_input", "content": [{"type": "text", "text": "q2"}]},
        ])
        self.assertEqual(body["generation_config"], {"thinking_level": "high", "max_output_tokens": 512, "stop_sequences": ["END"], "seed": 42})
        self.assertEqual(body["response_format"], {"type": "text", "mime_type": "application/json", "schema": schema})
        self.assertEqual(body["labels"], {"env_name": "prod_01", "empty_val": ""})
        self.assertEqual(seen_reqs[0].get_header("x-goog-api-key"), "AIzaSyTestSecretKey12345678")
        self.assertEqual(seen_reqs[0].get_header("X-Custom"), "yes")
        self.assertIsNone(seen_reqs[0].get_header("Authorization"))
        self.assertIn("x-goog-api-key: [REDACTED]", scrub("x-goog-api-key: AIzaSyTestSecretKey12345678"))
        self.assertEqual(events[-1][0], "call_end")
        self.assertEqual(events[-1][1]["interaction_id"], "v1beta_inter_123")

    def test_google_interactions_errors_and_redirect_guard(self) -> None:
        pcfg = {"base_url": "https://generativelanguage.googleapis.com/v1beta/interactions", "protocol": "google_interactions", "secret_names": ["GK"]}
        with mock.patch.dict(os.environ, {"GK": "gk-secret"}, clear=True):
            with self.assertRaises(BadRequestError):
                call("hi", model="m", provider_cfg=pcfg, timeout_s=10, params={"unknown_knob": 1})
            with self.assertRaises(BadRequestError):
                call("hi", model="m", provider_cfg=pcfg, timeout_s=10, labels={"1st": "bad"})
            with self.assertRaises(BadRequestError):
                call(messages=[{"role": "system", "content": "only sys"}], model="m", provider_cfg=pcfg, timeout_s=10)

            opener = mock.MagicMock()
            opener.open.return_value = _make_http_error(302, "", "Found")
            with _patch_post(opener):
                with self.assertRaises(ProviderDown) as ctx:
                    call("hi", model="m", provider_cfg=pcfg, timeout_s=10)
            self.assertEqual(ctx.exception.status_code, 302)
            self.assertEqual(opener.open.call_count, 1)

            with self.assertRaises(ContentFilteredError):
                llm_client._parse_response(
                    "google_interactions",
                    json.dumps({"status": "failed", "error": {"code": "SAFETY_BLOCK", "message": "blocked"}}).encode("utf-8"),
                )
            with self.assertRaises(ProviderDown):
                llm_client._parse_response(
                    "google_interactions",
                    json.dumps({"status": "failed", "errors": [{"code": "INTERNAL", "message": "boom"}]}).encode("utf-8"),
                )

            seen_bodies: list[dict] = []
            opener2 = mock.MagicMock()
            opener2.open.side_effect = lambda req, timeout=None: (
                seen_bodies.append(json.loads(req.data.decode("utf-8"))),
                _fake_http_response({"id": "i2", "status": "completed", "output_text": "ok"}),
            )[1]
            with _patch_post(opener2):
                call(
                    "hi",
                    model="gemini-3.8-flash",
                    provider_cfg=pcfg,
                    timeout_s=10,
                    params={
                        "reasoning_effort": "low",
                        "thinking_level": None,
                        "max_tokens": 256,
                        "max_output_tokens": None,
                        "stop": "END",
                        "stop_sequences": None,
                    },
                )
            self.assertEqual(
                seen_bodies[0]["generation_config"],
                {"thinking_level": "low", "max_output_tokens": 256, "stop_sequences": ["END"]},
            )


if __name__ == "__main__":
    unittest.main()
