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
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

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
    load_secrets,
    scrub,
)


def _fake_http_response(payload: dict) -> mock.MagicMock:
    raw = json.dumps(payload).encode("utf-8")
    buf = io.BytesIO(raw)
    resp = mock.MagicMock()
    resp.read.side_effect = buf.read

    def _enter():
        buf.seek(0)
        return resp

    resp.__enter__.side_effect = _enter
    resp.__exit__.return_value = False
    return resp


def _make_http_error(code: int, body: str = "", reason: str = "Err") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "https://example.invalid/v1/chat/completions",
        code,
        reason,
        hdrs={},  # type: ignore[arg-type]
        fp=io.BytesIO(body.encode("utf-8")),
    )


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
                "retry_on_transient": False,
            },
            "p-dir": {
                "base_url": "https://example.invalid/dir",
                "auth_mode": "bearer",
                "secret_names": ["DIR_KEY_1", "DIR_KEY_2"],
                "timeout_s": 60,
                "retry_on_transient": True,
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
            nex_f = Path(td) / "nex.md"
            llm_f.write_text("K1=from-llm\n", encoding="utf-8")
            nex_f.write_text("K1=from-nex\n", encoding="utf-8")
            with mock.patch.dict(
                os.environ,
                {"LLM_SECRETS_FILE": str(llm_f), "NEX_SECRETS_FILE": str(nex_f)},
                clear=True,
            ):
                self.assertEqual(load_secrets(["K1"]), ["from-llm"])
            with mock.patch.dict(os.environ, {"NEX_SECRETS_FILE": str(nex_f)}, clear=True):
                self.assertEqual(load_secrets(["K1"]), ["from-nex"])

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
        self.assertEqual(__version__, "1.3.0")
        self.assertFalse(hasattr(llm_client, "PoolStop"))
        self.assertFalse(hasattr(llm_client, "BudgetExhausted"))
        src = Path(llm_client.__file__).read_text(encoding="utf-8")
        self.assertNotIn("surrogate", src)
        self.assertNotIn("dynamic_credentials", src)

    def test_config_errors(self) -> None:
        env = {"GW_KEY": "g0", "DIR_KEY_1": "d1"}
        with mock.patch.dict(os.environ, env, clear=True):
            # Missing max_paid_calls when paid slot enabled -> fail-closed ConfigError
            with self.assertRaises(ConfigError):
                LLMClient(_base_cfg())

            # free_only=True skips paid-only provider key check
            cfg_paid_only_prov = _base_cfg()
            cfg_paid_only_prov["roles"]["translate"][2]["provider"] = "p-paid-only"
            cfg_paid_only_prov["providers"]["p-paid-only"] = {
                "base_url": "https://example.invalid/paid",
                "auth_mode": "bearer",
                "secret_names": ["MISSING_PAID_KEY"],
            }
            c = LLMClient(cfg_paid_only_prov, free_only=True)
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

    def test_relative_providers_file_independent_of_cwd_and_in_memory_override(self) -> None:
        example_cfg = Path(__file__).resolve().parents[1] / "config" / "models.example.json"
        orig_text = example_cfg.read_text(encoding="utf-8")
        env = {"GATEWAY_API_KEY": "gw", "DIRECT_A_KEY_1": "da1"}
        with tempfile.TemporaryDirectory() as other_cwd:
            old_cwd = os.getcwd()
            try:
                os.chdir(other_cwd)
                with mock.patch.dict(os.environ, env, clear=True):
                    client = LLMClient(
                        example_cfg,
                        max_paid_calls=1,
                        providers={"custom-p": {"base_url": "https://example.invalid/c", "secret_names": ["GW_KEY"]}},
                        roles={
                            "translate": [
                                {"name": "tmp", "model": "tmp-m", "provider": "gateway-proxy", "tier": "free"}
                            ]
                        },
                    )
                    self.assertEqual([h.name for h in client.iter_slots("translate")], ["tmp"])
            finally:
                os.chdir(old_cwd)
        self.assertEqual(example_cfg.read_text(encoding="utf-8"), orig_text)


class TestErrorMatrixAndCallResult(unittest.TestCase):
    def test_400_422_abort_without_fallback(self) -> None:
        for code in (400, 422):
            opener = mock.MagicMock()
            opener.open.side_effect = _make_http_error(code, body="Authorization: Bearer secret_abc_123456")
            with (
                mock.patch.dict(os.environ, {"GW_KEY": "g0", "DIR_KEY_1": "d1"}, clear=True),
                mock.patch.object(llm_client, "_OPENER", opener),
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
                raise _make_http_error(403, "region blocked")  # p-gw -> direct fallback, no retry
            if idx == 1:
                raise _make_http_error(401, "bad key 1")       # p-dir key 0 -> rotate
            if idx == 2:
                raise _make_http_error(429, "rate limit")      # p-dir key 1 -> rotate -> all fail -> fallback
            if idx == 3:
                raise _make_http_error(402, "quota")           # p-dir paid key 0 -> rotate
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
            mock.patch.object(llm_client, "_OPENER", opener),
            mock.patch("llm_client.time.sleep") as sleep_mock,
        ):
            client = LLMClient(_base_cfg(), max_paid_calls=2, on_event=lambda ev, **kw: events.append((ev, kw)))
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
        non_json_buf = io.BytesIO(b"<html>bad gateway</html>")
        non_json_resp = mock.MagicMock()
        non_json_resp.read.side_effect = non_json_buf.read
        non_json_resp.__enter__.return_value = non_json_resp
        non_json_resp.__exit__.return_value = False

        opener = mock.MagicMock()
        opener.open.side_effect = [
            _make_http_error(404, "model withdrawn"),
            non_json_resp,
            _fake_http_response({"choices": [{"message": {"content": "ok-404-json"}}]}),
        ]
        env = {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(llm_client, "_OPENER", opener),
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
            mock.patch.object(llm_client, "_OPENER", opener),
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
            mock.patch.object(llm_client, "_OPENER", opener2),
        ):
            with self.assertRaises(ContentFilteredError):
                call("hi", model="m", provider_cfg=_base_cfg()["providers"]["p-gw"])

    def test_retry_on_transient_and_wall_clock_cascade(self) -> None:
        # retry_on_transient=False -> no retry on 502
        opener = mock.MagicMock()
        opener.open.side_effect = [_make_http_error(502, "bad gw"), _fake_http_response({"choices": [{"message": {"content": "ok"}}]})]
        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
            mock.patch.object(llm_client, "_OPENER", opener),
            mock.patch("llm_client.time.sleep") as sleep_mock,
        ):
            client = LLMClient(_base_cfg(), max_paid_calls=1)
            res = client.invoke_result("translate", "hi")
        self.assertEqual(res.slot, "dir-free")
        sleep_mock.assert_not_called()

        # retry_on_transient=True with max_wall_s <= 2.0 -> WallTimeout before sleep(2)
        opener_to = mock.MagicMock()
        opener_to.open.side_effect = _make_http_error(503, "busy")
        with (
            mock.patch.dict(os.environ, {"DIR_KEY_1": "d1"}, clear=True),
            mock.patch.object(llm_client, "_OPENER", opener_to),
            mock.patch("llm_client.time.sleep") as sleep_mock2,
        ):
            cfg = _base_cfg()
            cfg["roles"]["translate"] = [cfg["roles"]["translate"][1]]  # p-dir with retry_on_transient=True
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
            mock.patch.object(llm_client, "_OPENER", opener),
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
            mock.patch.object(llm_client, "_OPENER", opener),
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
                }
            },
            "roles": {"r": [{"name": "s0", "model": "m", "provider": "p-rr", "tier": "free"}]},
        }
        with (
            mock.patch.dict(os.environ, {"K0": "sec0", "K1": "sec1", "K2": "sec2"}, clear=True),
            mock.patch.object(llm_client, "_OPENER", opener),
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
            mock.patch.object(llm_client, "_OPENER", opener2),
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
                mock.patch.object(llm_client, "_OPENER", opener),
                mock.patch("llm_client.time.sleep") as sleep_mock,
            ):
                res = call("hi", model="m", provider_cfg=_base_cfg()["providers"]["p-dir"])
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
                mock.patch.object(llm_client, "_OPENER", opener_4xx),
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
            mock.patch.object(llm_client, "_OPENER", opener_empty),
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
                }
            },
            "roles": {"summarize": [{"name": "s0", "model": "m", "provider": "p", "tier": "free"}]},
        }
        with (
            mock.patch.dict(os.environ, {"K1": "sec1"}, clear=True),
            mock.patch.object(llm_client, "_OPENER", opener),
        ):
            client = LLMClient(cfg)
            res = client.invoke_result("summarize", "hi")
            direct = call("hi", model="m", provider_cfg=cfg["providers"]["p"])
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
                call("hi", model="m", provider_cfg=cfg["providers"]["p"])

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
                    "headers": {"X-Title": "my-app", "authorization": "Bearer evil"},
                }
            },
            "roles": {"r": [{"model": "m", "provider": "p", "tier": "free"}]},
        }
        with (
            mock.patch.dict(os.environ, {"K1": "real-sec"}, clear=True),
            mock.patch.object(llm_client, "_OPENER", opener),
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
            mock.patch.object(llm_client, "_OPENER", opener),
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
            mock.patch.object(llm_client, "_OPENER", opener),
        ):
            client = LLMClient(_base_cfg(), max_paid_calls=1, on_event=boom_event)
            res = client.invoke_result("translate", "hi")
        self.assertEqual(res.text, "ok")

        for bad_to in (300, 0, True):
            cfg = _base_cfg()
            cfg["providers"]["p-gw"]["timeout_s"] = bad_to
            with mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True):
                with self.assertRaises(ConfigError):
                    LLMClient(cfg, max_paid_calls=1)

        cfg_def = _base_cfg()
        cfg_def["defaults"]["call_timeout_s"] = 181
        with mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True):
            with self.assertRaises(ConfigError):
                LLMClient(cfg_def, max_paid_calls=1)


class TestV12DeadlineAndAtomic(unittest.TestCase):
    def test_slow_heartbeat_breaches_timeout_s_closes_and_falls_back(self) -> None:
        clock = [0.0]

        def fake_monotonic() -> float:
            return clock[0]

        class SlowHeartbeatResp:
            def __init__(self) -> None:
                self.closed = False
                self.reads = 0

            def read(self, n: int = -1) -> bytes:
                self.reads += 1
                clock[0] += 0.6
                return b" "

            def close(self) -> None:
                self.closed = True

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()
                return False

        slow1 = SlowHeartbeatResp()
        slow2 = SlowHeartbeatResp()
        ok_resp = _fake_http_response({"choices": [{"message": {"content": "ok-fallback"}}]})
        opener = mock.MagicMock()
        opener.open.side_effect = [slow1, slow2, ok_resp]

        cfg = _base_cfg()
        cfg["providers"]["p-gw"]["timeout_s"] = 1
        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
            mock.patch.object(llm_client, "_OPENER", opener),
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
            def __init__(self) -> None:
                self.closed = False

            def read(self, n: int = -1) -> bytes:
                clock[0] += 0.8
                return b" "

            def close(self) -> None:
                self.closed = True

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()
                return False

        slow = SlowHeartbeatResp()
        opener = mock.MagicMock()
        opener.open.side_effect = [slow, _fake_http_response({"choices": [{"message": {"content": "should-not-run"}}]})]

        cfg = _base_cfg()
        cfg["providers"]["p-gw"]["timeout_s"] = 10
        cfg["providers"]["p-gw"]["retry_on_transient"] = False
        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
            mock.patch.object(llm_client, "_OPENER", opener),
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
            def read(self, n: int = -1) -> bytes:
                read_sizes.append(n)
                return (b"X" * 4096)[:n] if n > 0 else b"X" * 4096

            def close(self) -> None:
                closed[0] = True

        err = urllib.error.HTTPError(
            "https://example.invalid/v1/chat/completions",
            403,
            "Forbidden",
            hdrs={},  # type: ignore[arg-type]
            fp=LargeErrorFP(),  # type: ignore[arg-type]
        )
        opener = mock.MagicMock()
        opener.open.side_effect = [err, _fake_http_response({"choices": [{"message": {"content": "ok"}}]})]

        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
            mock.patch.object(llm_client, "_OPENER", opener),
        ):
            client = LLMClient(_base_cfg(), max_paid_calls=1)
            res = client.invoke_result("translate", "hi")

        self.assertEqual(res.text, "ok")
        self.assertEqual(read_sizes, [512])
        self.assertTrue(closed[0])

    def test_response_exceeding_max_bytes_closes_and_falls_back(self) -> None:
        class HugeResp:
            def __init__(self) -> None:
                self.closed = False

            def read(self, n: int = -1) -> bytes:
                return b"A" * 4096

            def close(self) -> None:
                self.closed = True

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()
                return False

        huge = HugeResp()
        opener = mock.MagicMock()
        opener.open.side_effect = [huge, _fake_http_response({"choices": [{"message": {"content": "recovered"}}]})]

        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY_1": "d1"}, clear=True),
            mock.patch.object(llm_client, "_OPENER", opener),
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
            llm_client._parse_chat_response(b"{not-json")
        with self.assertRaises(EmptyResponseError):
            llm_client._parse_chat_response(json.dumps({"choices": []}).encode("utf-8"))
        with self.assertRaises(ContentFilteredError):
            llm_client._parse_chat_response(
                json.dumps({"choices": [{"finish_reason": "content_filter", "message": {"content": "x"}}]}).encode("utf-8")
            )
        with self.assertRaises(ContentFilteredError):
            llm_client._parse_chat_response(
                json.dumps({"choices": [{"message": {"refusal": "nope", "content": ""}}]}).encode("utf-8")
            )
        with self.assertRaises(EmptyResponseError):
            llm_client._parse_chat_response(
                json.dumps({"choices": [{"message": {"content": "   "}}]}).encode("utf-8")
            )
        text, finish, usage = llm_client._parse_chat_response(
            json.dumps(
                {
                    "choices": [{"finish_reason": "stop", "message": {"content": "hello"}}],
                    "usage": {"input_tokens": 3, "output_tokens": 4},
                }
            ).encode("utf-8")
        )
        self.assertEqual(text, "hello")
        self.assertEqual(finish, "stop")
        self.assertEqual(usage, {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7})


class TestV121ChunkedLoopback(unittest.TestCase):
    @staticmethod
    def _loopback_opener():
        # Do not inherit ambient HTTP(S)_PROXY settings cached in llm_client._OPENER.
        return urllib.request.build_opener(
            urllib.request.ProxyHandler({}), llm_client._NoRedirect()
        )

    def _start_server(self, stop_event: threading.Event):
        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:
                return

            def _send_connection_close(self) -> None:
                self.send_header("Connection", "close")
                self.close_connection = True

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length > 0:
                    self.rfile.read(length)
                if self.path == "/ok":
                    body = json.dumps({"choices": [{"message": {"content": "loopback-ok"}}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self._send_connection_close()
                    self.end_headers()
                    self.wfile.write(body)
                    self.wfile.flush()
                    return
                if self.path == "/slow":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Transfer-Encoding", "chunked")
                    self._send_connection_close()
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
                    self._send_connection_close()
                    self.end_headers()
                    try:
                        self.wfile.write(b"64\r\n0123456789")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self._send_connection_close()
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
                "defaults": {"call_timeout_s": 5, "retry_on_transient": False},
                "providers": {
                    "p1": {
                        "base_url": f"http://127.0.0.1:{port}/slow",
                        "secret_names": ["K1"],
                        "timeout_s": 1,
                        "retry_on_transient": False,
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
            with (
                mock.patch.dict(os.environ, {"K1": "s1", "K2": "s2"}, clear=True),
                mock.patch.object(llm_client, "_OPENER", self._loopback_opener()),
            ):
                client = LLMClient(cfg)
                t0 = time.monotonic()
                res = client.invoke_result("r", "hi")
                elapsed = time.monotonic() - t0
            self.assertEqual(res.text, "loopback-ok")
            self.assertEqual(res.slot, "s2")
            self.assertEqual(res.attempts[0].error_type, "ProviderDown")
            self.assertLess(elapsed, 3.0)  # < 3x p1 timeout_s=1s: bounded VM headroom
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
                "defaults": {"call_timeout_s": 10, "retry_on_transient": True},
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
            with (
                mock.patch.dict(os.environ, {"K1": "s1", "K2": "s2"}, clear=True),
                mock.patch.object(llm_client, "_OPENER", self._loopback_opener()),
            ):
                client = LLMClient(cfg, max_wall_s=0.3)
                t0 = time.monotonic()
                with self.assertRaises(WallTimeout) as cm:
                    client.invoke_result("r", "hi")
                elapsed = time.monotonic() - t0
            self.assertEqual(len(cm.exception.attempts), 1)
            self.assertEqual(cm.exception.attempts[0].error_type, "WallTimeout")
            self.assertLess(elapsed, 1.5)  # < 5x max_wall_s=0.3s: bounded VM headroom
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
                "defaults": {"call_timeout_s": 5, "retry_on_transient": False},
                "providers": {
                    "p1": {
                        "base_url": f"http://127.0.0.1:{port}/drop",
                        "secret_names": ["K1"],
                        "timeout_s": 5,
                        "retry_on_transient": False,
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
            with (
                mock.patch.dict(os.environ, {"K1": "s1", "K2": "s2"}, clear=True),
                mock.patch.object(llm_client, "_OPENER", self._loopback_opener()),
            ):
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

    def test_mid_read_connection_reset_retry_fallback_and_wall_timeout(self) -> None:
        class _ResetResp:
            def __init__(self, delay_s: float = 0.0) -> None:
                self.delay_s = delay_s
                self.closed = False

            def __enter__(self):
                return self

            def __exit__(self, *args) -> bool:
                return False

            def read1(self, n: int = -1) -> bytes:
                if self.delay_s > 0:
                    time.sleep(self.delay_s)
                raise ConnectionResetError(54, "Connection reset by peer")

            def close(self) -> None:
                self.closed = True

        cfg = _base_cfg()
        cfg["providers"]["p-gw"]["retry_on_transient"] = True
        env = {"GW_KEY": "k1", "DIR_KEY_1": "k2", "DIR_KEY_2": "k3"}
        with mock.patch.dict(os.environ, env, clear=True):
            client = LLMClient(cfg, max_paid_calls=5)
            with mock.patch("llm_client.time.sleep") as sleep_mock, mock.patch.object(
                llm_client._OPENER,
                "open",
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
            with mock.patch.object(
                llm_client._OPENER,
                "open",
                side_effect=[
                    _ResetResp(delay_s=0.05),
                    _fake_http_response({"choices": [{"message": {"content": "should-not-fallback"}}]}),
                ],
            ):
                with self.assertRaises(WallTimeout) as ctx:
                    client.invoke_result("translate", "hi")

        self.assertEqual(len(ctx.exception.attempts), 1)
        self.assertEqual(ctx.exception.attempts[0].error_type, "WallTimeout")


class TestV13ConcurrencyControl(unittest.TestCase):
    def test_max_concurrency_config_validation(self) -> None:
        base_cfg = {
            "schema_version": 1,
            "providers": {
                "p1": {
                    "base_url": "https://p1.example/v1/chat/completions",
                    "secret_names": ["K1"],
                }
            },
            "roles": {
                "r": [{"name": "s1", "model": "m1", "provider": "p1", "tier": "free"}]
            },
        }
        with mock.patch.dict(os.environ, {"K1": "secret-1"}, clear=True):
            for bad in (0, -1, True, "2"):
                cfg_slot = json.loads(json.dumps(base_cfg))
                cfg_slot["roles"]["r"][0]["max_concurrency"] = bad
                with self.assertRaises(ConfigError):
                    LLMClient(cfg_slot)

                cfg_prov = json.loads(json.dumps(base_cfg))
                cfg_prov["providers"]["p1"]["max_concurrency"] = bad
                with self.assertRaises(ConfigError):
                    LLMClient(cfg_prov)

    def test_slot_concurrency_fifo_events_and_no_fallback_on_wall_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as lock_dir:
            cfg = {
                "schema_version": 1,
                "providers": {
                    "p1": {
                        "base_url": "https://p1.example/v1/chat/completions",
                        "secret_names": ["K1"],
                        "max_concurrency": 2,
                    }
                },
                "roles": {
                    "r": [
                        {
                            "name": "s_free",
                            "model": "m1",
                            "provider": "p1",
                            "tier": "free",
                            "max_concurrency": 1,
                        },
                        {
                            "name": "s_paid",
                            "model": "m2",
                            "provider": "p1",
                            "tier": "paid",
                        },
                    ]
                },
            }
            events: list[tuple[str, dict]] = []
            in_flight = 0
            peak_in_flight = 0
            order: list[int] = []
            guard = threading.Lock()

            def fake_open(req, timeout=None):
                nonlocal in_flight, peak_in_flight
                with guard:
                    in_flight += 1
                    peak_in_flight = max(peak_in_flight, in_flight)
                    payload = json.loads(req.data.decode("utf-8"))
                    order.append(int(payload["messages"][0]["content"]))
                time.sleep(0.14)
                with guard:
                    in_flight -= 1
                return _fake_http_response(
                    {"choices": [{"message": {"content": "ok"}}], "usage": {"total_tokens": 5}}
                )

            with mock.patch.dict(os.environ, {"K1": "sec-fifo", "LLM_LOCK_DIR": lock_dir}, clear=True):
                client = LLMClient(
                    cfg,
                    max_paid_calls=2,
                    on_event=lambda ev, **kw: events.append((ev, kw)),
                )
                with mock.patch.object(llm_client._OPENER, "open", side_effect=fake_open):
                    results: list[str] = []

                    def worker(idx: int) -> None:
                        results.append(client.invoke("r", str(idx)))

                    threads = []
                    for i in range(3):
                        t = threading.Thread(target=worker, args=(i,))
                        t.start()
                        threads.append(t)
                        time.sleep(0.02)
                    for t in threads:
                        t.join(timeout=5)

            self.assertEqual(len(results), 3)
            self.assertEqual(peak_in_flight, 1)
            self.assertEqual(order, [0, 1, 2])
            self.assertEqual(client.calls, 3)
            self.assertEqual(client.paid_calls, 0)
            wait_events = [kw for ev, kw in events if ev == "slot_wait"]
            self.assertGreaterEqual(len(wait_events), 1)
            self.assertTrue(all(kw["waited_s"] > 0.1 for kw in wait_events))
            end_events = [kw for ev, kw in events if ev == "call_end"]
            self.assertEqual(len(end_events), 3)
            for kw in end_events:
                self.assertIn("latency_s", kw)
                self.assertEqual(kw["tier"], "free")

            # WallTimeout while queued: must not fallback to paid slot or consume calls/paid_calls
            with mock.patch.dict(os.environ, {"K1": "sec-timeout", "LLM_LOCK_DIR": lock_dir}, clear=True):
                client_t = LLMClient(cfg, max_paid_calls=2, max_wall_s=0.12)
                errs: list[Exception] = []

                def slow_open(req, timeout=None):
                    time.sleep(0.25)
                    return _fake_http_response({"choices": [{"message": {"content": "ok"}}]})

                with mock.patch.object(llm_client._OPENER, "open", side_effect=slow_open):
                    def run_one() -> None:
                        try:
                            client_t.invoke_result("r", "hello")
                        except Exception as e:
                            errs.append(e)

                    t1 = threading.Thread(target=run_one)
                    t2 = threading.Thread(target=run_one)
                    t1.start()
                    time.sleep(0.02)
                    t2.start()
                    t1.join(timeout=5)
                    t2.join(timeout=5)

                self.assertEqual(client_t.paid_calls, 0)
                self.assertEqual(client_t.calls, 1)
                self.assertEqual(len(errs), 2)
                self.assertTrue(all(isinstance(e, WallTimeout) for e in errs))

    def test_cross_process_flock_and_secret_hash_isolation(self) -> None:
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as lock_dir:
            base_url = "https://p1.example/v1/chat/completions"
            # Different resolved secrets must map to different lock prefixes
            k_a = llm_client._concurrency_key_prefix(base_url, ["secret-A"], "m1")
            k_b = llm_client._concurrency_key_prefix(base_url, ["secret-B"], "m1")
            self.assertNotEqual(k_a, k_b)
            self.assertTrue(k_a.startswith("s_"))

            # Hold the cross-process lock in a child process for 0.25s
            child_code = (
                "import os, sys, time\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "import llm_client\n"
                "k = llm_client._concurrency_key_prefix(sys.argv[2], ['shared-sec'], 'm1')\n"
                "fd = llm_client._acquire_permit(k, 1, None)\n"
                "print('LOCKED', flush=True)\n"
                "time.sleep(0.25)\n"
                "llm_client._release_permit(k, fd)\n"
            )
            env = {"LLM_LOCK_DIR": lock_dir, "K1": "shared-sec"}
            llm_dir = str(Path(llm_client.__file__).resolve().parent)
            proc = subprocess.Popen(
                [sys.executable, "-c", child_code, llm_dir, base_url],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env={**os.environ, **env},
            )
            try:
                assert proc.stdout is not None
                line = proc.stdout.readline().strip()
                self.assertEqual(line, "LOCKED")
                cfg = {
                    "schema_version": 1,
                    "providers": {"p1": {"base_url": base_url, "secret_names": ["K1"]}},
                    "roles": {"r": [{"name": "s1", "model": "m1", "provider": "p1", "tier": "free", "max_concurrency": 1}]},
                }
                events: list[tuple[str, dict]] = []
                with mock.patch.dict(os.environ, env, clear=True):
                    client = LLMClient(cfg, on_event=lambda ev, **kw: events.append((ev, kw)))
                    with mock.patch.object(
                        llm_client._OPENER,
                        "open",
                        return_value=_fake_http_response({"choices": [{"message": {"content": "after-child"}}]}),
                    ):
                        t0 = time.monotonic()
                        res = client.invoke("r", "hi")
                        elapsed = time.monotonic() - t0
                self.assertEqual(res, "after-child")
                self.assertGreaterEqual(elapsed, 0.15)
                self.assertTrue(any(ev == "slot_wait" for ev, _ in events))
            finally:
                proc.wait(timeout=5)
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
