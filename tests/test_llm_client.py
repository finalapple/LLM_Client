from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import llm_client
from llm_client import (
    CapHit,
    LLMClient,
    ProviderDown,
    WallTimeout,
    call,
    load_secret,
    load_secrets,
    scrub,
)


def _fake_http_response(payload: dict) -> mock.MagicMock:
    resp = mock.MagicMock()
    resp.read.return_value = json.dumps(payload).encode("utf-8")
    resp.__enter__.return_value = resp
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


class TestSecrets(unittest.TestCase):
    def test_empty_name(self) -> None:
        self.assertEqual(load_secrets(""), [])
        self.assertIsNone(load_secret(""))

    def test_sorting_dedup_export_quotes_and_env_priority(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sec_file = Path(td) / "secrets.md"
            sec_file.write_text(
                "\n".join(
                    [
                        'export TEST_KEY_10="val-10"',
                        "TEST_KEY_2='val-2'",
                        "TEST_KEY_0=val-0-file",
                        "TEST_KEY_MAIN=val-main",
                        "TEST_KEY_A=val-a",
                        "TEST_KEY_BACKUP='val-dup'",
                        "TEST_KEY_EMPTY='   '",
                        "TEST_KEY=val-exact-file",
                        "OTHER_KEY=should-ignore",
                    ]
                ),
                encoding="utf-8",
            )
            env = {
                "TEST_KEY_0": "val-0-env",
                "TEST_KEY_B": "val-dup",  # collides with TEST_KEY_BACKUP, _B < _BACKUP
                "TEST_KEY_IGNORED": "",
            }
            with mock.patch.dict(os.environ, env, clear=True):
                got = load_secrets("TEST_KEY", path=sec_file)
                self.assertEqual(
                    got,
                    [
                        "val-exact-file",  # bucket 0: exact
                        "val-0-env",       # bucket 1: _0 (env beats file)
                        "val-2",           # bucket 1: _2
                        "val-10",          # bucket 1: _10 (numeric > 2)
                        "val-a",           # bucket 2: _A
                        "val-dup",         # bucket 2: _B (deduped before _BACKUP)
                        "val-main",        # bucket 2: _MAIN
                    ],
                )
                self.assertEqual(load_secret("TEST_KEY", path=sec_file), "val-exact-file")

    def test_env_file_fallback_priority(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            llm_f = Path(td) / "llm.md"
            nex_f = Path(td) / "nex.md"
            llm_f.write_text("API_K=from-llm\n", encoding="utf-8")
            nex_f.write_text("API_K=from-nex\n", encoding="utf-8")
            with mock.patch.dict(
                os.environ,
                {"LLM_SECRETS_FILE": str(llm_f), "NEX_SECRETS_FILE": str(nex_f)},
                clear=True,
            ):
                self.assertEqual(load_secrets("API_K"), ["from-llm"])
            with mock.patch.dict(
                os.environ,
                {"NEX_SECRETS_FILE": str(nex_f)},
                clear=True,
            ):
                self.assertEqual(load_secrets("API_K"), ["from-nex"])


class TestCallAndRotation(unittest.TestCase):
    def _pcfg(self) -> dict:
        return {
            "base_url": "https://example.invalid/v1/chat/completions",
            "auth_mode": "bearer",
            "secret_name": "MY_KEY",
        }

    def test_bearer_rotates_on_401_402_403_429_without_sleep(self) -> None:
        env = {
            "MY_KEY_0": "k0",
            "MY_KEY_1": "k1",
            "MY_KEY_2": "k2",
            "MY_KEY_3": "k3",
            "MY_KEY_4": "k4",
        }
        seen_auth: list[str] = []

        def fake_open(req, timeout=90):
            seen_auth.append(req.headers.get("Authorization", ""))
            idx = len(seen_auth) - 1
            if idx < 4:
                raise _make_http_error([401, 402, 403, 429][idx], body="rate/auth")
            return _fake_http_response(
                {
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"total_tokens": 42},
                }
            )

        opener = mock.MagicMock()
        opener.open.side_effect = fake_open
        callog: dict = {}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch("urllib.request.build_opener", return_value=opener),
            mock.patch("llm_client.time.sleep") as sleep_mock,
        ):
            out = call("hi", "summarize", callog, None, "m1", provider_cfg=self._pcfg())

        self.assertEqual(out, "ok")
        self.assertEqual(seen_auth, ["Bearer k0", "Bearer k1", "Bearer k2", "Bearer k3", "Bearer k4"])
        self.assertEqual(callog["key_index"], 4)
        self.assertEqual(callog["last_tokens"], 42)
        sleep_mock.assert_not_called()

    def test_all_keys_exhausted_raises_provider_down(self) -> None:
        opener = mock.MagicMock()
        opener.open.side_effect = [_make_http_error(429, "limit"), _make_http_error(401, "bad")]
        with (
            mock.patch.dict(os.environ, {"MY_KEY_0": "k0", "MY_KEY_1": "k1"}, clear=True),
            mock.patch("urllib.request.build_opener", return_value=opener),
            mock.patch("llm_client.time.sleep") as sleep_mock,
        ):
            with self.assertRaises(ProviderDown):
                call("hi", "summarize", {}, None, "m1", provider_cfg=self._pcfg())
        sleep_mock.assert_not_called()

    def test_5xx_and_timeout_retry_once_on_same_key(self) -> None:
        seen_auth: list[str] = []

        def fake_open(req, timeout=90):
            seen_auth.append(req.headers.get("Authorization", ""))
            if len(seen_auth) == 1:
                raise _make_http_error(503, "upstream busy")
            return _fake_http_response(
                {"choices": [{"message": {"content": "recovered"}, "finish_reason": "stop"}]}
            )

        opener = mock.MagicMock()
        opener.open.side_effect = fake_open
        with (
            mock.patch.dict(os.environ, {"MY_KEY_0": "k0", "MY_KEY_1": "k1"}, clear=True),
            mock.patch("urllib.request.build_opener", return_value=opener),
            mock.patch("llm_client.time.sleep") as sleep_mock,
        ):
            out = call("hi", "summarize", {}, None, "m1", provider_cfg=self._pcfg())

        self.assertEqual(out, "recovered")
        self.assertEqual(seen_auth, ["Bearer k0", "Bearer k0"])
        sleep_mock.assert_called_once_with(2)

        # Persistent timeout does not rotate keys
        opener_to = mock.MagicMock()
        opener_to.open.side_effect = TimeoutError("timed out")
        with (
            mock.patch.dict(os.environ, {"MY_KEY_0": "k0", "MY_KEY_1": "k1"}, clear=True),
            mock.patch("urllib.request.build_opener", return_value=opener_to),
            mock.patch("llm_client.time.sleep") as sleep_mock2,
        ):
            with self.assertRaises(ProviderDown):
                call("hi", "summarize", {}, None, "m1", provider_cfg=self._pcfg())
        self.assertEqual(opener_to.open.call_count, 2)
        sleep_mock2.assert_called_once_with(2)

    def test_400_404_empty_content_and_scrub(self) -> None:
        for code in (400, 404):
            opener = mock.MagicMock()
            opener.open.side_effect = _make_http_error(
                code, body="Authorization: Bearer secret_token_12345678 AIzaSyABCDEFGHIJKLMNOPQRST"
            )
            with (
                mock.patch.dict(os.environ, {"MY_KEY_0": "k0", "MY_KEY_1": "k1"}, clear=True),
                mock.patch("urllib.request.build_opener", return_value=opener),
                mock.patch("llm_client.time.sleep") as sleep_mock,
            ):
                with self.assertRaises(ProviderDown) as ctx:
                    call("hi", "summarize", {}, None, "m1", provider_cfg=self._pcfg())
            self.assertEqual(opener.open.call_count, 1)
            sleep_mock.assert_not_called()
            msg = str(ctx.exception)
            self.assertNotIn("secret_token_12345678", msg)
            self.assertNotIn("AIzaSyABCDEFGHIJKLMNOPQRST", msg)
            self.assertIn("[REDACTED]", msg)

        # Empty content with finish_reason=length
        opener_empty = mock.MagicMock()
        opener_empty.open.return_value = _fake_http_response(
            {"choices": [{"message": {"content": "   "}, "finish_reason": "length"}]}
        )
        with (
            mock.patch.dict(os.environ, {"MY_KEY_0": "k0"}, clear=True),
            mock.patch("urllib.request.build_opener", return_value=opener_empty),
        ):
            with self.assertRaises(ProviderDown) as ctx2:
                call("hi", "summarize", {}, None, "m1", provider_cfg=self._pcfg())
        self.assertIn("finish_reason=length", str(ctx2.exception))

    def test_max_tokens_none_omits_field(self) -> None:
        captured_bodies: list[dict] = []

        def fake_open(req, timeout=90):
            captured_bodies.append(json.loads(req.data.decode("utf-8")))
            return _fake_http_response({"choices": [{"message": {"content": "ok"}}]})

        opener = mock.MagicMock()
        opener.open.side_effect = fake_open
        with (
            mock.patch.dict(os.environ, {"MY_KEY": "k0"}, clear=True),
            mock.patch("urllib.request.build_opener", return_value=opener),
        ):
            call("hi", "summarize", {}, None, "m1", provider_cfg=self._pcfg())
            call("hi", "summarize", {}, 512, "m1", reasoning_effort="low", provider_cfg=self._pcfg())

        self.assertNotIn("max_tokens", captured_bodies[0])
        self.assertNotIn("reasoning_effort", captured_bodies[0])
        self.assertEqual(captured_bodies[1]["max_tokens"], 512)
        self.assertEqual(captured_bodies[1]["reasoning_effort"], "low")


class TestLLMClient(unittest.TestCase):
    def _sample_cfg(self) -> dict:
        return {
            "defaults": {"call_timeout_s": 45, "summarize_max_tokens": 1000},
            "summarize": {
                "primary": {"model": "m-primary", "provider": "p-gw", "tier": "free"},
                "fallback": {"model": "m-fb", "provider": "p-dir", "tier": "free"},
                "paid_fallback": {
                    "model": "m-paid1",
                    "provider": "p-dir",
                    "tier": "paid",
                    "max_tokens": 2500,
                },
                "paid_fallback_2": {"model": "m-paid2", "provider": "p-dir", "tier": "paid"},
            },
            "providers": {
                "p-gw": {
                    "base_url": "https://example.invalid/gw",
                    "auth_mode": "bearer",
                    "secret_name": "GW_KEY",
                    "timeout_s": 30,
                },
                "p-dir": {
                    "base_url": "https://example.invalid/dir",
                    "auth_mode": "bearer",
                    "secret_name": "DIR_KEY",
                },
            },
        }

    def test_four_slot_fallback_and_single_call_count_on_key_rotation(self) -> None:
        events: list[tuple[str, dict]] = []
        models_seen: list[str] = []

        def on_event(name: str, **kw) -> None:
            events.append((name, kw))

        def fake_open(req, timeout=90):
            body = json.loads(req.data.decode("utf-8"))
            model = body["model"]
            auth = req.headers.get("Authorization", "")
            models_seen.append(f"{model}:{auth}")
            if model in ("m-primary", "m-fb", "m-paid1"):
                raise _make_http_error(400, "down")
            if auth == "Bearer dir0":
                raise _make_http_error(429, "limit")
            return _fake_http_response(
                {
                    "choices": [{"message": {"content": "final-ok"}, "finish_reason": "stop"}],
                    "usage": {"total_tokens": 77},
                }
            )

        opener = mock.MagicMock()
        opener.open.side_effect = fake_open
        env = {"GW_KEY": "gw0", "DIR_KEY_0": "dir0", "DIR_KEY_1": "dir1"}

        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch("urllib.request.build_opener", return_value=opener),
        ):
            client = LLMClient(self._sample_cfg(), on_event=on_event)
            out = client.invoke("summarize", "hello")

        self.assertEqual(out, "final-ok")
        self.assertEqual(client.calls, 4)
        self.assertEqual(client.paid_calls, 2)  # paid_fallback + paid_fallback_2 (not 3!)
        self.assertEqual(client.tokens, 77)
        fallbacks = [kw["from_slot"] for ev, kw in events if ev == "slot_fallback"]
        self.assertEqual(fallbacks, ["primary", "fallback", "paid_fallback"])

    def test_free_only_and_caps_and_wall_timeout(self) -> None:
        cfg = self._sample_cfg()
        client = LLMClient(cfg, free_only=True, call_cap=1)
        self.assertEqual([s for s, _ in client.iter_slots("summarize")], ["primary", "fallback"])

        opener = mock.MagicMock()
        opener.open.side_effect = _make_http_error(400, "down")
        with (
            mock.patch.dict(os.environ, {"GW_KEY": "gw0", "DIR_KEY": "d0"}, clear=True),
            mock.patch("urllib.request.build_opener", return_value=opener),
        ):
            with self.assertRaises(CapHit):
                client.invoke("summarize", "hello")

        # max_paid_calls=0 blocks paid slot without falling back
        client_paid = LLMClient(cfg, max_paid_calls=0)
        slot_name, slot = client_paid.iter_slots("summarize")[2]
        with self.assertRaises(CapHit):
            client_paid.invoke_slot("summarize", slot_name, slot, "hello")

        # max_wall_s=0 triggers WallTimeout immediately
        client_wall = LLMClient(cfg, max_wall_s=0.0)
        with self.assertRaises(WallTimeout):
            client_wall.invoke("summarize", "hello")

    def test_config_file_loading_and_example_compat(self) -> None:
        example_path = Path(__file__).resolve().parents[1] / "config" / "models.example.json"
        client = LLMClient(example_path)
        slots = [name for name, _ in client.iter_slots("summarize")]
        self.assertEqual(slots, ["primary", "fallback", "paid_fallback", "paid_fallback_2"])

    def test_scrub_redacts_secrets(self) -> None:
        s = scrub("Authorization: Bearer abcdefgh1234 api_key=my_secret_key_999")
        self.assertNotIn("abcdefgh1234", s)
        self.assertNotIn("my_secret_key_999", s)


if __name__ == "__main__":
    unittest.main()
