"""Gemini Batch API (generateContent only) minimal client.

Non-urgent paid jobs only (weekly/monthly review drafting, backtest
drafting): 50% cost, up to 24h turnaround, free implicit cache writes.
QDII daily deadline job must NOT use this; it stays Standard.
"""
from __future__ import annotations
import json, os, time
import requests

BASE = "https://generativelanguage.googleapis.com/v1beta"
TERMINAL = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED",
            "BATCH_STATE_SUCCEEDED", "BATCH_STATE_FAILED", "BATCH_STATE_CANCELLED", "BATCH_STATE_EXPIRED"}

def _headers(api_key: str) -> dict:
    return {"x-goog-api-key": api_key, "Content-Type": "application/json"}

def create_inline_batch(model: str, prompts: list[str], api_key: str | None = None,
                        display_name: str = "batch-job", system_instruction: str | None = None,
                        timeout_s: float = 60) -> dict:
    key = api_key or os.environ["GEMINI_API_KEY_0"]
    reqs = []
    for i, p in enumerate(prompts):
        r: dict = {"contents": [{"parts": [{"text": p}]}]}
        if system_instruction:
            r["system_instruction"] = {"parts": [{"text": system_instruction}]}
        reqs.append({"request": r, "metadata": {"key": f"request-{i+1}"}})
    body = {"batch": {"display_name": display_name,
                      "input_config": {"requests": {"requests": reqs}}}}
    resp = requests.post(f"{BASE}/models/{model}:batchGenerateContent",
                         headers=_headers(key), json=body, timeout=timeout_s)
    resp.raise_for_status()
    return resp.json()

def get_batch(name: str, api_key: str | None = None, timeout_s: float = 60) -> dict:
    key = api_key or os.environ["GEMINI_API_KEY_0"]
    resp = requests.get(f"{BASE}/{name}", headers=_headers(key), timeout=timeout_s)
    resp.raise_for_status()
    return resp.json()

def wait_batch(name: str, api_key: str | None = None, poll_s: float = 30,
               max_wait_s: float = 86400) -> dict:
    deadline = time.monotonic() + max_wait_s
    while True:
        job = get_batch(name, api_key)
        state = (job.get("metadata") or job).get("state") or job.get("state")
        if state in TERMINAL or time.monotonic() >= deadline:
            return job
        time.sleep(poll_s)

def extract_texts(job: dict) -> list[str]:
    out = []
    dest = job.get("dest") or (job.get("response") or {}).get("dest") or {}
    items = dest.get("inlined_responses") or dest.get("inlinedResponses") or []
    if not items:  # REST shape: metadata.output.inlinedResponses.inlinedResponses
        outp = ((job.get("metadata") or {}).get("output") or {}).get("inlinedResponses") or {}
        items = outp.get("inlinedResponses") or []
    for item in items:
        resp = item.get("response") or {}
        parts = []
        for cand in resp.get("candidates") or []:
            for part in (cand.get("content") or {}).get("parts") or []:
                if "text" in part:
                    parts.append(part["text"])
        out.append("".join(parts))
    return out
