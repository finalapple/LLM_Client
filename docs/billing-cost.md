# Gemini API + Antigravity billing / cost guide

Checked 2026-12-29 against official docs (URLs at end). Prices change;
re-verify before relying on numbers.

## No peak / off-peak
Gemini API has no peak/off-peak time pricing. Cost levers are service
tier, caching, and model choice only.

## Service tiers
| Tier | Price vs Standard | Latency | Reliability | Interface |
|---|---|---|---|---|
| Standard | 100% | seconds-minutes | high | sync |
| Flex | 50% | 1-15 min target, queue | best-effort, sheddable (429/503) | sync, `service_tier="flex"`, client timeout >=600s |
| Batch | 50% | up to 24h, usually faster | high throughput | async, generateContent only (not Interactions) |
| Priority | +75-100% | low | high, non-sheddable | sync, `service_tier="priority"` |

Flex/Priority/Batch coverage includes Gemini Helium, Neon, Hydrogen,
Carbon and Flash family (see flex-inference supported-models table).
Flex on an unsupported model may silently fall back to Standard billing;
check response `service_tier`.

## Implicit context caching (Gemini 4)
- Activates at >=4,096 input tokens; matching prompt prefix reused.
- Cache reads: 95% discount (0.05x tier base input), all tiers.
- From 2027-01-12: cache writes cost 1.25x tier base input; default
  minimum TTL 5 minutes. Gemini 3 and earlier unchanged.
- Batch jobs: free implicit cache writes (not part of the 2027 change).
- Opt out per request: `cache_control={"mode":"off"}` (Interactions:
  input-only, not inherited, pass every turn). Add ahead of 2027-01-12;
  takes effect when paid writes begin.
- Rule: one-shot / daily single calls write but never read within 5 min
  => opt out. Agent loops repeating a prefix within 5 min => keep cache.

## Keys: free vs paid
- Paid keys: KEY_0, KEY_2 (finalhotai). Free keys: KEY_1/3/4.
- Paid scope: QDII + Gongbing gemini-helium only; SiliconFlow first,
  Gemini last. OpenRouter free only.
- Never rename key refs; numeric refs + comments only.
- Free tier content may be used to improve products; paid is not.

## Which job uses which tier (house rules, 2026-12-29)
- QDII daily drafting: Standard + `cache_control` off (deadline job).
- Weekly/monthly review, backtest drafting: Batch (`batch_client.py`).
- Gongbing paid fallback: Flex + cache off, provider timeout 600s.
- Digest: free Gemini Flash Lite.
- Priority: not used (no latency-critical paid job).

## Grounding with Google Search
Gemini 3+: 5,000 free search queries/month shared across models, then
$14 per 1,000 queries the model executes (daily cap 1,500). Billed per
query run, not per prompt; reasoning-time queries count too.

## Antigravity quota
Subscription quota, not API billing: baseline agent quota refreshed
weekly, with shorter-window (5h) rate limits on paid plans; consumption
scales with model price tier (heavier models drain quota faster).
Antigravity usage does not draw Gemini API project balance, and API
calls do not consume Antigravity quota. Flow credits are likewise a
separate ledger from API billing.

## Sources (checked 2026-12-29)
- https://aistudio.google.com/docs/pricing
- https://aistudio.google.com/docs/caching
- https://aistudio.google.com/docs/flex-inference
- https://aistudio.google.com/docs/batch-api
- https://aistudio.google.com/docs/google-search
- https://antigravity.google/docs/plans
- https://antigravity.google/pricing
