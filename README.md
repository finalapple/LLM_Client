# LLM_Client

Standalone, zero-dependency Python standard-library LLM calling and failover engine (`llm_client.py`).

## Quick Start

```python
from llm_client import LLMClient

client = LLMClient("path/to/your_project/config/models.json", free_only=True)
reply = client.invoke("summarize", "Summarize this text.", system="Be concise.")
print(reply, client.calls, client.tokens)
```

## Configuration

Each calling project maintains its own `config/*.json` (see [config/models.example.json](config/models.example.json)) and passes its path or parsed `dict` to `LLMClient`.

- **Secrets**: `load_secrets(name, path=None)` reads `name` and `name_<suffix>` from `os.environ` first, then `path` / `$LLM_SECRETS_FILE` / `$NEX_SECRETS_FILE` / `~/.config/alice/secrets.md`, rotating keys immediately on `401/402/403/429`.
- **Tests**: `python3 -m unittest discover -s tests -v`
