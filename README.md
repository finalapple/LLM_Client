# LLM_Client

Standalone, zero-dependency, thread-safe Python standard-library LLM calling & failover engine (`llm_client.py`, v1.0.0).

## Quick Start

```python
from llm_client import LLMClient

client = LLMClient("path/to/project/config/models.json", free_only=True)
res = client.invoke_result("translate", "Hello!", system="Be concise.")
print(res.text, res.usage, res.attempts)
```

## Configuration (`schema_version: 1`)

Each calling project maintains its own `config/*.json` (see [config/models.example.json](config/models.example.json)) and optionally references a shared [config/providers.example.json](config/providers.example.json) via `providers_file`.

- **Explicit Secrets**: `load_secrets(secret_names, path=None)` matches exact names only (`os.environ` > `secrets_path` > `$LLM_SECRETS_FILE` > `$NEX_SECRETS_FILE` > `~/.config/alice/secrets.md`).
- **In-memory Override**: `LLMClient(config, providers={...}, roles={...})` overrides providers/roles in memory without modifying disk files.
- **Tests**: `python3 -m unittest discover -s tests -v`
