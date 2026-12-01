from __future__ import annotations

import os
from pathlib import Path


def load_dotenv_if_present(env_path: Path = Path(".env")) -> dict[str, str]:
    """Load KEY=VALUE pairs from .env without overriding existing env vars."""
    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)
            loaded[key] = val
    return loaded
