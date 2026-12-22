"""Local settings. The API key never leaves this machine except in requests to OpenAI."""

from __future__ import annotations

import json
import os
from pathlib import Path

HOME = Path(os.environ.get("AUTOCLIP_HOME", Path.home() / ".autoclip-astra"))
SETTINGS = HOME / "settings.json"


def load() -> dict:
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save(data: dict) -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    cur = load()
    cur.update({k: v for k, v in data.items() if v is not None})
    SETTINGS.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    try:
        os.chmod(SETTINGS, 0o600)
    except OSError:
        pass


def api_key() -> str | None:
    """Environment first, then the key saved from the web UI."""
    return os.environ.get("OPENAI_API_KEY") or load().get("openai_api_key") or None


def key_source() -> str:
    if os.environ.get("OPENAI_API_KEY"):
        return "environment"
    if load().get("openai_api_key"):
        return "settings"
    return "none"


def masked(key: str | None) -> str:
    if not key:
        return ""
    return key[:3] + "..." + key[-4:] if len(key) > 10 else "set"
