"""Zero-dependency environment and repository-relative path loader.

Explicit process environment variables always take precedence over values in `.env`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

_PLACEHOLDER_MARKERS = (
    "replace-with",
    "changeme",
    "change-me",
    "your-secret",
    "placeholder",
    "example-secret",
    "django-insecure-",
)


def parse_dotenv_lines(text: str) -> Dict[str, str]:
    """Parse simple KEY=VALUE lines from a dotenv file without shell expansion."""
    parsed: Dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
            val = val[1:-1]
        parsed[key] = val
    return parsed


def load_repo_env(repo_root: Path, env_file: Optional[Path] = None) -> Optional[Path]:
    """Load `<repo_root>/.env` (or `SMARTMINE_ENV_FILE`) into `os.environ` via `setdefault`.

    Existing process environment variables always take precedence.
    """
    override = os.environ.get("SMARTMINE_ENV_FILE", "").strip()
    target = Path(override) if override else (env_file or (repo_root / ".env"))
    if not target.is_absolute():
        target = (repo_root / target).resolve()
    if not target.is_file():
        return None
    for key, val in parse_dotenv_lines(target.read_text(encoding="utf-8")).items():
        os.environ.setdefault(key, val)
    return target


def resolve_env_path(
    var_name: str,
    default: Path,
    repo_root: Path,
    must_be_dir: bool = False,
) -> Path:
    """Resolve an environment path variable, anchoring relative paths to `repo_root`."""
    raw = os.environ.get(var_name, "").strip()
    if not raw:
        return default
    if "\x00" in raw or any(ch in raw for ch in ('<', '>', '"', '|', '?', '*')):
        raise ValueError(f"Invalid path characters in {var_name}: {raw!r}")
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = repo_root / candidate
    resolved = candidate.resolve()
    if must_be_dir and resolved.exists() and not resolved.is_dir():
        raise NotADirectoryError(f"{var_name} points to a file instead of a directory: {resolved}")
    return resolved


def is_placeholder_secret(secret: str) -> bool:
    """Return True if a secret is empty, too short, or uses a placeholder pattern."""
    cleaned = secret.strip().lower()
    if len(cleaned) < 16:
        return True
    return any(marker in cleaned for marker in _PLACEHOLDER_MARKERS)
