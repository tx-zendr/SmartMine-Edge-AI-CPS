#!/usr/bin/env python3
"""SmartMine Edge AI-CPS Launcher.

Starts the Django Web Application on loopback (`127.0.0.1:8000` by default).
"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "apps" / "backend"
for _p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.env_config import load_repo_env


def build_runserver_argv(cli_args=None) -> list[str]:
    """Build `manage.py runserver` arguments preserving explicit host/port overrides."""
    args = list(cli_args or [])
    host = os.environ.get("SMARTMINE_HOST", "").strip() or "127.0.0.1"
    port = os.environ.get("SMARTMINE_PORT", "").strip() or "8000"
    has_addr = any(not a.startswith("-") for a in args)
    cmd = ["manage.py", "runserver"]
    if not has_addr:
        cmd.append(f"{host}:{port}")
    cmd.extend(args)
    return cmd


def main(cli_args=None) -> None:
    """Initialize environment, switch to backend root, and launch Django."""
    load_repo_env(REPO_ROOT)
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "smartmine.settings")
    os.chdir(BACKEND_DIR)

    from django.core.management import execute_from_command_line

    argv = build_runserver_argv(cli_args if cli_args is not None else sys.argv[1:])
    target = next((a for a in argv[2:] if not a.startswith("-")), "127.0.0.1:8000")
    print("=" * 70)
    print(f"Starting SmartMine Edge AI-CPS Web Platform on http://{target}")
    print("=" * 70)
    execute_from_command_line(argv)


if __name__ == "__main__":
    main()
