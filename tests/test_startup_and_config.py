"""Regression tests for environment loading, path resolution, secret validation, and server launcher."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.env_config import is_placeholder_secret, load_repo_env, parse_dotenv_lines, resolve_env_path

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_dotenv_parsing_spaces_and_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\n'
        'SMARTMINE_MODELS_DIR="dir with spaces/models"\n'
        'SMARTMINE_REPORTS_DIR=rel_reports\n'
        'DJANGO_ALLOWED_HOSTS=localhost, 127.0.0.1\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("SMARTMINE_MODELS_DIR", raising=False)
    monkeypatch.delenv("SMARTMINE_REPORTS_DIR", raising=False)
    monkeypatch.setenv("SMARTMINE_REPORTS_DIR", "explicit_override")

    loaded = load_repo_env(tmp_path, env_file=env_file)
    assert loaded == env_file
    assert resolve_env_path("SMARTMINE_MODELS_DIR", tmp_path / "m", tmp_path) == (tmp_path / "dir with spaces" / "models").resolve()
    # Explicit process environment variable takes precedence over .env
    assert resolve_env_path("SMARTMINE_REPORTS_DIR", tmp_path / "r", tmp_path) == (tmp_path / "explicit_override").resolve()


def test_missing_and_invalid_env_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SMARTMINE_NONEXISTENT_VAR", raising=False)
    default = tmp_path / "default_models"
    assert resolve_env_path("SMARTMINE_NONEXISTENT_VAR", default, tmp_path) == default

    monkeypatch.setenv("SMARTMINE_NONEXISTENT_VAR", "   ")
    assert resolve_env_path("SMARTMINE_NONEXISTENT_VAR", default, tmp_path) == default

    monkeypatch.setenv("SMARTMINE_BAD_VAR", "bad|path?")
    with pytest.raises(ValueError, match="Invalid path characters"):
        resolve_env_path("SMARTMINE_BAD_VAR", default, tmp_path)

    file_not_dir = tmp_path / "not_a_dir.txt"
    file_not_dir.write_text("x", encoding="utf-8")
    monkeypatch.setenv("SMARTMINE_FILE_VAR", str(file_not_dir))
    with pytest.raises(NotADirectoryError):
        resolve_env_path("SMARTMINE_FILE_VAR", default, tmp_path, must_be_dir=True)


def test_placeholder_secret_rejection_and_valid_secret() -> None:
    assert is_placeholder_secret("")
    assert is_placeholder_secret("short")
    assert is_placeholder_secret("replace-with-local-random-secret-when-debug-is-false")
    assert is_placeholder_secret("changeme-1234567890")
    assert is_placeholder_secret("django-insecure-abcdef1234567890")
    assert not is_placeholder_secret("9f8d7c6b5a4e3d2c1b0a9f8e7d6c5b4a")


def test_django_rejects_missing_or_placeholder_secret_when_debug_false(tmp_path: Path) -> None:
    backend_dir = REPO_ROOT / "apps" / "backend"
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("DJANGO_") and not k.startswith("SMARTMINE_")}
    base_env["PYTHONPATH"] = str(REPO_ROOT)
    base_env["DJANGO_DEBUG"] = "False"
    base_env["SMARTMINE_DB_PATH"] = str(tmp_path / "db.sqlite3")

    res_missing = subprocess.run(
        [sys.executable, "manage.py", "check"],
        cwd=backend_dir,
        env=base_env,
        capture_output=True,
        text=True,
    )
    assert res_missing.returncode != 0
    assert "DJANGO_SECRET_KEY" in res_missing.stderr

    env_placeholder = dict(base_env, DJANGO_SECRET_KEY="replace-with-local-random-secret-when-debug-is-false")
    res_placeholder = subprocess.run(
        [sys.executable, "manage.py", "check"],
        cwd=backend_dir,
        env=env_placeholder,
        capture_output=True,
        text=True,
    )
    assert res_placeholder.returncode != 0
    assert "placeholder" in res_placeholder.stderr.lower()

    env_valid = dict(base_env, DJANGO_SECRET_KEY="9f8d7c6b5a4e3d2c1b0a9f8e7d6c5b4a")
    res_valid = subprocess.run(
        [sys.executable, "manage.py", "check"],
        cwd=backend_dir,
        env=env_valid,
        capture_output=True,
        text=True,
    )
    assert res_valid.returncode == 0, res_valid.stderr


def test_run_server_script_initializes_settings_and_loopback() -> None:
    from scripts.run_server import build_runserver_argv

    argv = build_runserver_argv(["--noreload"])
    assert argv[:3] == ["manage.py", "runserver", "127.0.0.1:8000"]
    assert "--noreload" in argv

    # Verify --help passes cleanly through Django management without ImproperlyConfigured
    env = {k: v for k, v in os.environ.items() if k != "DJANGO_SETTINGS_MODULE"}
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_server.py"), "--help"],
        cwd=REPO_ROOT.parent,
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert "runserver" in res.stdout.lower()
