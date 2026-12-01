"""Keep tests isolated from local Groq settings and the live SDK."""

import sys
from pathlib import Path

import pytest

from bura.bots import llm_bot


@pytest.fixture(autouse=True)
def isolated_groq(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    (tmp_path / "pyproject.toml").touch()
    monkeypatch.setattr(llm_bot, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.setitem(sys.modules, "groq", None)
    return tmp_path
