from pathlib import Path

import pytest

from qrw.brain.ai_assistant import OpenAICompatibleLLM, extract_json_object, mask_secret
from qrw.config import load_dotenv_if_present


def test_extract_json_object_strips_markdown_fences() -> None:
    raw = '```json\n{"candidates": []}\n```'
    assert extract_json_object(raw) == '{"candidates": []}'


def test_dotenv_loads_without_overwriting_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text('QRW_LLM_MODEL="gemini-2.5-flash"\n# comment\n', encoding="utf-8")
    monkeypatch.delenv("QRW_LLM_MODEL", raising=False)
    loaded = load_dotenv_if_present(env_file)
    assert loaded["QRW_LLM_MODEL"] == "gemini-2.5-flash"


def test_ollama_localhost_works_without_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QRW_LLM_API_KEY", raising=False)
    llm = OpenAICompatibleLLM(base_url="http://localhost:11434/v1", model="qwen2.5:7b")
    assert llm.api_key == "ollama"
    assert mask_secret("AIzaSy1234567890") == "AIza...7890"
