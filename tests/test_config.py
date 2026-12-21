from pathlib import Path

import pytest

from llm_gate.config import ConfigError, load_config

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "config.yaml"

VALID = """
providers:
  openai:
    base_url: https://api.openai.com/v1/
    api_key_env: TEST_OPENAI_KEY
  local:
    base_url: http://127.0.0.1:8000/v1
routes:
  - model: gpt-4o-mini
    provider: openai
  - model: llama
    provider: local
    upstream_model: meta-llama/Llama-3.1-8B-Instruct
"""

ENV = {"TEST_OPENAI_KEY": "sk-test"}


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def test_loads_valid_config(tmp_path: Path) -> None:
    cfg = load_config(write(tmp_path, VALID), environ=ENV)
    assert cfg.server.port == 8080
    assert cfg.providers["openai"].base_url == "https://api.openai.com/v1"
    assert cfg.route_table()["llama"].upstream_model == "meta-llama/Llama-3.1-8B-Instruct"


def test_example_config_is_valid() -> None:
    cfg = load_config(EXAMPLES, environ={"OPENAI_API_KEY": "x", "OPENROUTER_API_KEY": "y"})
    assert set(cfg.providers) == {"openai", "local-vllm", "openrouter"}
    assert len(cfg.routes) == 4


@pytest.mark.parametrize(
    ("text", "needle"),
    [
        (VALID.replace("provider: local", "provider: nope"), "unknown provider 'nope'"),
        (VALID + "  - model: llama" + chr(10) + "    provider: local" + chr(10), "duplicate route"),
        (
            VALID.replace("    base_url: http://127.0.0.1:8000/v1", "    base_url: ftp://x"),
            "base_url",
        ),
        (
            VALID.replace("api_key_env: TEST_OPENAI_KEY", "api_key_env: sk-live-secret"),
            "environment variable name",
        ),
        (VALID.replace("routes:", "routez:"), "routes"),
        (VALID.replace("  local:", "  local:" + chr(10) + "    retriez: 3"), "retriez"),
        (
            VALID
            + "providers:"
            + chr(10)
            + "  x:"
            + chr(10)
            + "    base_url: http://x/v1"
            + chr(10),
            "duplicate key",
        ),
        ("- just" + chr(10) + "- a list" + chr(10), "top level must be a mapping"),
        ("providers: [unclosed" + chr(10), "invalid YAML"),
        (
            VALID.replace(
                "base_url: https", "timeout_seconds: -1," + chr(10) + "    base_url: https", 1
            ),
            "timeout_seconds",
        ),
        ("providers: {}" + chr(10) + "routes: []" + chr(10), "at least 1"),
    ],
)
def test_invalid_config_is_rejected(tmp_path: Path, text: str, needle: str) -> None:
    with pytest.raises(ConfigError) as exc:
        load_config(write(tmp_path, text), environ=ENV)
    assert needle in str(exc.value)


def test_unknown_top_level_key_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="budget"):
        load_config(write(tmp_path, VALID + "budget: 10" + chr(10)), environ=ENV)


def test_missing_credentials_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="TEST_OPENAI_KEY is not set"):
        load_config(write(tmp_path, VALID), environ={})
    with pytest.raises(ConfigError, match="TEST_OPENAI_KEY is not set"):
        load_config(write(tmp_path, VALID), environ={"TEST_OPENAI_KEY": ""})


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read config"):
        load_config(tmp_path / "absent.yaml", environ=ENV)


def test_invalid_timeout_is_rejected(tmp_path: Path) -> None:
    text = VALID.replace(
        "  local:" + chr(10), "  local:" + chr(10) + "    timeout_seconds: 0" + chr(10)
    )
    with pytest.raises(ConfigError, match="timeout_seconds"):
        load_config(write(tmp_path, text), environ=ENV)
