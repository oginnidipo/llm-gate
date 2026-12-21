from pathlib import Path

import pytest

from llm_gate.cli import main

VALID = """
providers:
  local:
    base_url: http://127.0.0.1:8000/v1
routes:
  - model: llama
    provider: local
"""


def test_validate_ok(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(VALID)
    assert main(["validate", "--config", str(path)]) == 0
    assert "1 providers, 1 routes" in capsys.readouterr().out


def test_validate_invalid(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(VALID.replace("provider: local", "provider: missing"))
    assert main(["validate", "--config", str(path)]) == 2
    assert "unknown provider" in capsys.readouterr().err


def test_serve_refuses_invalid_config(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("providers: {}")
    assert main(["serve", "--config", str(path)]) == 2


def test_no_command_exits(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main([])
