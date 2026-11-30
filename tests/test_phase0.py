"""Acceptance tests for Phase 0."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from pydantic import ValidationError

from src.config import load_settings
from src.logger import SecretRedactingFilter
from src.notify import send_telegram_message
from src.run import main as run_main
from src.state import is_halted, load_state


def test_default_settings_valid() -> None:
    settings = load_settings("config/settings.yaml")
    assert settings.mode == "paper"
    assert settings.timeframe == "1D"
    assert "SPY" in settings.symbols
    assert settings.risk.risk_per_trade_pct == 0.5


def test_live_mode_rejected(tmp_path: Path) -> None:
    with open("config/settings.yaml", "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    data["mode"] = "live"
    bad_cfg = tmp_path / "bad_settings.yaml"
    bad_cfg.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_settings(bad_cfg)


def test_excessive_risk_rejected(tmp_path: Path) -> None:
    with open("config/settings.yaml", "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    data["risk"]["risk_per_trade_pct"] = 5.0
    bad_cfg = tmp_path / "bad_risk.yaml"
    bad_cfg.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_settings(bad_cfg)


def test_default_state_valid() -> None:
    state = load_state("state/state.json")
    assert state.schema_version == 1
    assert state.open_positions == {}


def test_halt_detection(tmp_path: Path) -> None:
    halt_file = tmp_path / "HALT"
    assert is_halted(halt_file) is False
    halt_file.write_text("manual halt", encoding="utf-8")
    assert is_halted(halt_file) is True


def test_secret_redaction_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    secret_val = "123456789:ABCDEFghijklmnopQRSTUVwxyz12345"
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", secret_val)

    flt = SecretRedactingFilter()
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=f"Calling https://api.telegram.org/bot{secret_val}/sendMessage",
        args=(),
        exc_info=None,
    )
    flt.filter(record)
    assert secret_val not in record.msg
    assert "[REDACTED]" in record.msg


def test_send_telegram_success() -> None:
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    with patch("src.notify.requests.post", return_value=mock_resp) as mock_post:
        ok = send_telegram_message("hello", bot_token="dummy_token", chat_id="12345")
    assert ok is True
    mock_post.assert_called_once()


def test_run_dry_run_succeeds(tmp_path: Path) -> None:
    halt_file = tmp_path / "HALT"
    with patch("src.run.send_telegram_message", return_value=True) as mock_tg:
        code = run_main(
            config_path="config/settings.yaml",
            state_path="state/state.json",
            halt_path=str(halt_file),
        )
    assert code == 0
    mock_tg.assert_called_once()
