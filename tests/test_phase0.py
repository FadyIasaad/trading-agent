"""Comprehensive tests for Trading Agent v3.1 Sniper (15m, hard SL/TP, Auto Break-Even, 5 AI agents)."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from backtest.optimizer import load_optimized_params
from backtest.optimizer import main as optimizer_main
from src.ai_agents import MultiAgentCommittee
from src.config import load_settings
from src.learning import LearningEngine
from src.logger import SecretRedactingFilter
from src.market_data import compute_indicators
from src.news_sentiment import NewsSentimentReport
from src.notify import send_telegram_message
from src.run import main as run_main
from src.state import is_halted, load_state
from src.strategies import evaluate_exit, evaluate_symbol_signals


def _make_fast_uptrend_df(bars: int = 120, start_price: float = 100.0) -> pd.DataFrame:
    """Create synthetic 15m uptrend bars that trigger high-conviction multi-method Sniper signals."""
    dates = pd.date_range("2026-12-01 14:30:00", periods=bars, freq="15min", tz="UTC")
    closes = np.linspace(start_price, start_price * 1.08, bars)
    closes[-1] = closes[-2] * 1.012
    highs = closes * 1.003
    lows = closes * 0.997
    opens = closes * 0.999
    volumes = np.full(bars, 250_000.0)
    volumes[-1] = 700_000.0

    return pd.DataFrame(
        {
            "timestamp": dates,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        }
    )


def test_default_settings_valid() -> None:
    settings = load_settings("config/settings.yaml")
    assert settings.mode == "paper"
    assert settings.broker == "local_paper"
    assert settings.timeframe == "15m"
    assert settings.strategies.min_confidence_score >= 0.78
    assert settings.strategies.min_agreeing_methods >= 2
    assert settings.risk.max_stop_loss_pct <= 1.5
    assert "NVDA" in settings.symbols


def test_live_mode_rejected_without_safety_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALLOW_LIVE_TRADING", raising=False)
    with open("config/settings.yaml", "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    data["mode"] = "live"
    bad_cfg = tmp_path / "bad_live.yaml"
    bad_cfg.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_settings(bad_cfg)


def test_live_mode_allowed_with_all_safety_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALLOW_LIVE_TRADING", "true")
    with open("config/settings.yaml", "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    data["mode"] = "live"
    data["broker"] = "alpaca"
    data["live_trading_confirmed"] = True
    good_live = tmp_path / "good_live.yaml"
    good_live.write_text(yaml.safe_dump(data), encoding="utf-8")

    settings = load_settings(good_live)
    assert settings.mode == "live"
    assert settings.broker == "alpaca"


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
    assert state.schema_version == 2
    assert state.cash == 10000.0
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


def test_learning_engine_adapts_weights(tmp_path: Path) -> None:
    settings = load_settings("config/settings.yaml")
    learn_file = tmp_path / "learning.json"
    engine = LearningEngine(settings.learning, path=learn_file)

    initial_weight = engine.get_weights()["trend_following"]
    for _ in range(4):
        engine.record_closed_trade(
            symbol="NVDA",
            strategy="trend_following",
            pnl_usd=180.0,
            pnl_pct=1.8,
            r_multiple=2.1,
            reason_code="TAKE_PROFIT",
            mae_pct=0.3,
            mfe_pct=2.0,
        )
    updated_weight = engine.get_weights()["trend_following"]
    assert updated_weight > initial_weight


def test_vix_panic_vetoes_trade() -> None:
    settings = load_settings("config/settings.yaml")
    committee = MultiAgentCommittee(settings.ai_advisor, settings.specialized_agents)
    df = compute_indicators(_make_fast_uptrend_df())

    sigs = evaluate_symbol_signals("NVDA", df, settings, {"trend_following": 1.0}, [], datetime.now(timezone.utc))
    assert sigs
    assert sigs[0].risk_pct <= settings.risk.max_stop_loss_pct
    decision = committee._deterministic_committee(
        sigs[0],
        {"total_trades": 0, "profit_factor": 1.0},
        open_positions_count=0,
        max_open_positions=3,
        news_report=NewsSentimentReport(symbol="NVDA", score=0.2, label_ar="محايد"),
        vix_level=36.0,
    )
    assert decision.approved is False


def test_weekly_auto_optimizer_saves_params(tmp_path: Path) -> None:
    out_file = tmp_path / "optimized_params.json"
    with patch("backtest.optimizer.send_telegram_message", return_value=True):
        code = optimizer_main(
            config_path="config/settings.yaml",
            output_path=str(out_file),
            market_data_override={"NVDA": _make_fast_uptrend_df()},
        )
    assert code == 0
    loaded = load_optimized_params(out_file)
    assert "NVDA" in loaded
    assert loaded["NVDA"]["take_profit_atr"] > loaded["NVDA"]["stop_atr"]


def test_end_to_end_sniper_open_breakeven_and_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    state_file = tmp_path / "state.json"
    learning_file = tmp_path / "learning.json"
    journal_file = tmp_path / "journal.csv"
    opt_file = tmp_path / "optimized_params.json"
    halt_file = tmp_path / "HALT"

    df_open = _make_fast_uptrend_df()
    sent_messages: list[str] = []

    def capture_tg(text: str, **kwargs: object) -> bool:
        sent_messages.append(text)
        return True

    # 1. Open Sniper trade
    with patch("src.run.send_telegram_message", side_effect=capture_tg):
        code1 = run_main(
            config_path="config/settings.yaml",
            state_path=str(state_file),
            learning_path=str(learning_file),
            journal_path=str(journal_file),
            optimized_path=str(opt_file),
            halt_path=str(halt_file),
            market_data_override={"NVDA": df_open},
        )
    assert code1 == 0
    state_after_open = load_state(state_file)
    assert "NVDA" in state_after_open.open_positions
    pos = state_after_open.open_positions["NVDA"]
    assert pos.risk_pct <= 1.5
    assert pos.take_profit > pos.entry_price

    # 2. Verify Auto Break-Even activates at 50% progress toward Take-Profit
    settings = load_settings("config/settings.yaml")
    mid_price = pos.entry_price + 0.6 * (pos.take_profit - pos.entry_price)
    df_mid = compute_indicators(df_open.copy())
    df_mid.loc[df_mid.index[-1], "high"] = mid_price
    df_mid.loc[df_mid.index[-1], "close"] = mid_price
    be_decision = evaluate_exit(pos, df_mid, settings, datetime.now(timezone.utc))
    assert be_decision.should_exit is False
    assert be_decision.breakeven_activated is True
    assert be_decision.updated_stop_loss is not None
    assert be_decision.updated_stop_loss >= pos.entry_price

    # 3. Close at Take-Profit
    df_close = df_open.copy()
    df_close.loc[df_close.index[-1], "high"] = pos.take_profit + 1.0
    df_close.loc[df_close.index[-1], "close"] = pos.take_profit + 0.5

    with patch("src.run.send_telegram_message", side_effect=capture_tg):
        code2 = run_main(
            config_path="config/settings.yaml",
            state_path=str(state_file),
            learning_path=str(learning_file),
            journal_path=str(journal_file),
            optimized_path=str(opt_file),
            halt_path=str(halt_file),
            market_data_override={"NVDA": df_close},
        )
    assert code2 == 0
    state_after_close = load_state(state_file)
    assert state_after_close.closed_trades_count == 1
    assert state_after_close.total_realized_pnl > 0
