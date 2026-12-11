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

from backtest.optimizer import load_optimized_params, optimize_symbol
from backtest.optimizer import main as optimizer_main
from src.ai_agents import MultiAgentCommittee
from src.config import load_settings
from src.learning import LearningEngine
from src.logger import SecretRedactingFilter
from src.market_data import compute_indicators, is_near_earnings
from src.news_sentiment import NewsSentimentReport
from src.notify import send_telegram_message
from src.risk import can_open_in_sector, check_pdt_guard
from src.run import main as run_main
from src.state import BotState, PositionState, is_halted, load_state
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
    assert settings.strategies.min_confidence_score >= 0.65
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


def test_default_state_valid(tmp_path: Path) -> None:
    live_state = load_state("state/state.json")
    assert live_state.schema_version >= 2
    assert live_state.equity > 0.0
    assert live_state.cash >= 0.0
    assert isinstance(live_state.open_positions, dict)

    fresh_state = load_state(tmp_path / "missing_state.json", initial_capital=10000.0)
    assert fresh_state.schema_version == 2
    assert fresh_state.cash == 10000.0
    assert fresh_state.open_positions == {}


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


def test_sector_correlation_cap_blocks_same_sector() -> None:
    pos = PositionState(
        symbol="NVDA",
        strategy="trend_following",
        regime="TRENDING_UP",
        qty=5.0,
        entry_price=120.0,
        stop_loss=118.0,
        take_profit=124.0,
        trailing_stop=118.0,
        entry_time_utc="2026-12-10T15:00:00+00:00",
        entry_time_local="2026-12-10 17:00",
        entry_time_ny="2026-12-10 10:00",
    )
    state = BotState(open_positions={"NVDA": pos})
    assert can_open_in_sector("AMD", state, max_per_sector=1) is False
    assert can_open_in_sector("GLD", state, max_per_sector=1) is True


def test_pdt_guard_blocks_fourth_day_trade_under_25k() -> None:
    settings = load_settings("config/settings.yaml")
    state = BotState(
        equity=12000.0,
        day_trade_dates=["2026-12-08", "2026-12-09", "2026-12-10"],
    )
    ok_alpaca, reason = check_pdt_guard(state, broker="alpaca", today_ny="2026-12-10", risk_cfg=settings.risk)
    assert ok_alpaca is False
    assert "PDT" in reason

    ok_paper, _ = check_pdt_guard(state, broker="local_paper", today_ny="2026-12-10", risk_cfg=settings.risk)
    assert ok_paper is True

    state.equity = 30000.0
    ok_large, _ = check_pdt_guard(state, broker="alpaca", today_ny="2026-12-10", risk_cfg=settings.risk)
    assert ok_large is True


def test_earnings_blackout_blocks_near_date() -> None:
    tomorrow_ts = (datetime.now(timezone.utc).timestamp()) + 86400
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "quoteSummary": {
            "result": [{"calendarEvents": {"earnings": {"earningsDate": [{"raw": tomorrow_ts}]}}}]
        }
    }
    with patch("src.market_data.requests.get", return_value=mock_resp):
        blocked, earn_date = is_near_earnings("AAPL", blackout_days=2)
    assert blocked is True
    assert len(earn_date) == 10


def test_walk_forward_optimizer_records_oos_metrics() -> None:
    settings = load_settings("config/settings.yaml")
    df = compute_indicators(_make_fast_uptrend_df(bars=220))
    res = optimize_symbol(df, settings)
    assert "oos_profit_factor" in res
    assert "oos_win_rate" in res
    assert "walk_forward_passed" in res
