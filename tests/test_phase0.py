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
from research.outcomes import resolve_triple_barrier
from research.shadow import record_variant_signal
from research.stats import block_bootstrap_ci, holm_bonferroni_adjust
from research.variants import evaluate_variants_for_symbol
from src.ai_agents import MultiAgentCommittee
from src.config import load_settings
from src.learning import LearningEngine
from src.logger import SecretRedactingFilter
from src.market_data import compute_indicators, filter_closed_bars, is_near_earnings, is_us_market_open
from src.news_sentiment import NewsSentimentReport
from src.notify import send_telegram_message
from src.risk import can_open_in_sector, check_pdt_guard
from src.run import main as run_main
from src.shadow import log_shadow_signal, resolve_pending_shadow_signals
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
    shadow_file = tmp_path / "shadow_signals.csv"
    lab_file = tmp_path / "lab_signals.csv"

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
            shadow_path=str(shadow_file),
            lab_signals_path=str(lab_file),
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
            shadow_path=str(shadow_file),
            lab_signals_path=str(lab_file),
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


def test_pdt_guard_disabled_by_default_in_2026() -> None:
    settings = load_settings("config/settings.yaml")
    assert settings.risk.enforce_pdt_guard is False
    assert settings.execution.use_optimized_params is False
    state = BotState(
        equity=12000.0,
        day_trade_dates=["2026-12-08", "2026-12-09", "2026-12-10"],
    )
    ok_alpaca, _ = check_pdt_guard(state, broker="alpaca", today_ny="2026-12-10", risk_cfg=settings.risk)
    assert ok_alpaca is True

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


def test_market_hours_gate_weekend_and_afterhours() -> None:
    # Saturday 16:00 UTC -> closed
    sat = datetime(2026, 12, 12, 16, 0, tzinfo=timezone.utc)
    open_sat, _ = is_us_market_open(sat)
    assert open_sat is False

    # Thursday 09:16 UTC (04:16 EST) -> closed
    early = datetime(2026, 12, 10, 9, 16, tzinfo=timezone.utc)
    open_early, _ = is_us_market_open(early)
    assert open_early is False

    # Thursday 16:00 UTC (11:00 EST) -> open
    midday = datetime(2026, 12, 10, 16, 0, tzinfo=timezone.utc)
    open_mid, _ = is_us_market_open(midday)
    assert open_mid is True


def test_filter_closed_bars_drops_forming_bar() -> None:
    df = _make_fast_uptrend_df(bars=40)
    last_ts = df["timestamp"].iloc[-1].to_pydatetime()
    # Pretend now_utc is only 5 minutes after the last bar started -> last bar is still forming
    now_utc = last_ts + pd.Timedelta(minutes=5)
    closed = filter_closed_bars(df, "15m", now_utc)
    assert len(closed) == len(df) - 1


def test_multi_bar_exit_catches_missed_stop_loss() -> None:
    settings = load_settings("config/settings.yaml")
    df = compute_indicators(_make_fast_uptrend_df(bars=60))
    entry_ts = df["timestamp"].iloc[-4].to_pydatetime()
    pos = PositionState(
        symbol="AAPL",
        strategy="trend_following",
        regime="TRENDING_UP",
        qty=10.0,
        entry_price=110.0,
        stop_loss=108.0,
        take_profit=120.0,
        trailing_stop=108.0,
        entry_time_utc=entry_ts.isoformat(),
        entry_time_local="2026-12-01 17:00",
        entry_time_ny="2026-12-01 10:00",
        last_checked_utc=entry_ts.isoformat(),
    )
    # Bar -3 breached stop_loss=108.0 even though bar -1 bounced above 110
    df.loc[df.index[-3], "open"] = 109.0
    df.loc[df.index[-3], "low"] = 107.2
    df.loc[df.index[-1], "low"] = 111.0
    df.loc[df.index[-1], "close"] = 112.0

    dec = evaluate_exit(pos, df, settings, df["timestamp"].iloc[-1].to_pydatetime())
    assert dec.should_exit is True
    assert dec.reason_code == "STOP_LOSS"
    assert dec.exit_price == 108.0


def test_shadow_trading_logs_and_resolves_outcomes(tmp_path: Path) -> None:
    shadow_file = tmp_path / "shadow.csv"
    df = compute_indicators(_make_fast_uptrend_df(bars=50))
    sig_ts = df["timestamp"].iloc[-5].to_pydatetime()
    entry = float(df["close"].iloc[-5])
    target = round(entry + 0.5, 2)
    stop = round(entry - 5.0, 2)

    df.loc[df.index[-3], "high"] = target + 1.0

    sig_id = log_shadow_signal(
        timestamp_utc=sig_ts,
        session_hour_ny=11,
        symbol="NVDA",
        strategy="trend_following",
        regime="TRENDING_UP",
        features={"rsi_14": 55.0},
        decision="VETO_SECTOR",
        committee_votes=[],
        confidence=0.82,
        planned_entry=entry,
        planned_stop=stop,
        planned_target=target,
        max_hold_hours=4,
        shadow_path=shadow_file,
    )
    assert sig_id.startswith("SIG-")
    resolved = resolve_pending_shadow_signals(
        {"NVDA": df},
        df["timestamp"].iloc[-1].to_pydatetime(),
        shadow_path=shadow_file,
    )
    assert resolved == 1
    content = shadow_file.read_text(encoding="utf-8")
    assert "TP_FIRST" in content


def test_forward_lab_variants_and_idempotent_shadow(tmp_path: Path) -> None:
    settings = load_settings("config/settings.yaml")
    df = compute_indicators(_make_fast_uptrend_df(bars=120))
    now_utc = df["timestamp"].iloc[-1].to_pydatetime()
    variants = evaluate_variants_for_symbol(
        symbol="SPY",
        df=df,
        settings=settings,
        now_utc=now_utc,
        daily_bias="BULLISH",
        spy_above_ema50=True,
        timeframe="15m",
    )
    assert len(variants) >= 1
    sig_file = tmp_path / "signals.csv"
    var_id, sig = variants[0]
    ids1 = record_variant_signal(
        ts_bar_close=now_utc,
        time_bucket=11,
        variant=var_id,
        signal=sig,
        num_twins=3,
        signals_path=sig_file,
    )
    assert len(ids1) == 4  # 1 main signal + 3 random twins
    # Idempotency: recording same bar + variant again writes nothing
    ids2 = record_variant_signal(
        ts_bar_close=now_utc,
        time_bucket=11,
        variant=var_id,
        signal=sig,
        num_twins=3,
        signals_path=sig_file,
    )
    assert ids2 == []


def test_triple_barrier_sl_first_tie_break_and_gap_and_timeout() -> None:
    base_ts = datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc)

    # 1. Both SL and TP touched in same bar -> SL must win conservatively
    df_tie = pd.DataFrame(
        {
            "timestamp": [base_ts, base_ts + pd.Timedelta(minutes=15)],
            "open": [100.0, 100.0],
            "high": [101.0, 105.0],
            "low": [99.5, 97.0],
            "close": [100.0, 102.0],
            "volume": [1000.0, 1000.0],
        }
    )
    sig_row = {
        "signal_id": "S1",
        "ts_bar_close": base_ts.isoformat(),
        "entry_ref": 100.0,
        "stop": 98.0,
        "target": 104.0,
        "max_hold_hours": 4,
        "cost_bps_assumed": 2.0,
        "is_twin": "false",
        "twin_of": "",
    }
    res_tie = resolve_triple_barrier(signal_row=sig_row, bars_df=df_tie)
    assert res_tie is not None
    assert res_tie["exit_reason"] == "SL"

    # 2. Gap down through stop on bar after entry -> exits at gap open (< stop)
    df_gap = pd.DataFrame(
        {
            "timestamp": [
                base_ts,
                base_ts + pd.Timedelta(minutes=15),
                base_ts + pd.Timedelta(minutes=30),
            ],
            "open": [100.0, 100.0, 96.0],
            "high": [101.0, 100.5, 97.0],
            "low": [99.5, 99.5, 95.5],
            "close": [100.0, 100.0, 96.5],
            "volume": [1000.0, 1000.0, 1000.0],
        }
    )
    res_gap = resolve_triple_barrier(signal_row=sig_row, bars_df=df_gap)
    assert res_gap is not None
    assert res_gap["exit_reason"] == "SL"
    assert res_gap["exit_px"] == 96.0

    # 3. Time timeout when neither SL nor TP hit
    df_time = pd.DataFrame(
        {
            "timestamp": [
                base_ts,
                base_ts + pd.Timedelta(minutes=15),
                base_ts + pd.Timedelta(hours=5),
            ],
            "open": [100.0, 100.0, 101.0],
            "high": [101.0, 101.0, 101.5],
            "low": [99.5, 99.5, 100.5],
            "close": [100.0, 100.5, 101.2],
            "volume": [1000.0, 1000.0, 1000.0],
        }
    )
    res_time = resolve_triple_barrier(signal_row=sig_row, bars_df=df_time)
    assert res_time is not None
    assert res_time["exit_reason"] == "TIME"


def test_block_bootstrap_and_holm_correction() -> None:
    mean_v, ci_lo, ci_hi = block_bootstrap_ci([0.2, 0.4, 0.1, 0.3, 0.5], n_boot=300)
    assert ci_lo <= mean_v <= ci_hi
    adj = holm_bonferroni_adjust({"V0": 0.01, "V1": 0.04})
    assert adj["V0"] == 0.02
    assert adj["V1"] == 0.04


def test_ai_committee_fallback_chain_gemini_to_groq(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake_gem")
    monkeypatch.setenv("GROQ_API_KEY", "fake_groq")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    settings = load_settings("config/settings.yaml")
    committee = MultiAgentCommittee(settings.ai_advisor, settings.specialized_agents)
    assert committee.has_llm is True

    calls: list[str] = []

    def fake_post(url: str, **kwargs: object) -> MagicMock:
        calls.append(url)
        resp = MagicMock()
        if "generativelanguage.googleapis.com" in url:
            resp.raise_for_status.side_effect = RuntimeError("429 Quota exceeded")
            return resp
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '{"approved": true, "confidence_delta": 0.04, "summary_ar": "موافقة Groq."}'
                    }
                }
            ]
        }
        return resp

    with patch("src.ai_agents.requests.post", side_effect=fake_post):
        out = committee._call_llm_json("test prompt")

    assert out is not None
    assert out["approved"] is True
    assert committee.last_provider_used == "groq:llama-3.3-70b"
    assert any("api.groq.com" in u for u in calls)


def test_learning_sync_shadow_outcomes_and_bayesian_insights(tmp_path: Path) -> None:
    settings = load_settings("config/settings.yaml")
    learn_file = tmp_path / "learning.json"
    shadow_file = tmp_path / "shadow_signals.csv"
    outcomes_file = tmp_path / "outcomes.csv"

    shadow_file.write_text(
        "timestamp_utc,session_hour_ny,symbol,strategy,regime,decision,r_multiple,outcome_status\n"
        "2026-12-10T15:00:00Z,10,NVDA,trend_following,TRENDING_UP,VETO_COMMITTEE,-1.0,RESOLVED\n"
        "2026-12-10T15:15:00Z,10,AAPL,trend_following,TRENDING_UP,TAKEN,1.8,RESOLVED\n",
        encoding="utf-8",
    )
    outcomes_file.write_text(
        "signal_id,variant,R_net\n"
        "sig1,V1,1.25\n",
        encoding="utf-8",
    )

    engine = LearningEngine(settings.learning, path=learn_file)
    added = engine.sync_from_shadow_and_outcomes(shadow_path=shadow_file, outcomes_path=outcomes_file)
    assert added == 3
    assert engine.memory.shadow_stats["vetoed_would_lose"] == 1
    assert engine.memory.shadow_stats["resolved_wins"] == 1

    insights = engine.get_context_insights("trend_following", "TRENDING_UP", 10)
    assert insights["hour_trades"] == 2
    assert 40.0 < insights["hour_bayesian_win_rate_pct"] < 60.0
    assert len(engine.get_playbook_rules()) >= 5

    # Re-syncing same files must not double-count
    added_again = engine.sync_from_shadow_and_outcomes(shadow_path=shadow_file, outcomes_path=outcomes_file)
    assert added_again == 0


def test_backtest_swing_etf_handles_daily_bars() -> None:
    from research.backfill_and_swing import backtest_swing_etf

    settings = load_settings("config/settings.yaml")
    dates = pd.date_range("2025-01-01", periods=240, freq="1D", tz="UTC")
    closes = np.linspace(400.0, 480.0, 240)
    df = pd.DataFrame(
        {
            "timestamp": dates,
            "open": closes * 0.998,
            "high": closes * 1.005,
            "low": closes * 0.995,
            "close": closes,
            "volume": np.full(240, 5_000_000.0),
        }
    )
    results = backtest_swing_etf("SPY", df, df, settings, timeframe="1D")
    assert isinstance(results, list)


def test_ai_committee_fallback_to_cloudflare_workers_ai(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake_gem")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "cf_acc_123")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf_tok_456")
    monkeypatch.delenv("GEMINI_API_KEY_2", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    settings = load_settings("config/settings.yaml")
    committee = MultiAgentCommittee(settings.ai_advisor, settings.specialized_agents)
    assert committee.has_llm is True

    def fake_post(url: str, **kwargs: object) -> MagicMock:
        resp = MagicMock()
        if "generativelanguage.googleapis.com" in url:
            resp.raise_for_status.side_effect = RuntimeError("429 Quota exceeded")
            return resp
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '{"approved": true, "confidence_delta": 0.03, "summary_ar": "موافقة Cloudflare."}'
                    }
                }
            ]
        }
        return resp

    with patch("src.ai_agents.requests.post", side_effect=fake_post):
        out = committee._call_llm_json("test prompt")

    assert out is not None
    assert out["approved"] is True
    assert committee.last_provider_used == "cloudflare:llama-3.3-70b"


def test_ai_committee_fallback_to_cohere(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake_gem")
    monkeypatch.setenv("COHERE_API_KEY", "fake_cohere")
    monkeypatch.delenv("GEMINI_API_KEY_2", raising=False)
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    settings = load_settings("config/settings.yaml")
    committee = MultiAgentCommittee(settings.ai_advisor, settings.specialized_agents)

    def fake_post(url: str, **kwargs: object) -> MagicMock:
        resp = MagicMock()
        if "generativelanguage.googleapis.com" in url:
            resp.raise_for_status.side_effect = RuntimeError("429 Quota exceeded")
            return resp
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '{"approved": true, "confidence_delta": 0.02, "summary_ar": "موافقة Cohere."}'
                    }
                }
            ]
        }
        return resp

    with patch("src.ai_agents.requests.post", side_effect=fake_post):
        out = committee._call_llm_json("test prompt")

    assert out is not None
    assert out["approved"] is True
    assert committee.last_provider_used == "cohere:command-a-03-2025"


def test_ai_committee_parallel_consensus_gemini_and_cloudflare(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake_gem")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "cf_acc")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf_tok")
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    settings = load_settings("config/settings.yaml")
    committee = MultiAgentCommittee(settings.ai_advisor, settings.specialized_agents)

    def fake_post(url: str, **kwargs: object) -> MagicMock:
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        if "generativelanguage.googleapis.com" in url:
            resp.json.return_value = {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        '{"approved": true, "confidence_delta": 0.06, '
                                        '"summary_ar": "موافقة Gemini."}'
                                    )
                                }
                            ]
                        }
                    }
                ]
            }
        else:
            resp.json.return_value = {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"approved": true, "confidence_delta": 0.02, '
                                '"summary_ar": "موافقة Cloudflare."}'
                            )
                        }
                    }
                ]
            }
        return resp

    with patch("src.ai_agents.requests.post", side_effect=fake_post):
        out = committee._call_consensus_json("test prompt")

    assert out is not None
    assert out["approved"] is True
    assert out["confidence_delta"] == 0.04
    assert "consensus(" in committee.last_provider_used
    assert "Cloudflare" in out["summary_ar"]
