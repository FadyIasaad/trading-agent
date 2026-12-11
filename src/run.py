"""Main Trading Agent v5.1 (Stage A+C): Market Gate, Closed Bars, Multi-Bar Exit, VWAP, & Shadow Trading."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from backtest.optimizer import load_optimized_params
from research.shadow import record_variant_signal
from research.variants import evaluate_variants_for_symbol
from src.ai_agents import MultiAgentCommittee
from src.broker import AlpacaBroker, build_broker
from src.config import load_settings
from src.learning import LearningEngine
from src.logger import get_logger
from src.market_data import (
    compute_indicators,
    fetch_daily_trend_bias,
    fetch_macro_vix,
    fetch_universe_parallel,
    filter_closed_bars,
    is_data_fresh,
    is_near_earnings,
    is_us_market_open,
)
from src.news_sentiment import NewsSentimentReport, fetch_news_sentiment
from src.notify import (
    format_status_summary_message,
    format_trade_closed_message,
    format_trade_opened_message,
    send_telegram_message,
)
from src.risk import (
    calculate_position_size,
    can_open_in_sector,
    check_portfolio_risk_gates,
    current_open_risk,
)
from src.shadow import log_shadow_signal, resolve_pending_shadow_signals
from src.state import (
    PositionState,
    append_journal_row,
    is_halted,
    load_state,
    save_state,
    trigger_halt,
)
from src.strategies import evaluate_exit, evaluate_symbol_signals

logger = get_logger(__name__)
NY_TZ = ZoneInfo("America/New_York")


def _record_shadow(
    *,
    now_utc: datetime,
    now_ny_dt: datetime,
    sig: object,
    decision_label: str,
    shadow_path: str,
    vix_level: float | None = None,
    news_report: NewsSentimentReport | None = None,
    committee_votes: list[dict[str, object]] | None = None,
    adj_conf: float | None = None,
) -> None:
    """Helper to log any taken or vetoed signal into Stage C shadow_signals.csv."""
    features = dict(sig.indicators_snapshot)
    features["daily_bias"] = sig.daily_bias
    if vix_level is not None:
        features["vix"] = vix_level
    if news_report is not None:
        features["news_score"] = news_report.score

    log_shadow_signal(
        timestamp_utc=now_utc,
        session_hour_ny=now_ny_dt.hour,
        symbol=sig.symbol,
        strategy=sig.strategy,
        regime=sig.regime,
        features=features,
        decision=decision_label,
        committee_votes=committee_votes,
        confidence=adj_conf if adj_conf is not None else sig.confidence,
        planned_entry=sig.entry_price,
        planned_stop=sig.stop_loss,
        planned_target=sig.take_profit,
        max_hold_hours=sig.max_hold_hours,
        shadow_path=shadow_path,
    )


def main(
    config_path: str = "config/settings.yaml",
    state_path: str = "state/state.json",
    learning_path: str = "state/learning.json",
    journal_path: str = "state/journal.csv",
    optimized_path: str = "state/optimized_params.json",
    halt_path: str = "state/HALT",
    shadow_path: str = "state/shadow_signals.csv",
    lab_signals_path: str = "research/data/signals.csv",
    market_data_override: dict[str, pd.DataFrame] | None = None,
) -> int:
    """
    Stage A + Stage C Institutional Pipeline:
      - Market Hours Gate + Data Freshness + Closed Bars Only (no repainting)
      - Multi-Bar Exit Scan + Mandatory EOD Intraday Flatten
      - Stage 1: Parallel scan across 95 liquid symbols (with Session VWAP + independent confluence)
      - Stage 2: Sector Cap, Earnings Blackout, MTF Daily Bias, News, VIX, Bull/Bear AI Debate
      - Stage C: Full Shadow Signal Logging & Outcome Resolution
    """
    logger.info("Starting Trading Agent v5.1 (Stage A+C) cycle.")
    settings = load_settings(config_path)

    display_tz = ZoneInfo(settings.timezone_display)
    now_utc = datetime.now(timezone.utc)
    now_ny_dt = now_utc.astimezone(NY_TZ)
    now_local_dt = now_utc.astimezone(display_tz)

    today_ny = now_ny_dt.strftime("%Y-%m-%d")
    now_local_str = now_local_dt.strftime("%Y-%m-%d %H:%M (%Z)")
    now_ny_str = now_ny_dt.strftime("%Y-%m-%d %H:%M %Z")

    if is_halted(halt_path):
        msg = (
            "⛔ <b>البوت متوقف (HALT)</b>\n"
            "تم اكتشاف ملف <code>state/HALT</code> ولن يتم فتح أي صفقات جديدة حتى يتم حذفه."
        )
        logger.warning("Trading Agent HALTED via state/HALT.")
        if settings.alerts.telegram_enabled:
            send_telegram_message(msg)
        return 0

    if market_data_override is None and settings.schedule.enforce_market_hours:
        market_open, closed_reason = is_us_market_open(
            now_utc,
            min_minutes_after_open=settings.schedule.min_minutes_after_open,
            max_minutes_after_open=settings.schedule.max_minutes_after_open,
        )
        if not market_open:
            logger.info("Market hours gate skipped run: %s", closed_reason)
            return 0

    state = load_state(state_path, initial_capital=settings.initial_capital)
    learning = LearningEngine(settings.learning, path=learning_path)
    committee = MultiAgentCommittee(settings.ai_advisor, settings.specialized_agents)
    broker = build_broker(settings)
    optimized_params = load_optimized_params(optimized_path)

    if isinstance(broker, AlpacaBroker):
        reconcile_warnings = broker.reconcile_positions(state)
        for warn in reconcile_warnings:
            logger.warning("Reconciliation: %s", warn)

    if state.daily_pnl_date != today_ny:
        state.daily_pnl_date = today_ny
        state.daily_pnl_marker = 0.0

    vix_level = None
    if market_data_override is None and settings.specialized_agents.enable_macro_vix:
        vix_level = fetch_macro_vix()
        logger.info("Macro VIX level: %s", vix_level)

    # 1. Stage 1: Parallel Market Scan (Closed Bars Only + Freshness Gate)
    all_symbols = list(dict.fromkeys(settings.symbols + list(state.open_positions.keys())))
    raw_map = (
        {k: v for k, v in market_data_override.items() if v is not None and len(v) >= 30}
        if market_data_override is not None
        else fetch_universe_parallel(
            all_symbols,
            broker=settings.broker,
            timeframe=settings.timeframe,
            max_workers=12,
        )
    )

    enriched_data: dict[str, pd.DataFrame] = {}
    latest_prices: dict[str, float] = {}
    for sym, raw_df in raw_map.items():
        clean_df = raw_df
        if market_data_override is None:
            clean_df = filter_closed_bars(raw_df, settings.timeframe, now_utc)
            if not is_data_fresh(
                clean_df,
                settings.timeframe,
                now_utc,
                max_age_minutes=settings.schedule.max_bar_age_minutes,
            ):
                if sym not in state.open_positions:
                    continue

        ind_df = compute_indicators(
            clean_df,
            ema_fast=settings.strategies.trend.ema_fast,
            ema_slow=settings.strategies.trend.ema_slow,
            donchian_len=settings.strategies.trend.donchian,
            rsi_short_len=settings.strategies.meanrev.rsi_len,
            sma_exit_len=settings.strategies.meanrev.sma_exit,
            roc_len=settings.strategies.momentum.roc_len,
        )
        enriched_data[sym] = ind_df
        latest_prices[sym] = round(float(ind_df.iloc[-1]["close"]), 2)

    if not enriched_data:
        msg = (
            "⚠️ <b>تعذر جلب بيانات سوق حديثة</b>\n"
            f"الوقت: {now_local_str}\n"
            "البيانات قديمة أو تعذر تحديثها، سيعاود البوت المحاولة في الدورة القادمة."
        )
        logger.error("No fresh market data fetched for any symbol.")
        if settings.alerts.telegram_enabled:
            send_telegram_message(msg)
        return 1

    # Stage C: Resolve previously logged PENDING shadow signals & sync multi-source learning
    resolve_pending_shadow_signals(enriched_data, now_utc, shadow_path=shadow_path)
    learned_new = learning.sync_from_shadow_and_outcomes(shadow_path=shadow_path)
    if learned_new > 0:
        logger.info("LearningEngine ingested %d new resolved shadow/lab outcomes.", learned_new)

    # Forward Lab (B1/B2): Record V0-V8 variant signals + Random Twins on new closed bars
    spy_above_ema50 = True
    if "SPY" in enriched_data and len(enriched_data["SPY"]) >= 50:
        spy_last = enriched_data["SPY"].iloc[-1]
        spy_above_ema50 = float(spy_last["close"]) > float(spy_last["ema_slow"])

    for sym, ind_df in enriched_data.items():
        if ind_df.empty or "timestamp" not in ind_df.columns:
            continue
        last_bar_iso = ind_df.iloc[-1]["timestamp"].to_pydatetime().isoformat()
        if state.last_processed_bar_ts.get(sym) == last_bar_iso:
            continue
        state.last_processed_bar_ts[sym] = last_bar_iso
        if market_data_override is None:
            for var_id, var_sig in evaluate_variants_for_symbol(
                symbol=sym,
                df=ind_df,
                settings=settings,
                now_utc=now_utc,
                spy_above_ema50=spy_above_ema50,
                timeframe=settings.timeframe,
            ):
                record_variant_signal(
                    ts_bar_close=ind_df.iloc[-1]["timestamp"].to_pydatetime(),
                    time_bucket=now_ny_dt.hour,
                    variant=var_id,
                    signal=var_sig,
                    signals_path=lab_signals_path,
                )

    # 2. Manage Open Positions (Multi-Bar Scan: Hard SL/TP, Auto Break-Even, Trailing, EOD Flatten)
    closed_count = 0
    for sym in list(state.open_positions.keys()):
        pos = state.open_positions[sym]
        df = enriched_data.get(sym)
        if df is None:
            continue

        decision = evaluate_exit(pos, df, settings, now_utc)
        pos.last_checked_utc = now_utc.isoformat()

        if decision.breakeven_activated and not decision.should_exit and settings.alerts.telegram_enabled:
            be_msg = (
                f"🛡️ <b>تأمين صفقة {sym} عند نقطة التعادل (Auto Break-Even)</b>\n"
                f"حققت الصفقة 50% من هدفها، وتم رفع وقف الخسارة تلقائياً إلى <b>${pos.stop_loss:,.2f}</b> "
                "بحيث أصبحت الصفقة محمية من الخسارة."
            )
            send_telegram_message(be_msg)

        if decision.should_exit:
            fill = broker.submit_sell(sym, pos.qty, decision.exit_price)
            exit_price = fill.fill_price
            gross_pnl = (exit_price - pos.entry_price) * pos.qty
            net_pnl = round(gross_pnl - fill.fees, 2)
            pnl_pct = round(((exit_price - pos.entry_price) / pos.entry_price) * 100.0, 2)
            risk_per_share = max(0.01, pos.entry_price - pos.stop_loss)
            r_multiple = round((exit_price - pos.entry_price) / risk_per_share, 2)

            mfe_pct = round(((pos.highest_price - pos.entry_price) / pos.entry_price) * 100.0, 2)
            mae_pct = round(((pos.entry_price - pos.lowest_price) / pos.entry_price) * 100.0, 2)

            if settings.broker == "local_paper":
                state.cash = round(state.cash + (exit_price * pos.qty) - fill.fees, 2)

            state.total_realized_pnl = round(state.total_realized_pnl + net_pnl, 2)
            state.daily_pnl_marker = round(state.daily_pnl_marker + net_pnl, 2)
            state.closed_trades_count += 1
            if net_pnl > 0:
                state.winning_trades_count += 1

            if pos.entry_time_ny[:10] == today_ny:
                state.day_trade_dates.append(today_ny)
                state.day_trade_dates = state.day_trade_dates[-20:]
            del state.open_positions[sym]
            closed_count += 1

            state.equity, state.cash = broker.get_account_equity_and_cash(state, latest_prices)
            state.peak_equity = max(state.peak_equity, state.equity)

            ai_lesson = committee.reflect_on_closed_trade(
                symbol=sym,
                strategy=pos.strategy,
                entry_price=pos.entry_price,
                exit_price=exit_price,
                pnl_usd=net_pnl,
                pnl_pct=pnl_pct,
                r_multiple=r_multiple,
                reason_ar=decision.reason_ar,
                mae_pct=mae_pct,
                mfe_pct=mfe_pct,
            )
            learning_note = learning.record_closed_trade(
                symbol=sym,
                strategy=pos.strategy,
                pnl_usd=net_pnl,
                pnl_pct=pnl_pct,
                r_multiple=r_multiple,
                reason_code=decision.reason_code,
                mae_pct=mae_pct,
                mfe_pct=mfe_pct,
                ai_lesson_ar=ai_lesson,
                regime=pos.regime,
                hour_ny=now_ny_dt.hour,
            )
            state.disabled_strategies = learning.get_disabled_strategies()

            append_journal_row(
                {
                    "timestamp": now_utc.isoformat(),
                    "date": today_ny,
                    "symbol": sym,
                    "tactic": pos.strategy,
                    "event": "CLOSE",
                    "regime": pos.regime,
                    "side": "SELL",
                    "qty": pos.qty,
                    "price": exit_price,
                    "stop_price": pos.stop_loss,
                    "take_profit": pos.take_profit,
                    "expected_profit_pct": pos.expected_profit_pct,
                    "pnl_usd": net_pnl,
                    "pnl_pct": pnl_pct,
                    "reason": decision.reason_code,
                    "fees": fill.fees,
                    "slippage": fill.slippage,
                    "r_multiple": r_multiple,
                    "mae": mae_pct,
                    "mfe": mfe_pct,
                    "confidence": pos.confidence,
                },
                journal_path=journal_path,
            )

            if settings.alerts.telegram_enabled:
                close_msg = format_trade_closed_message(
                    pos=pos,
                    exit_price=exit_price,
                    exit_time_local=now_local_str,
                    exit_time_ny=now_ny_str,
                    pnl_usd=net_pnl,
                    pnl_pct=pnl_pct,
                    r_multiple=r_multiple,
                    reason_ar=decision.reason_ar,
                    learning_note_ar=learning_note,
                    mode=settings.mode,
                    broker=settings.broker,
                    new_equity=state.equity,
                )
                send_telegram_message(close_msg)

    # 3. Refresh Equity & Check Portfolio Risk Gates
    state.equity, state.cash = broker.get_account_equity_and_cash(state, latest_prices)
    state.peak_equity = max(state.peak_equity, state.equity)

    can_trade, kill_switch, risk_note = check_portfolio_risk_gates(state, settings.risk)

    if kill_switch:
        trigger_halt(risk_note, halt_path=halt_path)
        logger.error("Kill-switch triggered: %s", risk_note)
        if settings.alerts.telegram_enabled:
            send_telegram_message(f"🚨 <b>إيقاف طوارئ تلقائي (Kill Switch)</b>\n{risk_note}")
        state.last_run_date = today_ny
        state.last_run_timestamp = now_utc.isoformat()
        save_state(state, state_path)
        return 0

    # 4. Stage 1 Technical Screening -> Stage 2 Deep Filtering + Stage C Shadow Logging
    opened_count = 0
    weights = learning.get_weights()
    disabled = learning.get_disabled_strategies()
    state.disabled_strategies = disabled

    if can_trade:
        raw_candidates = []
        for sym in settings.symbols:
            if sym in state.open_positions or sym not in enriched_data:
                continue
            sym_signals = evaluate_symbol_signals(
                symbol=sym,
                df=enriched_data[sym],
                settings=settings,
                strategy_weights=weights,
                disabled_strategies=disabled,
                now_utc=now_utc,
                daily_bias="NEUTRAL",
                optimized_symbol_params=optimized_params.get(sym) if settings.execution.use_optimized_params else None,
            )
            if sym_signals:
                raw_candidates.append(sym_signals[0])

        raw_candidates.sort(
            key=lambda s: s.confidence * (1.0 + s.expected_profit_pct / 10.0),
            reverse=True,
        )
        top_candidates = raw_candidates[: settings.execution.max_deep_candidates]
        logger.info(
            "Stage 1 found %d qualifying signals out of %d symbols; deep-scanning top %d.",
            len(raw_candidates),
            len(enriched_data),
            len(top_candidates),
        )

        for sig in top_candidates:
            if len(state.open_positions) >= settings.risk.max_open_positions:
                _record_shadow(
                    now_utc=now_utc, now_ny_dt=now_ny_dt, sig=sig,
                    decision_label="VETO_MAX_POS", shadow_path=shadow_path, vix_level=vix_level,
                )
                continue

            if not can_open_in_sector(
                sig.symbol,
                state,
                max_per_sector=settings.risk.max_positions_per_sector,
            ):
                logger.info("Skipping %s: sector correlation cap reached.", sig.symbol)
                _record_shadow(
                    now_utc=now_utc, now_ny_dt=now_ny_dt, sig=sig,
                    decision_label="VETO_SECTOR", shadow_path=shadow_path, vix_level=vix_level,
                )
                continue

            if market_data_override is None and settings.specialized_agents.enable_earnings_blackout:
                near_earn, earn_date = is_near_earnings(
                    sig.symbol,
                    blackout_days=settings.specialized_agents.earnings_blackout_days,
                )
                if near_earn:
                    logger.info("Skipping %s: earnings blackout near %s.", sig.symbol, earn_date)
                    _record_shadow(
                        now_utc=now_utc, now_ny_dt=now_ny_dt, sig=sig,
                        decision_label="VETO_EARNINGS", shadow_path=shadow_path, vix_level=vix_level,
                    )
                    continue

            daily_bias = "NEUTRAL"
            if (
                market_data_override is None
                and settings.specialized_agents.enable_mtf_filter
                and settings.timeframe != "1D"
            ):
                daily_bias = fetch_daily_trend_bias(sig.symbol, broker=settings.broker)
                sig.daily_bias = daily_bias
                if daily_bias == "BEARISH":
                    logger.info("Skipping %s: daily higher-timeframe bias is BEARISH.", sig.symbol)
                    _record_shadow(
                        now_utc=now_utc, now_ny_dt=now_ny_dt, sig=sig,
                        decision_label="VETO_MTF_BEARISH", shadow_path=shadow_path, vix_level=vix_level,
                    )
                    continue
                if daily_bias == "BULLISH":
                    sig.reasons_ar.append("توافق الأطر الزمنية: الاتجاه اليومي العام صاعد (MTF)")

            news_report: NewsSentimentReport | None = None
            if market_data_override is None and settings.specialized_agents.enable_news_sentiment:
                news_report = fetch_news_sentiment(sig.symbol)

            strat_stats = learning.get_strategy_summary(sig.strategy)
            ctx_insights = learning.get_context_insights(sig.strategy, sig.regime, now_ny_dt.hour)
            decision = committee.review_signal(
                signal=sig,
                strategy_stats=strat_stats,
                recent_lessons=learning.memory.recent_lessons,
                open_positions_count=len(state.open_positions),
                max_open_positions=settings.risk.max_open_positions,
                news_report=news_report,
                vix_level=vix_level,
                context_insights=ctx_insights,
            )
            votes_dump = [{"agent": v.agent_name_ar, "vote": v.vote, "score": v.score} for v in decision.votes]
            if not decision.approved:
                logger.info("AI Committee vetoed %s (%s): %s", sig.symbol, sig.strategy, decision.summary_ar)
                _record_shadow(
                    now_utc=now_utc, now_ny_dt=now_ny_dt, sig=sig,
                    decision_label="VETO_COMMITTEE", shadow_path=shadow_path,
                    vix_level=vix_level, news_report=news_report,
                    committee_votes=votes_dump, adj_conf=decision.adjusted_confidence,
                )
                continue

            qty = calculate_position_size(
                equity=state.equity,
                cash=state.cash,
                entry_price=sig.entry_price,
                stop_loss=sig.stop_loss,
                risk_cfg=settings.risk,
                current_open_risk_usd=current_open_risk(state),
            )
            if qty <= 0:
                _record_shadow(
                    now_utc=now_utc, now_ny_dt=now_ny_dt, sig=sig,
                    decision_label="VETO_RISK", shadow_path=shadow_path,
                    vix_level=vix_level, news_report=news_report,
                    committee_votes=votes_dump, adj_conf=decision.adjusted_confidence,
                )
                continue

            _record_shadow(
                now_utc=now_utc, now_ny_dt=now_ny_dt, sig=sig,
                decision_label="TAKEN", shadow_path=shadow_path,
                vix_level=vix_level, news_report=news_report,
                committee_votes=votes_dump, adj_conf=decision.adjusted_confidence,
            )

            fill = broker.submit_buy(
                sig.symbol,
                qty,
                sig.entry_price,
                stop_loss=sig.stop_loss,
                take_profit=sig.take_profit,
            )
            if settings.broker == "local_paper":
                state.cash = round(state.cash - (fill.fill_price * qty) - fill.fees, 2)

            pos = PositionState(
                symbol=sig.symbol,
                strategy=sig.strategy,
                regime=sig.regime,
                side="BUY",
                qty=qty,
                entry_price=fill.fill_price,
                stop_loss=sig.stop_loss,
                take_profit=sig.take_profit,
                trailing_stop=sig.trailing_stop,
                expected_profit_pct=sig.expected_profit_pct,
                risk_pct=sig.risk_pct,
                risk_reward_ratio=sig.risk_reward_ratio,
                confidence=decision.adjusted_confidence,
                entry_time_utc=now_utc.isoformat(),
                entry_time_local=now_local_str,
                entry_time_ny=now_ny_str,
                planned_exit_date=sig.planned_exit_utc[:10],
                planned_exit_utc=sig.planned_exit_utc,
                planned_exit_local=sig.planned_exit_local,
                max_hold_hours=sig.max_hold_hours,
                highest_price=fill.fill_price,
                lowest_price=fill.fill_price,
                entry_reasons=sig.reasons_ar,
                ai_note=decision.summary_ar,
                news_sentiment_label=news_report.label_ar if news_report else "",
                vix_level=vix_level,
                order_id=fill.order_id,
                last_checked_utc=now_utc.isoformat(),
            )
            state.open_positions[sig.symbol] = pos
            opened_count += 1

            state.equity, state.cash = broker.get_account_equity_and_cash(state, latest_prices)

            append_journal_row(
                {
                    "timestamp": now_utc.isoformat(),
                    "date": today_ny,
                    "symbol": sig.symbol,
                    "tactic": sig.strategy,
                    "event": "OPEN",
                    "regime": sig.regime,
                    "side": "BUY",
                    "qty": qty,
                    "price": fill.fill_price,
                    "stop_price": sig.stop_loss,
                    "take_profit": sig.take_profit,
                    "expected_profit_pct": sig.expected_profit_pct,
                    "pnl_usd": 0.0,
                    "pnl_pct": 0.0,
                    "reason": "ENTRY_SIGNAL",
                    "fees": fill.fees,
                    "slippage": fill.slippage,
                    "r_multiple": 0.0,
                    "mae": 0.0,
                    "mfe": 0.0,
                    "confidence": decision.adjusted_confidence,
                },
                journal_path=journal_path,
            )

            if settings.alerts.telegram_enabled:
                open_msg = format_trade_opened_message(
                    pos=pos,
                    mode=settings.mode,
                    broker=settings.broker,
                    equity=state.equity,
                    ai_summary=decision.summary_ar,
                    timeframe=settings.timeframe,
                    used_llm=decision.used_llm,
                )
                send_telegram_message(open_msg)

    # 5. Persist State & Send Clean Summary
    state.last_run_date = today_ny
    state.last_run_timestamp = now_utc.isoformat()
    save_state(state, state_path)

    is_manual_run = os.getenv("GITHUB_EVENT_NAME", "") == "workflow_dispatch"
    is_eod_window = (now_ny_dt.hour == 15 and now_ny_dt.minute >= 30) or now_ny_dt.hour >= 16
    should_send_summary = (
        settings.alerts.telegram_enabled
        and opened_count == 0
        and closed_count == 0
        and settings.alerts.send_no_trade_summary
        and (not settings.alerts.quiet_intraday_no_trade or is_manual_run or is_eod_window)
    )

    if should_send_summary:
        note = risk_note or "لم تتوفر فرصة قناص (ثقة +68% وتوافق عائلتين مستقلتين) بين الـ 95 سهماً حالياً."
        summary_msg = format_status_summary_message(
            state=state,
            latest_prices=latest_prices,
            weights=weights,
            scanned_count=len(enriched_data),
            opened_count=opened_count,
            closed_count=closed_count,
            now_local=now_local_str,
            now_ny=now_ny_str,
            mode=settings.mode,
            broker=settings.broker,
            note_ar=note,
            vix_level=vix_level,
            llm_active=committee.has_llm,
        )
        send_telegram_message(summary_msg)

    logger.info(
        "Cycle complete: scanned=%d, opened=%d, closed=%d, equity=%.2f",
        len(enriched_data),
        opened_count,
        closed_count,
        state.equity,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
