"""Fast Sniper strategy engine: multi-method technical confluence, hard max SL, technical TP, & Auto Break-Even."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo

import pandas as pd

from src.config import Settings
from src.state import PositionState

STRATEGY_NAMES_AR = {
    "trend_following": "تتبع الاتجاه السريع (Fast Trend)",
    "mean_reversion": "الارتداد السريع للمتوسط (Fast Mean Reversion)",
    "momentum_breakout": "اختراق الزخم والسيولة (Momentum Breakout)",
}

REGIME_NAMES_AR = {
    "TRENDING_UP": "اتجاه صاعد قوي",
    "TRENDING_DOWN": "اتجاه هابط",
    "RANGING": "سوق عرضي (تذبذب)",
    "HIGH_VOLATILITY": "تقلب مرتفع",
}

MTF_NAMES_AR = {
    "BULLISH": "صاعد",
    "BEARISH": "هابط",
    "NEUTRAL": "محايد",
}


@dataclass
class TradeSignal:
    symbol: str
    strategy: str
    regime: str
    daily_bias: str
    entry_price: float
    stop_loss: float
    take_profit: float
    trailing_stop: float
    expected_profit_pct: float
    risk_pct: float
    risk_reward_ratio: float
    base_score: float
    adaptive_weight: float
    confidence: float
    max_hold_hours: int
    planned_exit_utc: str
    planned_exit_local: str
    reasons_ar: list[str] = field(default_factory=list)
    indicators_snapshot: dict[str, float] = field(default_factory=dict)


@dataclass
class ExitDecision:
    should_exit: bool
    reason_code: str = ""
    reason_ar: str = ""
    exit_price: float = 0.0
    updated_trailing_stop: Optional[float] = None
    updated_stop_loss: Optional[float] = None
    breakeven_activated: bool = False


def detect_regime(row: pd.Series, adx_threshold: float = 20.0) -> str:
    """Classify current market regime from ADX, EMAs, and ATR%."""
    atr_pct = float(row.get("atr_pct", 0.0))
    adx = float(row.get("adx", 0.0))
    close = float(row["close"])
    ema_fast = float(row["ema_fast"])
    ema_slow = float(row["ema_slow"])
    plus_di = float(row.get("plus_di", 0.0))
    minus_di = float(row.get("minus_di", 0.0))

    if atr_pct >= 4.0:
        return "HIGH_VOLATILITY"
    if adx >= adx_threshold:
        if close >= ema_fast and (ema_fast >= ema_slow or plus_di > minus_di):
            return "TRENDING_UP"
        if close < ema_fast and minus_di >= plus_di:
            return "TRENDING_DOWN"
    return "RANGING"


def _compute_planned_exit(
    now_utc: datetime,
    hold_hours: int,
    display_tz_name: str,
) -> tuple[str, str]:
    """Compute exact planned exit timestamp in UTC and user's local timezone."""
    exit_utc = now_utc + timedelta(hours=hold_hours)
    exit_local = exit_utc.astimezone(ZoneInfo(display_tz_name))
    return exit_utc.isoformat(), exit_local.strftime("%Y-%m-%d %H:%M (%Z)")


def _compute_hard_stop_and_tp(
    close: float,
    atr: float,
    row: pd.Series,
    stop_mult: float,
    tp_mult: float,
    max_stop_loss_pct: float,
    min_rr: float = 1.6,
) -> tuple[float, float, float, float, float]:
    """
    Compute technically anchored Stop-Loss (capped strictly at max_stop_loss_pct)
    and Take-Profit Sell Limit (anchored to ATR + technical resistance/Bollinger upper).
    Returns: (stop_loss, take_profit, expected_profit_pct, risk_pct, risk_reward_ratio)
    """
    atr_stop = close - stop_mult * atr
    hard_cap_stop = close * (1.0 - max_stop_loss_pct / 100.0)
    # Respect recent Donchian support if it sits cleanly between hard cap and current price
    donchian_low = float(row["donchian_low"]) if pd.notna(row.get("donchian_low")) else 0.0
    support_stop = donchian_low * 0.999 if (hard_cap_stop <= donchian_low < close * 0.997) else atr_stop
    stop_loss = round(max(hard_cap_stop, min(atr_stop, support_stop)), 2)
    if stop_loss >= close:
        stop_loss = round(close * 0.995, 2)

    risk_dist = max(0.01, close - stop_loss)
    atr_tp = close + tp_mult * atr
    min_rr_tp = close + (risk_dist * min_rr)
    bb_upper = float(row["bb_upper"]) if pd.notna(row.get("bb_upper")) else atr_tp
    # Anchor sell limit cleanly to technical resistance / ATR while ensuring strong R:R
    take_profit = round(max(atr_tp, min_rr_tp, min(bb_upper, close + (risk_dist * 3.0))), 2)

    exp_pct = round(((take_profit - close) / close) * 100.0, 2)
    risk_pct = round(((close - stop_loss) / close) * 100.0, 2)
    rr = round(exp_pct / risk_pct, 2) if risk_pct > 0 else 0.0
    return stop_loss, take_profit, exp_pct, risk_pct, rr


def _snapshot(row: pd.Series) -> dict[str, float]:
    keys = [
        "close", "ema_20", "ema_fast", "ema_slow", "rsi_short", "rsi_14",
        "adx", "atr", "atr_pct", "macd", "macd_hist", "roc", "volume_ratio",
        "bb_lower", "bb_upper", "sma_exit", "vwap", "vwap_diff_pct",
    ]
    return {k: round(float(row[k]), 4) for k in keys if k in row and pd.notna(row[k])}


def evaluate_symbol_signals(
    symbol: str,
    df: pd.DataFrame,
    settings: Settings,
    strategy_weights: dict[str, float],
    disabled_strategies: list[str],
    now_utc: datetime,
    daily_bias: str = "NEUTRAL",
    optimized_symbol_params: Optional[dict[str, Any]] = None,
) -> list[TradeSignal]:
    """Evaluate fast Sniper strategies requiring multi-method technical confluence and hard SL/TP."""
    if df is None or len(df) < 55:
        return []

    row = df.iloc[-1]
    prev = df.iloc[-2]
    close = float(row["close"])
    atr = float(row["atr"])
    if close <= 0 or atr <= 0:
        return []

    regime = detect_regime(row, settings.strategies.regime_adx_threshold)
    signals: list[TradeSignal] = []

    opt_stop = (
        float(optimized_symbol_params["stop_atr"])
        if optimized_symbol_params and "stop_atr" in optimized_symbol_params
        else None
    )
    opt_tp = (
        float(optimized_symbol_params["take_profit_atr"])
        if optimized_symbol_params and "take_profit_atr" in optimized_symbol_params
        else None
    )

    # Independent cross-method technical confirmations
    macd_bullish = float(row["macd"]) > float(row["macd_signal"])
    macd_rising = float(row["macd_hist"]) > float(prev["macd_hist"]) and float(row["macd_hist"]) > 0
    vol_strong = float(row["volume_ratio"]) >= 1.15
    adx_strong = float(row["adx"]) >= settings.strategies.regime_adx_threshold
    mtf_bullish = daily_bias == "BULLISH" and settings.specialized_agents.enable_mtf_filter

    mtf_bonus = 0.06 if mtf_bullish else (-0.08 if daily_bias == "BEARISH" else 0.0)
    if not settings.specialized_agents.enable_mtf_filter:
        mtf_bonus = 0.0

    min_methods = settings.strategies.min_agreeing_methods

    # 1. Fast Trend Following + Multi-Method Confluence
    if "trend_following" not in disabled_strategies:
        t_cfg = settings.strategies.trend
        above_emas = close > float(row["ema_fast"]) and float(row["ema_fast"]) >= float(row["ema_slow"]) * 0.998
        breakout = pd.notna(row["donchian_high"]) and close >= float(row["donchian_high"]) * 0.998
        pullback_bounce = (
            close > float(row["ema_20"])
            and float(prev["close"]) <= float(prev["ema_20"]) * 1.003
            and float(row["macd_hist"]) > 0
        )

        if above_emas and (breakout or pullback_bounce) and regime in ("TRENDING_UP", "RANGING"):
            methods_agreed = 1  # Price Action / EMA Trend
            score = 0.56 + mtf_bonus
            reasons = [f"تحليل الاتجاه: السعر أعلى EMA20/EMA50 على فريم {settings.timeframe}"]
            if breakout:
                methods_agreed += 1
                score += 0.12
                reasons.append(f"تحليل القنوات السعرية: اختراق قمة Donchian ({t_cfg.donchian})")
            elif pullback_bounce:
                score += 0.08
                reasons.append("ارتداد فني من EMA20 مع زخم صاعد")
            if macd_bullish:
                methods_agreed += 1
                score += 0.10
                reasons.append("تحليل الزخم: تقاطع MACD إيجابي")
            if vol_strong:
                methods_agreed += 1
                score += 0.08
                reasons.append(f"تحليل السيولة: حجم تداول أعلى من المتوسط ({float(row['volume_ratio']):.2f}x)")
            if adx_strong:
                score += 0.06
            if mtf_bullish:
                methods_agreed += 1
                reasons.append("توافق الأطر الزمنية: الاتجاه اليومي صاعد (MTF)")

            stop_loss, take_profit, exp_pct, risk_pct, rr = _compute_hard_stop_and_tp(
                close, atr, row, opt_stop or t_cfg.stop_atr, opt_tp or t_cfg.take_profit_atr,
                settings.risk.max_stop_loss_pct, min_rr=1.6,
            )
            trailing_stop = round(max(stop_loss, close - t_cfg.trail_atr * atr), 2)
            weight = strategy_weights.get("trend_following", 1.0)
            confidence = min(0.98, max(0.1, round(score * weight, 4)))
            exit_utc, exit_local = _compute_planned_exit(now_utc, t_cfg.max_hold_hours, settings.timezone_display)

            if methods_agreed >= min_methods and confidence >= settings.strategies.min_confidence_score and rr >= 1.6:
                signals.append(
                    TradeSignal(
                        symbol=symbol,
                        strategy="trend_following",
                        regime=regime,
                        daily_bias=daily_bias,
                        entry_price=round(close, 2),
                        stop_loss=stop_loss,
                        take_profit=take_profit,
                        trailing_stop=trailing_stop,
                        expected_profit_pct=exp_pct,
                        risk_pct=risk_pct,
                        risk_reward_ratio=rr,
                        base_score=round(score, 4),
                        adaptive_weight=round(weight, 3),
                        confidence=confidence,
                        max_hold_hours=t_cfg.max_hold_hours,
                        planned_exit_utc=exit_utc,
                        planned_exit_local=exit_local,
                        reasons_ar=reasons,
                        indicators_snapshot=_snapshot(row),
                    )
                )

    # 2. Fast Mean Reversion + Truly Independent Family Confluence
    if "mean_reversion" not in disabled_strategies:
        m_cfg = settings.strategies.meanrev
        rsi_oversold = float(row["rsi_short"]) <= m_cfg.rsi_entry
        bb_oversold = close <= float(row["bb_lower"]) * 1.002 and float(row["rsi_14"]) <= 42.0
        vwap_val = float(row.get("vwap", close))
        near_vwap_support = close >= vwap_val * 0.992 or float(row["close"]) > float(prev["close"])
        not_crashing = (
            regime != "TRENDING_DOWN" or daily_bias == "BULLISH" or close >= vwap_val * 0.995
        ) and (daily_bias != "BEARISH" or not settings.specialized_agents.enable_mtf_filter)

        if (rsi_oversold or bb_oversold) and not_crashing and regime != "HIGH_VOLATILITY":
            # Count Oversold Oscillator family ONCE (not 3x for RSI2 + BB + RSI14)
            methods_agreed = 1
            score = 0.56 + max(0.0, mtf_bonus)
            reasons = []
            if rsi_oversold:
                score += 0.10
                reasons.append(f"تحليل التشبع: RSI({m_cfg.rsi_len}) = {float(row['rsi_short']):.1f}")
            if bb_oversold:
                score += 0.08
                reasons.append("تحليل التذبذب: ملامسة الحد السفلي لـ Bollinger Bands")
            if near_vwap_support:
                methods_agreed += 1
                score += 0.07
                reasons.append("تحليل السياق السعري: ارتداد قريب من VWAP / شمعة انعكاس")
            if vol_strong:
                methods_agreed += 1
                score += 0.07
                reasons.append(f"تحليل السيولة: تدفق شرائي ({float(row['volume_ratio']):.2f}x)")
            if mtf_bullish:
                methods_agreed += 1
                reasons.append("توافق الأطر الزمنية: الاتجاه اليومي داعم (MTF)")

            stop_loss, take_profit, exp_pct, risk_pct, rr = _compute_hard_stop_and_tp(
                close, atr, row, opt_stop or m_cfg.stop_atr, opt_tp or m_cfg.take_profit_atr,
                settings.risk.max_stop_loss_pct, min_rr=1.5,
            )
            weight = strategy_weights.get("mean_reversion", 1.0)
            confidence = min(0.98, max(0.1, round(score * weight, 4)))
            exit_utc, exit_local = _compute_planned_exit(now_utc, m_cfg.max_hold_hours, settings.timezone_display)

            if methods_agreed >= min_methods and confidence >= settings.strategies.min_confidence_score and rr >= 1.5:
                signals.append(
                    TradeSignal(
                        symbol=symbol,
                        strategy="mean_reversion",
                        regime=regime,
                        daily_bias=daily_bias,
                        entry_price=round(close, 2),
                        stop_loss=stop_loss,
                        take_profit=take_profit,
                        trailing_stop=stop_loss,
                        expected_profit_pct=exp_pct,
                        risk_pct=risk_pct,
                        risk_reward_ratio=rr,
                        base_score=round(score, 4),
                        adaptive_weight=round(weight, 3),
                        confidence=confidence,
                        max_hold_hours=m_cfg.max_hold_hours,
                        planned_exit_utc=exit_utc,
                        planned_exit_local=exit_local,
                        reasons_ar=reasons,
                        indicators_snapshot=_snapshot(row),
                    )
                )

    # 3. Fast Momentum & Volume Breakout + Multi-Method Confluence
    if "momentum_breakout" not in disabled_strategies:
        mom_cfg = settings.strategies.momentum
        strong_roc = float(row["roc"]) >= mom_cfg.min_roc_pct
        vol_surge = float(row["volume_ratio"]) >= mom_cfg.volume_surge_ratio
        above_ema20 = close > float(row["ema_20"])

        if strong_roc and above_ema20 and (vol_surge or macd_rising) and regime != "TRENDING_DOWN":
            methods_agreed = 1  # Price Rate of Change Momentum
            score = 0.56 + mtf_bonus
            reasons = [f"تحليل الزخم: صعود سريع +{float(row['roc']):.2f}% خلال {mom_cfg.roc_len} شموع"]
            if vol_surge:
                methods_agreed += 1
                score += 0.14
                reasons.append(f"تحليل السيولة: قفزة حجم تداول ({float(row['volume_ratio']):.2f}x المتوسط)")
            if macd_rising:
                methods_agreed += 1
                score += 0.12
                reasons.append("تحليل المؤشرات: تسارع إيجابي في MACD Histogram")
            if 50.0 <= float(row["rsi_14"]) <= 72.0:
                score += 0.08
                reasons.append(f"RSI(14) في نطاق صعود صحي ({float(row['rsi_14']):.1f})")
            if mtf_bullish:
                methods_agreed += 1
                reasons.append("توافق الأطر الزمنية: الاتجاه اليومي صاعد (MTF)")

            stop_loss, take_profit, exp_pct, risk_pct, rr = _compute_hard_stop_and_tp(
                close, atr, row, opt_stop or mom_cfg.stop_atr, opt_tp or mom_cfg.take_profit_atr,
                settings.risk.max_stop_loss_pct, min_rr=1.6,
            )
            trailing_stop = round(max(stop_loss, close - mom_cfg.trail_atr * atr), 2)
            weight = strategy_weights.get("momentum_breakout", 1.0)
            confidence = min(0.98, max(0.1, round(score * weight, 4)))
            exit_utc, exit_local = _compute_planned_exit(now_utc, mom_cfg.max_hold_hours, settings.timezone_display)

            if methods_agreed >= min_methods and confidence >= settings.strategies.min_confidence_score and rr >= 1.6:
                signals.append(
                    TradeSignal(
                        symbol=symbol,
                        strategy="momentum_breakout",
                        regime=regime,
                        daily_bias=daily_bias,
                        entry_price=round(close, 2),
                        stop_loss=stop_loss,
                        take_profit=take_profit,
                        trailing_stop=trailing_stop,
                        expected_profit_pct=exp_pct,
                        risk_pct=risk_pct,
                        risk_reward_ratio=rr,
                        base_score=round(score, 4),
                        adaptive_weight=round(weight, 3),
                        confidence=confidence,
                        max_hold_hours=mom_cfg.max_hold_hours,
                        planned_exit_utc=exit_utc,
                        planned_exit_local=exit_local,
                        reasons_ar=reasons,
                        indicators_snapshot=_snapshot(row),
                    )
                )

    signals.sort(key=lambda s: s.confidence * (1.0 + s.expected_profit_pct / 10.0), reverse=True)
    return signals


def _evaluate_single_bar_exit(
    position: PositionState,
    row: pd.Series,
    settings: Settings,
    bar_utc: datetime,
) -> ExitDecision:
    """Evaluate exit rules for a single bar with gap-aware SL/TP."""
    open_p = float(row.get("open", row["close"]))
    close = float(row["close"])
    high = float(row["high"])
    low = float(row["low"])
    atr = float(row["atr"]) if float(row.get("atr", 0.0)) > 0 else close * 0.005

    # 1. Hard Stop-Loss check
    if low <= position.stop_loss or close <= position.stop_loss:
        is_be = position.stop_loss >= position.entry_price
        return ExitDecision(
            should_exit=True,
            reason_code="BREAKEVEN_STOP" if is_be else "STOP_LOSS",
            reason_ar=(
                "إغلاق عند نقطة التعادل (Break-Even) لحماية رأس المال دون خسارة"
                if is_be
                else "وصول السعر إلى الحد الأقصى لوقف الخسارة لحماية رأس المال"
            ),
            exit_price=round(
                min(open_p, position.stop_loss) if open_p <= position.stop_loss else position.stop_loss,
                2,
            ),
        )

    # 2. Technical Sell Limit (Take-Profit) check
    if high >= position.take_profit or close >= position.take_profit:
        return ExitDecision(
            should_exit=True,
            reason_code="TAKE_PROFIT",
            reason_ar="تحقق حد البيع وجني الأرباح الفني بنجاح",
            exit_price=round(max(close, position.take_profit), 2),
        )

    # 3. Auto Break-Even Protection (lock Stop-Loss to entry when 50% of target is achieved)
    updated_sl: Optional[float] = None
    breakeven_activated = False
    target_dist = max(0.01, position.take_profit - position.entry_price)
    progress = (max(position.highest_price, high) - position.entry_price) / target_dist
    if progress >= settings.risk.auto_breakeven_trigger and position.stop_loss < position.entry_price:
        updated_sl = round(position.entry_price * 1.0005, 2)
        breakeven_activated = True

    # 4. Trailing Stop update & check
    updated_trail = position.trailing_stop
    if position.strategy in ("trend_following", "momentum_breakout"):
        trail_mult = (
            settings.strategies.trend.trail_atr
            if position.strategy == "trend_following"
            else settings.strategies.momentum.trail_atr
        )
        candidate_trail = round(max(position.highest_price, high) - trail_mult * atr, 2)
        if candidate_trail > position.trailing_stop:
            updated_trail = candidate_trail
        if close <= position.trailing_stop and position.trailing_stop > position.stop_loss:
            return ExitDecision(
                should_exit=True,
                reason_code="TRAILING_STOP",
                reason_ar="تفعيل الوقف المتحرك لتأمين الأرباح المحققة",
                exit_price=round(close, 2),
            )

    # 5. Mean-Reversion Technical Exit
    if position.strategy == "mean_reversion":
        m_cfg = settings.strategies.meanrev
        if float(row["rsi_short"]) >= m_cfg.rsi_exit and close > position.entry_price:
            return ExitDecision(
                should_exit=True,
                reason_code="TECHNICAL_EXIT",
                reason_ar=f"إشارة بيع فنية سريعة (RSI({m_cfg.rsi_len}) فوق {m_cfg.rsi_exit})",
                exit_price=round(close, 2),
            )
        if close >= float(row["sma_exit"]) and close > position.entry_price * 1.002:
            return ExitDecision(
                should_exit=True,
                reason_code="SMA_EXIT",
                reason_ar=f"ارتداد السعر فوق SMA({m_cfg.sma_exit}) مع تحقيق ربح سريع",
                exit_price=round(close, 2),
            )

    # 6. Mandatory Intraday EOD Flatten before NY close (prevents overnight gap risk)
    if settings.timeframe in ("15m", "1h") and settings.schedule.flatten_before_close_minutes > 0:
        bar_ny = bar_utc.astimezone(ZoneInfo("America/New_York"))
        close_dt = bar_ny.replace(hour=16, minute=0, second=0, microsecond=0)
        flatten_dt = close_dt - timedelta(minutes=settings.schedule.flatten_before_close_minutes)
        if flatten_dt <= bar_ny <= close_dt + timedelta(minutes=15):
            return ExitDecision(
                should_exit=True,
                reason_code="EOD_FLATTEN",
                reason_ar="إغلاق إلزامي قبل نهاية جلسة السوق لتفادي مخاطر فجوة الليل",
                exit_price=round(close, 2),
            )

    # 7. Fast Time Stop
    planned_utc_str = position.planned_exit_utc or position.planned_exit_date
    if planned_utc_str:
        try:
            if "T" in planned_utc_str:
                planned_dt = datetime.fromisoformat(planned_utc_str)
                if planned_dt.tzinfo is None:
                    planned_dt = planned_dt.replace(tzinfo=timezone.utc)
                if bar_utc >= planned_dt:
                    return ExitDecision(
                        should_exit=True,
                        reason_code="TIME_STOP",
                        reason_ar="انتهاء المدة السريعة المحددة للصفقة (Time Stop)",
                        exit_price=round(close, 2),
                    )
            else:
                today_str = bar_utc.strftime("%Y-%m-%d")
                if today_str >= planned_utc_str:
                    return ExitDecision(
                        should_exit=True,
                        reason_code="TIME_STOP",
                        reason_ar="انتهاء المدة المحددة للصفقة (Time Stop)",
                        exit_price=round(close, 2),
                    )
        except ValueError:
            pass

    return ExitDecision(
        should_exit=False,
        updated_trailing_stop=updated_trail,
        updated_stop_loss=updated_sl,
        breakeven_activated=breakeven_activated,
    )


def evaluate_exit(
    position: PositionState,
    df: pd.DataFrame,
    settings: Settings,
    now_utc: datetime,
) -> ExitDecision:
    """Scan all bars since last_checked_utc (or entry) so missed runs never skip SL/TP."""
    if df is None or df.empty:
        return ExitDecision(should_exit=False)

    anchor_str = position.last_checked_utc or position.entry_time_utc
    bars_to_scan = df.tail(1)
    if anchor_str and "timestamp" in df.columns:
        try:
            anchor_dt = datetime.fromisoformat(anchor_str)
            if anchor_dt.tzinfo is None:
                anchor_dt = anchor_dt.replace(tzinfo=timezone.utc)
            missed = df[df["timestamp"] > anchor_dt]
            if not missed.empty:
                bars_to_scan = missed
        except ValueError:
            pass

    agg_be = False
    agg_sl: Optional[float] = None
    agg_trail: Optional[float] = None

    for idx in range(len(bars_to_scan)):
        bar = bars_to_scan.iloc[idx]
        bar_ts = now_utc
        if "timestamp" in bar and pd.notna(bar["timestamp"]):
            bar_ts = bar["timestamp"].to_pydatetime()
            if bar_ts.tzinfo is None:
                bar_ts = bar_ts.replace(tzinfo=timezone.utc)
        # On the final bar, also honor now_utc for EOD/Time-Stop checks
        eval_ts = max(bar_ts, now_utc) if idx == len(bars_to_scan) - 1 else bar_ts

        position.highest_price = max(position.highest_price or position.entry_price, float(bar["high"]))
        position.lowest_price = min(position.lowest_price or position.entry_price, float(bar["low"]))

        dec = _evaluate_single_bar_exit(position, bar, settings, eval_ts)
        if dec.updated_stop_loss is not None:
            position.stop_loss = dec.updated_stop_loss
            agg_sl = dec.updated_stop_loss
        if dec.updated_trailing_stop is not None:
            position.trailing_stop = dec.updated_trailing_stop
            agg_trail = dec.updated_trailing_stop
        if dec.breakeven_activated:
            agg_be = True
        if dec.should_exit:
            return dec

    return ExitDecision(
        should_exit=False,
        updated_trailing_stop=agg_trail,
        updated_stop_loss=agg_sl,
        breakeven_activated=agg_be,
    )
