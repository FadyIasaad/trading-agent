"""Fast multi-analysis strategy engine (15m/1h/1D), MTF confluence, optimizer params, & fast exits."""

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


def _snapshot(row: pd.Series) -> dict[str, float]:
    keys = [
        "close", "ema_20", "ema_fast", "ema_slow", "rsi_short", "rsi_14",
        "adx", "atr", "atr_pct", "macd", "macd_hist", "roc", "volume_ratio",
        "bb_lower", "bb_upper", "sma_exit",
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
    """Evaluate all enabled fast high-potential strategies on the latest bar."""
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

    mtf_bonus = 0.06 if daily_bias == "BULLISH" else (-0.08 if daily_bias == "BEARISH" else 0.0)
    if not settings.specialized_agents.enable_mtf_filter:
        mtf_bonus = 0.0

    # 1. Fast Trend Following
    if "trend_following" not in disabled_strategies:
        t_cfg = settings.strategies.trend
        above_emas = close > float(row["ema_fast"]) and float(row["ema_fast"]) >= float(row["ema_slow"]) * 0.998
        breakout = pd.notna(row["donchian_high"]) and close >= float(row["donchian_high"]) * 0.998
        pullback_bounce = (
            close > float(row["ema_20"])
            and float(prev["close"]) <= float(prev["ema_20"]) * 1.003
            and float(row["macd_hist"]) > 0
        )
        macd_bullish = float(row["macd"]) > float(row["macd_signal"])

        if above_emas and (breakout or pullback_bounce) and regime in ("TRENDING_UP", "RANGING"):
            score = 0.54 + mtf_bonus
            reasons = [f"اتجاه صاعد سريع أعلى المتوسطات (فريم {settings.timeframe})"]
            if breakout:
                score += 0.14
                reasons.append(f"اختراق قمة آخر {t_cfg.donchian} شمعة (Donchian)")
            if pullback_bounce:
                score += 0.10
                reasons.append("ارتداد سريع من EMA20 مع زخم صاعد")
            if macd_bullish:
                score += 0.10
                reasons.append("تقاطع MACD إيجابي")
            if daily_bias == "BULLISH" and settings.specialized_agents.enable_mtf_filter:
                reasons.append("توافق مع الاتجاه اليومي الصاعد (MTF)")

            stop_mult = opt_stop or t_cfg.stop_atr
            tp_mult = opt_tp or t_cfg.take_profit_atr
            weight = strategy_weights.get("trend_following", 1.0)
            confidence = min(0.98, max(0.1, round(score * weight, 4)))
            stop_loss = round(close - stop_mult * atr, 2)
            take_profit = round(close + tp_mult * atr, 2)
            trailing_stop = round(close - t_cfg.trail_atr * atr, 2)
            exp_pct = round(((take_profit - close) / close) * 100.0, 2)
            risk_pct = round(((close - stop_loss) / close) * 100.0, 2)
            rr = round(exp_pct / risk_pct, 2) if risk_pct > 0 else 0.0
            exit_utc, exit_local = _compute_planned_exit(now_utc, t_cfg.max_hold_hours, settings.timezone_display)

            if confidence >= settings.strategies.min_confidence_score and rr >= 1.5:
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

    # 2. Fast Mean Reversion (Quick Oversold Bounce)
    if "mean_reversion" not in disabled_strategies:
        m_cfg = settings.strategies.meanrev
        rsi_oversold = float(row["rsi_short"]) <= m_cfg.rsi_entry
        bb_oversold = close <= float(row["bb_lower"]) * 1.002 and float(row["rsi_14"]) <= 42.0
        not_crashing = daily_bias != "BEARISH" or not settings.specialized_agents.enable_mtf_filter

        if (rsi_oversold or bb_oversold) and not_crashing and regime != "HIGH_VOLATILITY":
            score = 0.56 + max(0.0, mtf_bonus)
            reasons = []
            if rsi_oversold:
                score += 0.14
                reasons.append(f"تشبع بيعي سريع على RSI({m_cfg.rsi_len}) = {float(row['rsi_short']):.1f}")
            if bb_oversold:
                score += 0.12
                reasons.append("ملامسة الحد السفلي لمؤشر Bollinger Bands")
            if float(row["rsi_14"]) <= 38.0:
                score += 0.08
                reasons.append(f"RSI(14) في منطقة ارتداد سريعة ({float(row['rsi_14']):.1f})")
            if daily_bias == "BULLISH" and settings.specialized_agents.enable_mtf_filter:
                reasons.append("الاتجاه اليومي داعم للارتداد (MTF)")

            stop_mult = opt_stop or m_cfg.stop_atr
            tp_mult = opt_tp or m_cfg.take_profit_atr
            weight = strategy_weights.get("mean_reversion", 1.0)
            confidence = min(0.98, max(0.1, round(score * weight, 4)))
            stop_loss = round(close - stop_mult * atr, 2)
            atr_target = close + tp_mult * atr
            take_profit = round(max(atr_target, float(row["sma_20"])), 2)
            trailing_stop = stop_loss
            exp_pct = round(((take_profit - close) / close) * 100.0, 2)
            risk_pct = round(((close - stop_loss) / close) * 100.0, 2)
            rr = round(exp_pct / risk_pct, 2) if risk_pct > 0 else 0.0
            exit_utc, exit_local = _compute_planned_exit(now_utc, m_cfg.max_hold_hours, settings.timezone_display)

            if confidence >= settings.strategies.min_confidence_score and rr >= 1.4:
                signals.append(
                    TradeSignal(
                        symbol=symbol,
                        strategy="mean_reversion",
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
                        max_hold_hours=m_cfg.max_hold_hours,
                        planned_exit_utc=exit_utc,
                        planned_exit_local=exit_local,
                        reasons_ar=reasons,
                        indicators_snapshot=_snapshot(row),
                    )
                )

    # 3. Fast Momentum & Volume Breakout
    if "momentum_breakout" not in disabled_strategies:
        mom_cfg = settings.strategies.momentum
        strong_roc = float(row["roc"]) >= mom_cfg.min_roc_pct
        vol_surge = float(row["volume_ratio"]) >= mom_cfg.volume_surge_ratio
        above_ema20 = close > float(row["ema_20"])
        macd_rising = float(row["macd_hist"]) > float(prev["macd_hist"]) and float(row["macd_hist"]) > 0

        if strong_roc and above_ema20 and (vol_surge or macd_rising) and regime != "TRENDING_DOWN":
            score = 0.52 + mtf_bonus
            reasons = [f"زخم سريع (+{float(row['roc']):.2f}% خلال {mom_cfg.roc_len} شموع)"]
            if vol_surge:
                score += 0.16
                reasons.append(f"تدفق سيولة قوي ({float(row['volume_ratio']):.2f}x المتوسط)")
            if macd_rising:
                score += 0.12
                reasons.append("تسارع إيجابي في MACD Histogram")
            if 50.0 <= float(row["rsi_14"]) <= 72.0:
                score += 0.08
                reasons.append(f"RSI(14) في نطاق زخم صحي ({float(row['rsi_14']):.1f})")

            stop_mult = opt_stop or mom_cfg.stop_atr
            tp_mult = opt_tp or mom_cfg.take_profit_atr
            weight = strategy_weights.get("momentum_breakout", 1.0)
            confidence = min(0.98, max(0.1, round(score * weight, 4)))
            stop_loss = round(close - stop_mult * atr, 2)
            take_profit = round(close + tp_mult * atr, 2)
            trailing_stop = round(close - mom_cfg.trail_atr * atr, 2)
            exp_pct = round(((take_profit - close) / close) * 100.0, 2)
            risk_pct = round(((close - stop_loss) / close) * 100.0, 2)
            rr = round(exp_pct / risk_pct, 2) if risk_pct > 0 else 0.0
            exit_utc, exit_local = _compute_planned_exit(now_utc, mom_cfg.max_hold_hours, settings.timezone_display)

            if confidence >= settings.strategies.min_confidence_score and rr >= 1.5:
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

    # Rank by combined confidence AND expected profit potential
    signals.sort(key=lambda s: s.confidence * (1.0 + s.expected_profit_pct / 10.0), reverse=True)
    return signals


def evaluate_exit(
    position: PositionState,
    df: pd.DataFrame,
    settings: Settings,
    now_utc: datetime,
) -> ExitDecision:
    """Evaluate fast exit conditions (Stop-Loss, Take-Profit, Trailing Stop, RSI/SMA, Time-Stop)."""
    if df is None or df.empty:
        return ExitDecision(should_exit=False)

    row = df.iloc[-1]
    close = float(row["close"])
    high = float(row["high"])
    low = float(row["low"])
    atr = float(row["atr"]) if float(row.get("atr", 0.0)) > 0 else close * 0.005

    if low <= position.stop_loss or close <= position.stop_loss:
        return ExitDecision(
            should_exit=True,
            reason_code="STOP_LOSS",
            reason_ar="وصول السعر إلى وقف الخسارة المحدد لحماية رأس المال",
            exit_price=round(min(close, position.stop_loss), 2),
        )

    if high >= position.take_profit or close >= position.take_profit:
        return ExitDecision(
            should_exit=True,
            reason_code="TAKE_PROFIT",
            reason_ar="تحقق هدف جني الأرباح السريع بنجاح",
            exit_price=round(max(close, position.take_profit), 2),
        )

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

    if position.strategy == "mean_reversion":
        m_cfg = settings.strategies.meanrev
        if float(row["rsi_short"]) >= m_cfg.rsi_exit and close > position.entry_price:
            return ExitDecision(
                should_exit=True,
                reason_code="TECHNICAL_EXIT",
                reason_ar=f"إشارة خروج فنية سريعة (RSI({m_cfg.rsi_len}) فوق {m_cfg.rsi_exit})",
                exit_price=round(close, 2),
            )
        if close >= float(row["sma_exit"]) and close > position.entry_price * 1.002:
            return ExitDecision(
                should_exit=True,
                reason_code="SMA_EXIT",
                reason_ar=f"ارتداد السعر فوق SMA({m_cfg.sma_exit}) مع تحقيق ربح سريع",
                exit_price=round(close, 2),
            )

    planned_utc_str = position.planned_exit_utc or position.planned_exit_date
    if planned_utc_str:
        try:
            if "T" in planned_utc_str:
                planned_dt = datetime.fromisoformat(planned_utc_str)
                if planned_dt.tzinfo is None:
                    planned_dt = planned_dt.replace(tzinfo=timezone.utc)
                if now_utc >= planned_dt:
                    return ExitDecision(
                        should_exit=True,
                        reason_code="TIME_STOP",
                        reason_ar="انتهاء المدة السريعة المحددة للصفقة (Time Stop)",
                        exit_price=round(close, 2),
                    )
            else:
                today_str = now_utc.strftime("%Y-%m-%d")
                if today_str >= planned_utc_str:
                    return ExitDecision(
                        should_exit=True,
                        reason_code="TIME_STOP",
                        reason_ar="انتهاء المدة المحددة للصفقة (Time Stop)",
                        exit_price=round(close, 2),
                    )
        except ValueError:
            pass

    return ExitDecision(should_exit=False, updated_trailing_stop=updated_trail)
