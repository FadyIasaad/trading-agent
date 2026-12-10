"""Multi-analysis strategy engine (Trend, Mean Reversion, Momentum) & exit evaluator."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

from src.config import Settings
from src.state import PositionState

STRATEGY_NAMES_AR = {
    "trend_following": "تتبع الاتجاه (Trend Following)",
    "mean_reversion": "الارتداد للمتوسط (Mean Reversion)",
    "momentum_breakout": "اختراق الزخم والسيولة (Momentum Breakout)",
}

REGIME_NAMES_AR = {
    "TRENDING_UP": "اتجاه صاعد قوي",
    "TRENDING_DOWN": "اتجاه هابط",
    "RANGING": "سوق عرضي (تذبذب)",
    "HIGH_VOLATILITY": "تقلب مرتفع",
}


@dataclass
class TradeSignal:
    symbol: str
    strategy: str
    regime: str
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
    max_hold_days: int
    planned_exit_date: str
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

    if atr_pct >= 4.5:
        return "HIGH_VOLATILITY"
    if adx >= adx_threshold:
        if close >= ema_fast and (ema_fast >= ema_slow or plus_di > minus_di):
            return "TRENDING_UP"
        if close < ema_fast and minus_di >= plus_di:
            return "TRENDING_DOWN"
    return "RANGING"


def _add_trading_days(start_dt: datetime, trading_days: int) -> str:
    """Estimate calendar date after N trading days (Mon-Fri)."""
    current = start_dt
    added = 0
    while added < trading_days:
        current += timedelta(days=1)
        if current.weekday() < 5:
            added += 1
    return current.strftime("%Y-%m-%d")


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
    now_ny: datetime,
) -> list[TradeSignal]:
    """Evaluate all enabled analysis strategies on the latest bar and return qualifying signals."""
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

    # 1. Trend Following Analysis
    if "trend_following" not in disabled_strategies:
        t_cfg = settings.strategies.trend
        above_emas = close > float(row["ema_fast"]) and float(row["ema_fast"]) >= float(row["ema_slow"]) * 0.995
        breakout = pd.notna(row["donchian_high"]) and close >= float(row["donchian_high"]) * 0.995
        pullback_bounce = (
            close > float(row["ema_20"])
            and float(prev["close"]) <= float(prev["ema_20"]) * 1.005
            and float(row["macd_hist"]) > 0
        )
        macd_bullish = float(row["macd"]) > float(row["macd_signal"])

        if above_emas and (breakout or pullback_bounce) and regime in ("TRENDING_UP", "RANGING"):
            score = 0.52
            reasons = ["السعر أعلى المتوسطين المتحركين EMA50 و EMA200 (اتجاه صاعد)"]
            if breakout:
                score += 0.14
                reasons.append(f"اختراق قمة قناة Donchian لآخر {t_cfg.donchian} يوم")
            if pullback_bounce:
                score += 0.10
                reasons.append("ارتداد إيجابي من متوسط EMA20 مع زخم صاعد")
            if macd_bullish:
                score += 0.10
                reasons.append("تقاطع MACD إيجابي يدعم استمرار الصعود")
            if float(row["adx"]) >= settings.strategies.regime_adx_threshold:
                score += 0.08
                reasons.append(f"قوة اتجاه عالية (ADX = {float(row['adx']):.1f})")
            if float(row["volume_ratio"]) >= 1.1:
                score += 0.06
                reasons.append(f"سيولة أعلى من المتوسط ({float(row['volume_ratio']):.2f}x)")

            weight = strategy_weights.get("trend_following", 1.0)
            confidence = min(0.98, round(score * weight, 4))
            stop_loss = round(close - t_cfg.stop_atr * atr, 2)
            take_profit = round(close + t_cfg.take_profit_atr * atr, 2)
            trailing_stop = round(close - t_cfg.trail_atr * atr, 2)
            exp_pct = round(((take_profit - close) / close) * 100.0, 2)
            risk_pct = round(((close - stop_loss) / close) * 100.0, 2)
            rr = round(exp_pct / risk_pct, 2) if risk_pct > 0 else 0.0

            if confidence >= settings.strategies.min_confidence_score and rr >= 1.4:
                signals.append(
                    TradeSignal(
                        symbol=symbol,
                        strategy="trend_following",
                        regime=regime,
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
                        max_hold_days=t_cfg.time_stop_days,
                        planned_exit_date=_add_trading_days(now_ny, t_cfg.time_stop_days),
                        reasons_ar=reasons,
                        indicators_snapshot=_snapshot(row),
                    )
                )

    # 2. Mean Reversion Analysis (Oversold Bounce)
    if "mean_reversion" not in disabled_strategies:
        m_cfg = settings.strategies.meanrev
        rsi_oversold = float(row["rsi_short"]) <= m_cfg.rsi_entry
        bb_oversold = close <= float(row["bb_lower"]) * 1.005 and float(row["rsi_14"]) <= 40.0
        long_term_healthy = close >= float(row["ema_slow"]) * 0.96

        if (rsi_oversold or bb_oversold) and long_term_healthy and regime != "HIGH_VOLATILITY":
            score = 0.54
            reasons = []
            if rsi_oversold:
                score += 0.14
                reasons.append(f"تشبع بيعي حاد على مؤشر RSI({m_cfg.rsi_len}) = {float(row['rsi_short']):.1f}")
            if bb_oversold:
                score += 0.12
                reasons.append("وصول السعر للحد السفلي لمؤشر Bollinger Bands")
            if close >= float(row["ema_slow"]):
                score += 0.10
                reasons.append("الاتجاه العام طويل المدى ما زال إيجابياً (فوق EMA200)")
            if float(row["rsi_14"]) <= 35.0:
                score += 0.08
                reasons.append(f"مؤشر RSI(14) في منطقة شراء جذابة ({float(row['rsi_14']):.1f})")

            weight = strategy_weights.get("mean_reversion", 1.0)
            confidence = min(0.98, round(score * weight, 4))
            stop_loss = round(close - m_cfg.stop_atr * atr, 2)
            sma_target = float(row["sma_20"])
            atr_target = close + m_cfg.take_profit_atr * atr
            take_profit = round(max(atr_target, sma_target), 2)
            trailing_stop = stop_loss
            exp_pct = round(((take_profit - close) / close) * 100.0, 2)
            risk_pct = round(((close - stop_loss) / close) * 100.0, 2)
            rr = round(exp_pct / risk_pct, 2) if risk_pct > 0 else 0.0

            if confidence >= settings.strategies.min_confidence_score and rr >= 1.3:
                signals.append(
                    TradeSignal(
                        symbol=symbol,
                        strategy="mean_reversion",
                        regime=regime,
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
                        max_hold_days=m_cfg.time_stop_days,
                        planned_exit_date=_add_trading_days(now_ny, m_cfg.time_stop_days),
                        reasons_ar=reasons,
                        indicators_snapshot=_snapshot(row),
                    )
                )

    # 3. Momentum & Volume Breakout Analysis
    if "momentum_breakout" not in disabled_strategies:
        mom_cfg = settings.strategies.momentum
        strong_roc = float(row["roc"]) >= mom_cfg.min_roc_pct
        vol_surge = float(row["volume_ratio"]) >= mom_cfg.volume_surge_ratio
        above_ema20 = close > float(row["ema_20"])
        macd_rising = float(row["macd_hist"]) > float(prev["macd_hist"]) and float(row["macd_hist"]) > 0

        if strong_roc and above_ema20 and (vol_surge or macd_rising) and regime != "TRENDING_DOWN":
            score = 0.50
            reasons = [f"زخم سعري قوي (ارتفاع {float(row['roc']):.1f}% خلال {mom_cfg.roc_len} أيام)"]
            if vol_surge:
                score += 0.16
                reasons.append(f"قفزة في حجم التداول ({float(row['volume_ratio']):.2f}x المتوسط)")
            if macd_rising:
                score += 0.12
                reasons.append("تسارع إيجابي في مؤشر MACD Histogram")
            if close > float(row["ema_fast"]):
                score += 0.10
                reasons.append("توافق الزخم مع الاتجاه المتوسط (فوق EMA50)")
            if 50.0 <= float(row["rsi_14"]) <= 72.0:
                score += 0.08
                reasons.append(f"RSI(14) في نطاق صعود صحي ({float(row['rsi_14']):.1f})")

            weight = strategy_weights.get("momentum_breakout", 1.0)
            confidence = min(0.98, round(score * weight, 4))
            stop_loss = round(close - mom_cfg.stop_atr * atr, 2)
            take_profit = round(close + mom_cfg.take_profit_atr * atr, 2)
            trailing_stop = round(close - mom_cfg.trail_atr * atr, 2)
            exp_pct = round(((take_profit - close) / close) * 100.0, 2)
            risk_pct = round(((close - stop_loss) / close) * 100.0, 2)
            rr = round(exp_pct / risk_pct, 2) if risk_pct > 0 else 0.0

            if confidence >= settings.strategies.min_confidence_score and rr >= 1.5:
                signals.append(
                    TradeSignal(
                        symbol=symbol,
                        strategy="momentum_breakout",
                        regime=regime,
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
                        max_hold_days=mom_cfg.time_stop_days,
                        planned_exit_date=_add_trading_days(now_ny, mom_cfg.time_stop_days),
                        reasons_ar=reasons,
                        indicators_snapshot=_snapshot(row),
                    )
                )

    signals.sort(key=lambda s: s.confidence, reverse=True)
    return signals


def evaluate_exit(
    position: PositionState,
    df: pd.DataFrame,
    settings: Settings,
    today_ny: str,
) -> ExitDecision:
    """Evaluate whether an open position should be closed and update trailing stop."""
    if df is None or df.empty:
        return ExitDecision(should_exit=False)

    row = df.iloc[-1]
    close = float(row["close"])
    high = float(row["high"])
    low = float(row["low"])
    atr = float(row["atr"]) if float(row.get("atr", 0.0)) > 0 else close * 0.015

    # 1. Stop-Loss hit
    if low <= position.stop_loss or close <= position.stop_loss:
        return ExitDecision(
            should_exit=True,
            reason_code="STOP_LOSS",
            reason_ar="وصول السعر إلى وقف الخسارة المحدد لحماية رأس المال",
            exit_price=round(min(close, position.stop_loss), 2),
        )

    # 2. Take-Profit hit
    if high >= position.take_profit or close >= position.take_profit:
        return ExitDecision(
            should_exit=True,
            reason_code="TAKE_PROFIT",
            reason_ar="تحقق هدف جني الأرباح المحدد بنجاح",
            exit_price=round(max(close, position.take_profit), 2),
        )

    # 3. Trailing Stop check & update for trend/momentum positions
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

    # 4. Mean-Reversion Technical Exit
    if position.strategy == "mean_reversion":
        m_cfg = settings.strategies.meanrev
        if float(row["rsi_short"]) >= m_cfg.rsi_exit and close > position.entry_price:
            return ExitDecision(
                should_exit=True,
                reason_code="TECHNICAL_EXIT",
                reason_ar=f"إشارة خروج فنية (ارتداد RSI({m_cfg.rsi_len}) فوق {m_cfg.rsi_exit})",
                exit_price=round(close, 2),
            )
        if close >= float(row["sma_exit"]) and close > position.entry_price * 1.003:
            return ExitDecision(
                should_exit=True,
                reason_code="SMA_EXIT",
                reason_ar=f"عودة السعر للمتوسط السعري SMA({m_cfg.sma_exit}) مع تحقيق ربح",
                exit_price=round(close, 2),
            )

    # 5. Time Stop (Planned Exit Date reached)
    if today_ny >= position.planned_exit_date:
        return ExitDecision(
            should_exit=True,
            reason_code="TIME_STOP",
            reason_ar="وصول الصفقة إلى وقت الخروج المخطط لها (Time Stop)",
            exit_price=round(close, 2),
        )

    return ExitDecision(should_exit=False, updated_trailing_stop=updated_trail)
