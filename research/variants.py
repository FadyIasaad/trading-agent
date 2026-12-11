"""Pre-registered Strategy Variants (V0-V11) for the Forward Lab."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from src.config import Settings
from src.strategies import TradeSignal, evaluate_symbol_signals

NY_TZ = ZoneInfo("America/New_York")
CORE_ETFS = {"SPY", "QQQ", "IWM", "DIA", "XLE", "XLF", "XLK", "XLV", "XLI", "GLD"}
SWING_ETFS = {"SPY", "QQQ", "IWM", "DIA", "XLE", "XLF", "XLK", "XLV", "XLI", "GLD", "SLV", "TLT", "USO"}
ALL_VARIANTS = ("V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10", "V11")


def evaluate_variants_for_symbol(
    *,
    symbol: str,
    df: pd.DataFrame,
    settings: Settings,
    now_utc: datetime,
    daily_bias: str = "NEUTRAL",
    spy_above_ema50: bool = True,
    timeframe: str = "15m",
) -> list[tuple[str, TradeSignal]]:
    """Evaluate all applicable pre-registered variants (V0-V11) using identical live signal logic."""
    if df is None or len(df) < 55:
        return []

    neutral_weights = {"trend_following": 1.0, "mean_reversion": 1.0, "momentum_breakout": 1.0}
    base_signals = evaluate_symbol_signals(
        symbol=symbol,
        df=df,
        settings=settings,
        strategy_weights=neutral_weights,
        disabled_strategies=[],
        now_utc=now_utc,
        daily_bias=daily_bias,
        optimized_symbol_params=None,
    )
    if not base_signals:
        return []

    now_ny = now_utc.astimezone(NY_TZ)
    mins_from_open = (now_ny.hour * 60 + now_ny.minute) - (9 * 60 + 30)
    in_mid_session = 30 <= mins_from_open <= 360

    out: list[tuple[str, TradeSignal]] = []
    sig = base_signals[0]

    if timeframe == "15m":
        out.append(("V0", sig))
        if not (sig.strategy == "mean_reversion" and sig.regime == "TRENDING_DOWN"):
            out.append(("V1", sig))
        if spy_above_ema50:
            out.append(("V2", sig))
        if in_mid_session:
            out.append(("V3", sig))
        out.append(("V4", sig))
        if len(sig.reasons_ar) >= 3:
            out.append(("V5", sig))
        for s in base_signals:
            if s.strategy == "trend_following":
                out.append(("V6", s))
                break
        for s in base_signals:
            if s.strategy == "mean_reversion" and daily_bias == "BULLISH":
                out.append(("V7", s))
                break
        if symbol in CORE_ETFS:
            out.append(("V8", sig))
    elif timeframe == "1h":
        out.append(("V9", sig))
    elif timeframe == "1D" and symbol in SWING_ETFS:
        for s in base_signals:
            if s.strategy == "trend_following":
                out.append(("V10", s))
                break
        # V11: RSI(2) Mean Reversion above SMA(200)
        if len(df) >= 200:
            sma200 = float(df["close"].rolling(200).mean().iloc[-1])
            close = float(df["close"].iloc[-1])
            if close > sma200:
                for s in base_signals:
                    if s.strategy == "mean_reversion":
                        out.append(("V11", s))
                        break

    return out
