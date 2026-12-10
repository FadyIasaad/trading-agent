"""Market data fetching (Yahoo Finance & Alpaca) and technical indicator computation."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd
import requests

from src.logger import get_logger

logger = get_logger(__name__)

YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
USER_AGENT = "Mozilla/5.0 (compatible; TradingAgent/2.0; +https://github.com/FadyIasaad/trading-agent)"


def fetch_yahoo_daily_bars(symbol: str, range_period: str = "1y", timeout: int = 15) -> pd.DataFrame:
    """Fetch daily OHLCV bars from Yahoo Finance chart API without extra dependencies."""
    url = YAHOO_CHART_URL.format(symbol=symbol)
    params = {"range": range_period, "interval": "1d", "includePrePost": "false"}
    headers = {"User-Agent": USER_AGENT}

    response = requests.get(url, params=params, headers=headers, timeout=timeout)
    response.raise_for_status()
    payload = response.json()

    chart = payload.get("chart", {})
    results = chart.get("result")
    if not results:
        raise ValueError(f"No Yahoo Finance data returned for {symbol}")

    result = results[0]
    timestamps = result.get("timestamp") or []
    quote = (result.get("indicators", {}).get("quote") or [{}])[0]

    if not timestamps or not quote:
        raise ValueError(f"Empty OHLCV payload for {symbol}")

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(timestamps, unit="s", utc=True),
            "open": quote.get("open", []),
            "high": quote.get("high", []),
            "low": quote.get("low", []),
            "close": quote.get("close", []),
            "volume": quote.get("volume", []),
        }
    )
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    df["volume"] = df["volume"].fillna(0.0).astype(float)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    return df


def fetch_alpaca_daily_bars(symbol: str, days: int = 365) -> pd.DataFrame:
    """Fetch daily OHLCV bars from Alpaca Data API if alpaca-py and credentials are available."""
    api_key = os.getenv("ALPACA_API_KEY", "").strip()
    secret_key = os.getenv("ALPACA_SECRET_KEY", "").strip()
    if not api_key or not secret_key:
        raise RuntimeError("Alpaca credentials not set for market data fetch.")

    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    client = StockHistoricalDataClient(api_key=api_key, secret_key=secret_key)
    start_dt = datetime.now(timezone.utc) - timedelta(days=days)
    req = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Day,
        start=start_dt,
    )
    bars = client.get_stock_bars(req).df
    if bars.empty:
        raise ValueError(f"No Alpaca bars returned for {symbol}")

    bars = bars.reset_index()
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(bars["timestamp"], utc=True),
            "open": bars["open"].astype(float),
            "high": bars["high"].astype(float),
            "low": bars["low"].astype(float),
            "close": bars["close"].astype(float),
            "volume": bars["volume"].astype(float),
        }
    )
    return df.sort_values("timestamp").reset_index(drop=True)


def fetch_market_data(
    symbol: str,
    broker: str = "local_paper",
) -> Optional[pd.DataFrame]:
    """Fetch daily OHLCV bars with automatic fallback to Yahoo Finance."""
    if broker == "alpaca" and os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_SECRET_KEY"):
        try:
            return fetch_alpaca_daily_bars(symbol)
        except Exception as exc:
            logger.warning("Alpaca data fetch failed for %s (%s); falling back to Yahoo.", symbol, exc)

    try:
        return fetch_yahoo_daily_bars(symbol)
    except Exception as exc:
        logger.error("Failed to fetch market data for %s: %s", symbol, exc)
        return None


def compute_rsi(series: pd.Series, length: int = 14) -> pd.Series:
    """Compute Wilder-smoothed RSI."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """Compute Average True Range (ATR)."""
    high_low = df["high"] - df["low"]
    high_prev_close = (df["high"] - df["close"].shift(1)).abs()
    low_prev_close = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_prev_close, low_prev_close], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()


def compute_adx(df: pd.DataFrame, length: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute ADX, +DI, and -DI."""
    up_move = df["high"].diff()
    down_move = -df["low"].diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr = compute_atr(df, length).replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(
        alpha=1.0 / length, min_periods=length, adjust=False
    ).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(
        alpha=1.0 / length, min_periods=length, adjust=False
    ).mean() / atr

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx = dx.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    return adx.fillna(0.0), plus_di.fillna(0.0), minus_di.fillna(0.0)


def compute_indicators(
    df: pd.DataFrame,
    ema_fast: int = 50,
    ema_slow: int = 200,
    donchian_len: int = 20,
    rsi_short_len: int = 2,
    sma_exit_len: int = 5,
    roc_len: int = 10,
) -> pd.DataFrame:
    """Enrich OHLCV DataFrame with multi-analysis technical indicators."""
    out = df.copy()
    close = out["close"]

    # Trend indicators
    out["ema_20"] = close.ewm(span=20, adjust=False).mean()
    out["ema_fast"] = close.ewm(span=ema_fast, adjust=False).mean()
    out["ema_slow"] = close.ewm(span=ema_slow, adjust=False).mean()
    out["sma_exit"] = close.rolling(sma_exit_len, min_periods=1).mean()
    out["sma_20"] = close.rolling(20, min_periods=1).mean()

    # Donchian breakout levels (shifted by 1 to avoid lookahead bias)
    out["donchian_high"] = out["high"].shift(1).rolling(donchian_len, min_periods=5).max()
    out["donchian_low"] = out["low"].shift(1).rolling(donchian_len, min_periods=5).min()

    # Momentum & Oscillator indicators
    out["rsi_short"] = compute_rsi(close, rsi_short_len)
    out["rsi_14"] = compute_rsi(close, 14)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    out["roc"] = close.pct_change(periods=roc_len).fillna(0.0) * 100.0

    # Volatility & Bollinger Bands
    out["atr"] = compute_atr(out, 14)
    out["atr_pct"] = (out["atr"] / close.replace(0.0, np.nan)).fillna(0.0) * 100.0
    bb_std = close.rolling(20, min_periods=5).std().fillna(0.0)
    out["bb_upper"] = out["sma_20"] + 2.0 * bb_std
    out["bb_lower"] = out["sma_20"] - 2.0 * bb_std

    # Regime strength (ADX)
    adx, plus_di, minus_di = compute_adx(out, 14)
    out["adx"] = adx
    out["plus_di"] = plus_di
    out["minus_di"] = minus_di

    # Volume analysis
    vol_avg = out["volume"].rolling(20, min_periods=5).mean().replace(0.0, np.nan)
    out["volume_ratio"] = (out["volume"] / vol_avg).fillna(1.0)

    return out
