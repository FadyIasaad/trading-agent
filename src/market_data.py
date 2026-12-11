"""Market data fetching (Parallel 100-symbol scanner, Intraday 15m/1h, Daily MTF, Macro VIX)."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from src.logger import get_logger

logger = get_logger(__name__)

YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
USER_AGENT = "Mozilla/5.0 (compatible; TradingAgent/4.0; +https://github.com/FadyIasaad/trading-agent)"

NY_TZ = ZoneInfo("America/New_York")
TIMEFRAME_MINUTES = {"15m": 15, "1h": 60, "1D": 1440}


def is_us_market_open(
    now_utc: datetime,
    min_minutes_after_open: int = 5,
    max_minutes_after_open: int = 390,
) -> tuple[bool, str]:
    """Return (is_open, reason_ar) checking regular US market hours (09:30-16:00 ET, Mon-Fri)."""
    now_ny = now_utc.astimezone(NY_TZ)
    if now_ny.weekday() >= 5:
        return False, "السوق الأمريكي مغلق (عطلة نهاية الأسبوع)."

    market_open = now_ny.replace(hour=9, minute=30, second=0, microsecond=0)
    earliest = market_open + timedelta(minutes=min_minutes_after_open)
    latest = market_open + timedelta(minutes=max_minutes_after_open)

    if now_ny < earliest:
        return False, f"السوق لم يفتح بعد أو في الدقائق الأولى ({now_ny.strftime('%H:%M %Z')})."
    if now_ny > latest:
        return False, f"انتهت ساعات التداول الرسمية ({now_ny.strftime('%H:%M %Z')})."
    return True, ""


def filter_closed_bars(
    df: pd.DataFrame,
    timeframe: str,
    now_utc: datetime,
) -> pd.DataFrame:
    """Keep only fully closed candles (prevents intraday repainting on forming bar)."""
    if df is None or df.empty or timeframe == "1D":
        return df
    bar_mins = TIMEFRAME_MINUTES.get(timeframe, 15)
    cutoff = now_utc - timedelta(minutes=bar_mins)
    closed = df[df["timestamp"] <= cutoff].reset_index(drop=True)
    return closed if len(closed) >= 30 else df


def is_data_fresh(
    df: pd.DataFrame,
    timeframe: str,
    now_utc: datetime,
    max_age_minutes: int = 40,
) -> bool:
    """Return True if the latest bar is within acceptable freshness window."""
    if df is None or df.empty:
        return False
    if timeframe == "1D":
        return True
    last_ts = df["timestamp"].iloc[-1].to_pydatetime()
    if last_ts.tzinfo is None:
        last_ts = last_ts.replace(tzinfo=timezone.utc)
    age_mins = (now_utc - last_ts).total_seconds() / 60.0
    return age_mins <= max_age_minutes


TIMEFRAME_TO_YAHOO = {
    "15m": ("15m", "1mo"),
    "1h": ("60m", "3mo"),
    "1D": ("1d", "1y"),
}


def fetch_yahoo_bars(
    symbol: str,
    timeframe: str = "15m",
    timeout: int = 12,
) -> pd.DataFrame:
    """Fetch OHLCV bars (15m, 1h, or 1D) from Yahoo Finance chart API."""
    interval, range_period = TIMEFRAME_TO_YAHOO.get(timeframe, ("15m", "1mo"))
    url = YAHOO_CHART_URL.format(symbol=symbol)
    params = {"range": range_period, "interval": interval, "includePrePost": "false"}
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


def fetch_alpaca_bars(symbol: str, timeframe: str = "15m") -> pd.DataFrame:
    """Fetch OHLCV bars from Alpaca Data API if alpaca-py and credentials are available."""
    api_key = os.getenv("ALPACA_API_KEY", "").strip()
    secret_key = os.getenv("ALPACA_SECRET_KEY", "").strip()
    if not api_key or not secret_key:
        raise RuntimeError("Alpaca credentials not set for market data fetch.")

    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    tf_map = {
        "15m": (TimeFrame(15, TimeFrameUnit.Minute), 25),
        "1h": (TimeFrame.Hour, 60),
        "1D": (TimeFrame.Day, 365),
    }
    alpaca_tf, lookback_days = tf_map.get(timeframe, (TimeFrame(15, TimeFrameUnit.Minute), 25))
    client = StockHistoricalDataClient(api_key=api_key, secret_key=secret_key)
    start_dt = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    req = StockBarsRequest(symbol_or_symbols=symbol, timeframe=alpaca_tf, start=start_dt)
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
    timeframe: str = "15m",
) -> Optional[pd.DataFrame]:
    """Fetch OHLCV bars for the configured timeframe with automatic fallback to Yahoo Finance."""
    if broker == "alpaca" and os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_SECRET_KEY"):
        try:
            return fetch_alpaca_bars(symbol, timeframe=timeframe)
        except Exception as exc:
            logger.warning("Alpaca data fetch failed for %s (%s); falling back to Yahoo.", symbol, exc)

    try:
        return fetch_yahoo_bars(symbol, timeframe=timeframe)
    except Exception as exc:
        logger.warning("Failed to fetch market data for %s (%s): %s", symbol, timeframe, exc)
        return None


def fetch_universe_parallel(
    symbols: list[str],
    broker: str = "local_paper",
    timeframe: str = "15m",
    max_workers: int = 12,
) -> dict[str, pd.DataFrame]:
    """Fetch OHLCV bars for up to 100+ symbols concurrently in seconds."""
    results: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {
            pool.submit(fetch_market_data, sym, broker, timeframe): sym
            for sym in symbols
        }
        for future in as_completed(future_map):
            sym = future_map[future]
            try:
                df = future.result()
                if df is not None and len(df) >= 30:
                    results[sym] = df
            except Exception as exc:
                logger.warning("Parallel fetch error for %s: %s", sym, exc)
    return results


def fetch_macro_vix() -> Optional[float]:
    """Fetch latest CBOE Volatility Index (^VIX) level for Macro Risk Agent."""
    try:
        df = fetch_yahoo_bars("^VIX", timeframe="1D", timeout=10)
        if df is not None and not df.empty:
            return round(float(df.iloc[-1]["close"]), 2)
    except Exception as exc:
        logger.warning("Could not fetch ^VIX macro level: %s", exc)
    return None


def is_near_earnings(
    symbol: str,
    blackout_days: int = 2,
    timeout: int = 8,
) -> tuple[bool, str]:
    """Check Yahoo Finance calendarEvents to block entries near earnings announcements."""
    if blackout_days <= 0:
        return False, ""
    url = f"https://query1.finance.yahoo.com/v10/finance/quoteSummary/{symbol}"
    params = {"modules": "calendarEvents"}
    headers = {"User-Agent": USER_AGENT}
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            return False, ""
        data = resp.json()
        results = (data.get("quoteSummary") or {}).get("result") or []
        if not results:
            return False, ""
        earnings = (results[0].get("calendarEvents") or {}).get("earnings") or {}
        earnings_dates = earnings.get("earningsDate") or []
        now_utc = datetime.now(timezone.utc)
        for item in earnings_dates:
            raw_ts = item.get("raw")
            if raw_ts is None:
                continue
            earn_dt = datetime.fromtimestamp(float(raw_ts), tz=timezone.utc)
            delta_days = abs((earn_dt.date() - now_utc.date()).days)
            if delta_days <= blackout_days:
                return True, earn_dt.strftime("%Y-%m-%d")
    except Exception as exc:
        logger.debug("Earnings calendar check skipped for %s: %s", symbol, exc)
    return False, ""


def fetch_daily_trend_bias(symbol: str, broker: str = "local_paper") -> str:
    """Return higher-timeframe daily bias ('BULLISH', 'BEARISH', or 'NEUTRAL') for MTF confluence."""
    try:
        df = fetch_market_data(symbol, broker=broker, timeframe="1D")
        if df is None or len(df) < 50:
            return "NEUTRAL"
        close = float(df["close"].iloc[-1])
        ema20 = float(df["close"].ewm(span=20, adjust=False).mean().iloc[-1])
        ema50 = float(df["close"].ewm(span=50, adjust=False).mean().iloc[-1])
        if close > ema20 and ema20 >= ema50 * 0.995:
            return "BULLISH"
        if close < ema20 and ema20 < ema50:
            return "BEARISH"
        return "NEUTRAL"
    except Exception:
        return "NEUTRAL"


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
    ema_fast: int = 20,
    ema_slow: int = 50,
    donchian_len: int = 15,
    rsi_short_len: int = 2,
    sma_exit_len: int = 5,
    roc_len: int = 8,
) -> pd.DataFrame:
    """Enrich OHLCV DataFrame with multi-analysis technical indicators."""
    out = df.copy()
    close = out["close"]

    out["ema_20"] = close.ewm(span=20, adjust=False).mean()
    out["ema_fast"] = close.ewm(span=ema_fast, adjust=False).mean()
    out["ema_slow"] = close.ewm(span=ema_slow, adjust=False).mean()
    out["sma_exit"] = close.rolling(sma_exit_len, min_periods=1).mean()
    out["sma_20"] = close.rolling(20, min_periods=1).mean()

    out["donchian_high"] = out["high"].shift(1).rolling(donchian_len, min_periods=5).max()
    out["donchian_low"] = out["low"].shift(1).rolling(donchian_len, min_periods=5).min()

    out["rsi_short"] = compute_rsi(close, rsi_short_len)
    out["rsi_14"] = compute_rsi(close, 14)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    out["roc"] = close.pct_change(periods=roc_len).fillna(0.0) * 100.0

    out["atr"] = compute_atr(out, 14)
    out["atr_pct"] = (out["atr"] / close.replace(0.0, np.nan)).fillna(0.0) * 100.0
    bb_std = close.rolling(20, min_periods=5).std().fillna(0.0)
    out["bb_upper"] = out["sma_20"] + 2.0 * bb_std
    out["bb_lower"] = out["sma_20"] - 2.0 * bb_std

    adx, plus_di, minus_di = compute_adx(out, 14)
    out["adx"] = adx
    out["plus_di"] = plus_di
    out["minus_di"] = minus_di

    vol_avg = out["volume"].rolling(20, min_periods=5).mean().replace(0.0, np.nan)
    out["volume_ratio"] = (out["volume"] / vol_avg).fillna(1.0)

    # Session-aware intraday VWAP (resets each NY trading day)
    typical_price = (out["high"] + out["low"] + close) / 3.0
    if "timestamp" in out.columns and pd.api.types.is_datetime64_any_dtype(out["timestamp"]):
        ny_dates = out["timestamp"].dt.tz_convert(NY_TZ).dt.date
        tp_vol = (typical_price * out["volume"]).groupby(ny_dates).cumsum()
        cum_vol = out["volume"].groupby(ny_dates).cumsum().replace(0.0, np.nan)
    else:
        tp_vol = (typical_price * out["volume"]).cumsum()
        cum_vol = out["volume"].cumsum().replace(0.0, np.nan)
    out["vwap"] = (tp_vol / cum_vol).fillna(close)
    out["vwap_diff_pct"] = ((close - out["vwap"]) / out["vwap"].replace(0.0, np.nan)).fillna(0.0) * 100.0

    return out
