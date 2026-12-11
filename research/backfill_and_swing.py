"""One-time 60d 15m backfill + 10-Year Daily (1D) & 2-Year Hourly (1h) Dual-Speed ETF Backtest."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from research.outcomes import archive_bars_monthly, resolve_triple_barrier
from research.shadow import estimate_cost_bps
from research.variants import SWING_ETFS, evaluate_variants_for_symbol
from src.config import Settings, load_settings
from src.logger import get_logger
from src.market_data import compute_indicators, fetch_universe_parallel, fetch_yahoo_bars
from src.notify import send_telegram_message

logger = get_logger(__name__)


def _fetch_long_yahoo(symbol: str, interval: str, range_period: str) -> pd.DataFrame | None:
    """Fetch extended historical bars (e.g. 10y 1d or 2y 60m) from Yahoo Finance."""
    import requests

    from src.market_data import USER_AGENT, YAHOO_CHART_URL

    try:
        resp = requests.get(
            YAHOO_CHART_URL.format(symbol=symbol),
            params={"range": range_period, "interval": interval, "includePrePost": "false"},
            headers={"User-Agent": USER_AGENT},
            timeout=15,
        )
        resp.raise_for_status()
        results = (resp.json().get("chart") or {}).get("result") or []
        if not results:
            return None
        res = results[0]
        ts = res.get("timestamp") or []
        q = (res.get("indicators") or {}).get("quote", [{}])[0]
        if not ts or not q:
            return None
        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(ts, unit="s", utc=True),
                "open": q.get("open", []),
                "high": q.get("high", []),
                "low": q.get("low", []),
                "close": q.get("close", []),
                "volume": q.get("volume", []),
            }
        ).dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
        df["volume"] = df["volume"].fillna(0.0).astype(float)
        for col in ("open", "high", "low", "close"):
            df[col] = df[col].astype(float)
        return df
    except Exception as exc:
        logger.warning("Extended fetch failed for %s (%s %s): %s", symbol, interval, range_period, exc)
        return None


def backtest_swing_etf(
    symbol: str,
    df: pd.DataFrame,
    spy_df: pd.DataFrame | None,
    settings: Settings,
    timeframe: str,
) -> list[dict[str, Any]]:
    """Run honest walk-forward bar-by-bar simulation using exact live signal logic."""
    if df is None or len(df) < 210:
        return []

    ind_df = compute_indicators(df)
    outcomes: list[dict[str, Any]] = []
    start_idx = 200 if timeframe == "1D" else 60
    cost_bps = estimate_cost_bps(symbol)

    i = start_idx
    while i < len(ind_df) - 3:
        window = ind_df.iloc[: i + 1]
        bar_ts = window.iloc[-1]["timestamp"].to_pydatetime()
        if bar_ts.tzinfo is None:
            bar_ts = bar_ts.replace(tzinfo=timezone.utc)

        variants = evaluate_variants_for_symbol(
            symbol=symbol,
            df=window,
            settings=settings,
            now_utc=bar_ts,
            timeframe=timeframe,
        )
        if not variants:
            i += 1
            continue

        var_id, sig = variants[0]
        hold_hours = 24 * 10 if timeframe == "1D" else 24
        sig_row = {
            "signal_id": f"{symbol}-{var_id}-{i}",
            "ts_bar_close": bar_ts.isoformat(),
            "entry_ref": sig.entry_price,
            "stop": sig.stop_loss,
            "target": sig.take_profit,
            "max_hold_hours": hold_hours,
            "cost_bps_assumed": cost_bps,
            "is_twin": "false",
            "twin_of": "",
        }
        res = resolve_triple_barrier(signal_row=sig_row, bars_df=ind_df, spy_df=spy_df)
        if res:
            res["variant"] = var_id
            res["symbol"] = symbol
            res["timeframe"] = timeframe
            outcomes.append(res)
            i += max(1, int(res["bars_held"]))
        else:
            i += 1
    return outcomes


def run_backfill_and_swing_research(
    config_path: str = "config/settings.yaml",
    report_path: str = "research/reports/swing_historical_report.md",
) -> Path:
    """Backfill 15m bars (Data Flywheel) and run 10y 1D + 2y 1h ETF historical backtests."""
    settings = load_settings(config_path)

    # 1. Backfill 15m bars for the 95-symbol universe
    raw_15m = fetch_universe_parallel(settings.symbols, broker=settings.broker, timeframe="15m", max_workers=12)
    archive_bars_monthly(raw_15m)

    # 2. 10-year 1D & 2-year 1h ETF backtest
    etfs = sorted(SWING_ETFS)
    spy_1d = _fetch_long_yahoo("SPY", "1d", "10y")
    spy_1h = _fetch_long_yahoo("SPY", "60m", "2y")

    all_rows: list[dict[str, Any]] = []
    for sym in etfs:
        df_1d = spy_1d if sym == "SPY" else _fetch_long_yahoo(sym, "1d", "10y")
        if df_1d is not None:
            all_rows.extend(backtest_swing_etf(sym, df_1d, spy_1d, settings, timeframe="1D"))

        df_1h = spy_1h if sym == "SPY" else _fetch_long_yahoo(sym, "60m", "2y")
        if df_1h is not None:
            all_rows.extend(backtest_swing_etf(sym, df_1h, spy_1h, settings, timeframe="1h"))

    # Summarize by variant
    summary: dict[str, list[dict[str, Any]]] = {}
    for r in all_rows:
        summary.setdefault(r["variant"], []).append(r)

    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# Dual-Speed Historical ETF Backtest Report ({now_str})",
        "",
        f"- **15m Universe Backfilled:** {len(raw_15m)} symbols archived to `research/data/bars/`.",
        "- **ETF Scope:** 10-Year Daily (`V10`, `V11`) & 2-Year Hourly (`V9`) with Triple-Barrier SL-first fills.",
        "",
        "| Variant | Trades | Win Rate | Mean R | Profit Factor | Avg SPY Window% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for var_id in sorted(summary.keys()):
        rows = summary[var_id]
        n = len(rows)
        wins = [r["R_net"] for r in rows if r["R_net"] > 0]
        losses = [abs(r["R_net"]) for r in rows if r["R_net"] <= 0]
        win_rate = round(100.0 * len(wins) / n, 1) if n else 0.0
        mean_r = round(sum(r["R_net"] for r in rows) / n, 3) if n else 0.0
        pf = round(sum(wins) / sum(losses), 2) if sum(losses) > 0 else (2.0 if wins else 0.0)
        avg_spy = round(sum(r["spy_return_same_window"] for r in rows) / n, 2) if n else 0.0
        lines.append(f"| {var_id} | {n} | {win_rate:.1f}% | {mean_r:+.3f}R | {pf:.2f} | {avg_spy:+.2f}% |")

    if not summary:
        lines.append("| (no trades) | 0 | 0.0% | +0.000R | 0.00 | +0.00% |")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if settings.alerts.telegram_enabled:
        send_telegram_message(
            f"📚 <b>تقرير الاختبار التاريخي متعدد السنوات (10Y Daily + 2Y 1h)</b>\n"
            f"تمت أرشفة بيانات <b>{len(raw_15m)}</b> سهماً وفحص <b>{len(all_rows)}</b> صفقة تاريخية.\n"
            f"التفاصيل محفوظة في <code>{report_path}</code>."
        )
    return out


def main() -> int:
    _ = fetch_yahoo_bars  # keep module reference explicit
    run_backfill_and_swing_research()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
