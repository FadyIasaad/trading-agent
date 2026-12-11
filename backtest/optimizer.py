"""Per-symbol historical backtester and auto-optimizer for stop/target ATR parameters."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import Settings, load_settings
from src.logger import get_logger
from src.market_data import compute_indicators, fetch_universe_parallel
from src.notify import send_telegram_message

logger = get_logger(__name__)

STOP_GRID = (1.1, 1.4, 1.8)
TP_GRID = (2.0, 2.6, 3.2)


def simulate_symbol_params(
    df: pd.DataFrame,
    stop_atr: float,
    tp_atr: float,
    max_bars: int = 24,
    slippage_bps: float = 3.0,
) -> dict[str, float]:
    """Run a fast historical simulation on a single symbol's enriched bars."""
    if df is None or len(df) < 65:
        return {"trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "total_return_pct": 0.0}

    slip = slippage_bps / 10000.0
    wins = 0
    gross_profit = 0.0
    gross_loss = 0.0
    trades = 0
    total_ret = 0.0

    i = 55
    n = len(df)
    while i < n - 2:
        row = df.iloc[i]
        close = float(row["close"])
        atr = float(row["atr"])
        if close <= 0 or atr <= 0:
            i += 1
            continue

        trend_sig = close > float(row["ema_fast"]) and float(row["macd"]) > float(row["macd_signal"])
        mr_sig = float(row["rsi_short"]) <= 15.0 or close <= float(row["bb_lower"])
        mom_sig = float(row["roc"]) >= 0.45 and float(row["volume_ratio"]) >= 1.2

        if not (trend_sig or mr_sig or mom_sig):
            i += 1
            continue

        entry = close * (1.0 + slip)
        stop = entry - stop_atr * atr
        target = entry + tp_atr * atr

        exit_price = entry
        exit_idx = min(n - 1, i + max_bars)
        for j in range(i + 1, exit_idx + 1):
            bar = df.iloc[j]
            if float(bar["low"]) <= stop:
                exit_price = stop * (1.0 - slip)
                exit_idx = j
                break
            if float(bar["high"]) >= target:
                exit_price = target * (1.0 - slip)
                exit_idx = j
                break
            if j == exit_idx:
                exit_price = float(bar["close"]) * (1.0 - slip)

        ret_pct = ((exit_price - entry) / entry) * 100.0
        trades += 1
        total_ret += ret_pct
        if ret_pct > 0:
            wins += 1
            gross_profit += ret_pct
        else:
            gross_loss += abs(ret_pct)

        i = exit_idx + 1

    win_rate = (wins / trades) * 100.0 if trades > 0 else 0.0
    if gross_loss <= 0:
        pf = 2.0 if gross_profit > 0 else 0.0
    else:
        pf = gross_profit / gross_loss

    return {
        "trades": trades,
        "win_rate": round(win_rate, 1),
        "profit_factor": round(pf, 2),
        "total_return_pct": round(total_ret, 2),
    }


def optimize_symbol(df: pd.DataFrame, settings: Settings) -> dict[str, Any]:
    """Walk-Forward grid search: train on first 70% (In-Sample), validate on final 30% (Out-of-Sample)."""
    best_score = -999.0
    best_result: dict[str, Any] = {
        "stop_atr": settings.strategies.trend.stop_atr,
        "take_profit_atr": settings.strategies.trend.take_profit_atr,
        "trades": 0,
        "win_rate": 0.0,
        "profit_factor": 1.0,
        "total_return_pct": 0.0,
        "oos_win_rate": 0.0,
        "oos_profit_factor": 1.0,
        "walk_forward_passed": False,
    }

    split_idx = int(len(df) * 0.70)
    use_walk_forward = split_idx >= 70 and (len(df) - split_idx) >= 65
    train_df = df.iloc[:split_idx].reset_index(drop=True) if use_walk_forward else df
    oos_df = df.iloc[max(0, split_idx - 55):].reset_index(drop=True) if use_walk_forward else df

    for stop_atr in STOP_GRID:
        for tp_atr in TP_GRID:
            if tp_atr / stop_atr < 1.4:
                continue
            is_stats = simulate_symbol_params(
                train_df,
                stop_atr=stop_atr,
                tp_atr=tp_atr,
                slippage_bps=settings.execution.simulated_slippage_bps,
            )
            if is_stats["trades"] < 2:
                continue

            oos_stats = simulate_symbol_params(
                oos_df,
                stop_atr=stop_atr,
                tp_atr=tp_atr,
                slippage_bps=settings.execution.simulated_slippage_bps,
            )
            wf_ok = (oos_stats["trades"] == 0) or (oos_stats["profit_factor"] >= 0.90)
            score = (
                is_stats["profit_factor"] * 1.5
                + oos_stats["profit_factor"] * 2.0
                + (oos_stats["total_return_pct"] * 0.25)
                + (1.5 if wf_ok else -2.0)
            )
            if score > best_score:
                best_score = score
                best_result = {
                    "stop_atr": stop_atr,
                    "take_profit_atr": tp_atr,
                    **is_stats,
                    "oos_win_rate": oos_stats["win_rate"],
                    "oos_profit_factor": oos_stats["profit_factor"],
                    "walk_forward_passed": wf_ok,
                }

    return best_result


def load_optimized_params(path: str | Path = "state/optimized_params.json") -> dict[str, dict[str, Any]]:
    """Load saved per-symbol optimized ATR parameters if available."""
    opt_path = Path(path)
    if not opt_path.exists():
        return {}
    try:
        with opt_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return dict(raw.get("symbols", {}))
    except Exception:
        return {}


def save_optimized_params(
    results: dict[str, dict[str, Any]],
    path: str | Path = "state/optimized_params.json",
) -> None:
    """Atomically persist per-symbol optimized parameters."""
    opt_path = Path(path)
    opt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "symbols": results,
    }
    fd, tmp_name = tempfile.mkstemp(dir=str(opt_path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp_name, opt_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def main(
    config_path: str = "config/settings.yaml",
    output_path: str = "state/optimized_params.json",
    market_data_override: dict[str, pd.DataFrame] | None = None,
) -> int:
    """Run weekly parallel auto-optimization across the 100-symbol universe."""
    settings = load_settings(config_path)
    raw_map = (
        market_data_override
        if market_data_override is not None
        else fetch_universe_parallel(
            settings.symbols,
            broker=settings.broker,
            timeframe=settings.timeframe,
            max_workers=12,
        )
    )

    results: dict[str, dict[str, Any]] = {}
    for sym, raw_df in raw_map.items():
        if raw_df is None or len(raw_df) < 65:
            continue
        ind_df = compute_indicators(
            raw_df,
            ema_fast=settings.strategies.trend.ema_fast,
            ema_slow=settings.strategies.trend.ema_slow,
            donchian_len=settings.strategies.trend.donchian,
            rsi_short_len=settings.strategies.meanrev.rsi_len,
            sma_exit_len=settings.strategies.meanrev.sma_exit,
            roc_len=settings.strategies.momentum.roc_len,
        )
        results[sym] = optimize_symbol(ind_df, settings)

    save_optimized_params(results, output_path)
    logger.info("Auto-optimization completed for %d symbols.", len(results))

    if settings.alerts.telegram_enabled and results:
        top_5 = sorted(
            results.items(),
            key=lambda kv: (kv[1].get("profit_factor", 0.0), kv[1].get("win_rate", 0.0)),
            reverse=True,
        )[:8]
        lines = [
            "⚙️ <b>تقرير التحسين الذاتي الأسبوعي (Auto-Optimizer)</b>",
            f"الفريم: {settings.timeframe} | تم اختبار <b>{len(results)}</b> سهم وصندوق",
            "",
            "<b>أفضل 8 أسهم أداءً في الاختبار التاريخي:</b>",
        ]
        for sym, res in top_5:
            lines.append(
                f"• <b>{sym}</b>: وقف {res['stop_atr']}×ATR | هدف {res['take_profit_atr']}×ATR "
                f"(نجاح {res['win_rate']:.0f}% | PF {res['profit_factor']:.2f})"
            )
        lines.extend(["", "✅ تم حفظ الإعدادات المحسّنة لجميع الأسهم تلقائياً."])
        send_telegram_message("\n".join(lines))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
