"""Forward Lab Outcome Resolver (Triple Barrier with SL-first tie-break) & Daily Bar Archiver."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_settings
from src.logger import get_logger
from src.market_data import fetch_universe_parallel

logger = get_logger(__name__)

OUTCOMES_COLUMNS = [
    "signal_id",
    "entry_ts",
    "entry_px",
    "exit_ts",
    "exit_px",
    "exit_reason",
    "R_net",
    "mae_R",
    "mfe_R",
    "bars_held",
    "spy_return_same_window",
    "is_twin",
    "twin_of",
]


def resolve_triple_barrier(
    *,
    signal_row: dict[str, Any],
    bars_df: pd.DataFrame,
    spy_df: pd.DataFrame | None = None,
) -> dict[str, Any] | None:
    """
    Evaluate a signal against closed bars using Triple Barrier:
      - Entry at NEXT bar open (after optional twin offset)
      - Stop-Loss checked BEFORE Take-Profit if both are touched in the same bar
      - Gap-aware fills and liquidity cost deduction
    """
    if bars_df is None or bars_df.empty:
        return None

    sig_ts = datetime.fromisoformat(signal_row["ts_bar_close"])
    if sig_ts.tzinfo is None:
        sig_ts = sig_ts.replace(tzinfo=timezone.utc)

    is_twin = str(signal_row.get("is_twin", "false")).lower() == "true"
    offset_mins = 0
    if is_twin:
        try:
            feats = json.loads(signal_row.get("features_json") or "{}")
            offset_mins = int(feats.get("twin_offset_mins", 0))
        except Exception:
            offset_mins = 0

    entry_cutoff = sig_ts + timedelta(minutes=offset_mins)
    future = bars_df[bars_df["timestamp"] > entry_cutoff].reset_index(drop=True)
    if future.empty:
        return None

    entry_bar = future.iloc[0]
    entry_ts = entry_bar["timestamp"].to_pydatetime()
    if entry_ts.tzinfo is None:
        entry_ts = entry_ts.replace(tzinfo=timezone.utc)
    entry_px = float(entry_bar["open"])
    if entry_px <= 0:
        return None

    ref_entry = float(signal_row["entry_ref"])
    ref_stop = float(signal_row["stop"])
    ref_target = float(signal_row["target"])
    stop_pct = max(0.002, (ref_entry - ref_stop) / max(0.01, ref_entry))
    target_pct = max(0.003, (ref_target - ref_entry) / max(0.01, ref_entry))

    stop_px = entry_px * (1.0 - stop_pct)
    target_px = entry_px * (1.0 + target_pct)
    risk_per_share = max(0.01, entry_px - stop_px)

    hold_hours = int(float(signal_row.get("max_hold_hours") or 4))
    deadline = entry_ts + timedelta(hours=hold_hours)
    cost_bps = float(signal_row.get("cost_bps_assumed") or 3.0)
    round_trip_cost = entry_px * (2.0 * cost_bps / 10000.0)

    exit_reason = ""
    exit_px = entry_px
    exit_ts = entry_ts
    max_high = entry_px
    min_low = entry_px
    bars_held = 0

    for idx in range(len(future)):
        bar = future.iloc[idx]
        bars_held += 1
        b_open = float(bar["open"])
        b_high = float(bar["high"])
        b_low = float(bar["low"])
        b_close = float(bar["close"])
        b_ts = bar["timestamp"].to_pydatetime()
        if b_ts.tzinfo is None:
            b_ts = b_ts.replace(tzinfo=timezone.utc)

        max_high = max(max_high, b_high)
        min_low = min(min_low, b_low)

        # Conservative tie-break: check Stop-Loss BEFORE Take-Profit in the same bar
        if b_low <= stop_px:
            exit_reason = "SL"
            exit_px = min(stop_px, b_open) if b_open <= stop_px else stop_px
            exit_ts = b_ts
            break
        if b_high >= target_px:
            exit_reason = "TP"
            exit_px = max(target_px, b_open) if b_open >= target_px else target_px
            exit_ts = b_ts
            break
        if b_ts >= deadline:
            exit_reason = "TIME"
            exit_px = b_close
            exit_ts = b_ts
            break

    if not exit_reason:
        return None

    r_net = round(((exit_px - entry_px) - round_trip_cost) / risk_per_share, 3)
    mae_r = round((entry_px - min_low) / risk_per_share, 3)
    mfe_r = round((max_high - entry_px) / risk_per_share, 3)

    spy_ret = 0.0
    if spy_df is not None and not spy_df.empty:
        s_win = spy_df[(spy_df["timestamp"] >= entry_ts) & (spy_df["timestamp"] <= exit_ts)]
        if len(s_win) >= 1:
            s0 = float(s_win.iloc[0]["open"])
            s1 = float(s_win.iloc[-1]["close"])
            if s0 > 0:
                spy_ret = round(((s1 - s0) / s0) * 100.0, 3)

    return {
        "signal_id": signal_row["signal_id"],
        "entry_ts": entry_ts.isoformat(),
        "entry_px": round(entry_px, 2),
        "exit_ts": exit_ts.isoformat(),
        "exit_px": round(exit_px, 2),
        "exit_reason": exit_reason,
        "R_net": r_net,
        "mae_R": mae_r,
        "mfe_R": mfe_r,
        "bars_held": bars_held,
        "spy_return_same_window": spy_ret,
        "is_twin": str(is_twin).lower(),
        "twin_of": signal_row.get("twin_of", ""),
    }


def archive_bars_monthly(
    raw_map: dict[str, pd.DataFrame],
    archive_dir: str | Path = "research/data/bars",
) -> Path | None:
    """Append closed bars into compressed monthly CSV.GZ files (Data Flywheel B4)."""
    if not raw_map:
        return None
    now_ym = datetime.now(timezone.utc).strftime("%Y-%m")
    out_dir = Path(archive_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"bars_{now_ym}.csv.gz"

    frames = []
    for sym, df in raw_map.items():
        if df is None or df.empty:
            continue
        sub = df.tail(30).copy()
        sub["symbol"] = sym
        frames.append(sub[["symbol", "timestamp", "open", "high", "low", "close", "volume"]])

    if not frames:
        return None

    combined = pd.concat(frames, ignore_index=True)
    if out_file.exists():
        existing = pd.read_csv(out_file, compression="gzip")
        combined["timestamp"] = combined["timestamp"].astype(str)
        existing["timestamp"] = existing["timestamp"].astype(str)
        combined = pd.concat([existing, combined], ignore_index=True)
        combined = combined.drop_duplicates(subset=["symbol", "timestamp"], keep="last")

    combined.to_csv(out_file, index=False, compression="gzip")
    return out_file


def main(
    config_path: str = "config/settings.yaml",
    signals_path: str = "research/data/signals.csv",
    outcomes_path: str = "research/data/outcomes.csv",
) -> int:
    """Nightly job: resolve pending signals + twins and archive daily closed bars."""
    settings = load_settings(config_path)
    raw_map = fetch_universe_parallel(settings.symbols, broker=settings.broker, timeframe=settings.timeframe)
    archive_bars_monthly(raw_map)

    sig_file = Path(signals_path)
    out_file = Path(outcomes_path)
    if not sig_file.exists():
        logger.info("No signals.csv found yet; nightly archive complete.")
        return 0

    existing_outcomes: set[str] = set()
    if out_file.exists():
        with out_file.open("r", encoding="utf-8", newline="") as h:
            existing_outcomes = {r["signal_id"] for r in csv.DictReader(h) if r.get("signal_id")}

    with sig_file.open("r", encoding="utf-8", newline="") as h:
        signals = list(csv.DictReader(h))

    spy_df = raw_map.get("SPY")
    new_outcomes: list[dict[str, Any]] = []
    for row in signals:
        if row["signal_id"] in existing_outcomes:
            continue
        sym_df = raw_map.get(row["symbol"])
        res = resolve_triple_barrier(signal_row=row, bars_df=sym_df, spy_df=spy_df)
        if res:
            new_outcomes.append(res)

    if new_outcomes:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        write_header = not out_file.exists() or out_file.stat().st_size == 0
        with out_file.open("a", encoding="utf-8", newline="") as h:
            writer = csv.DictWriter(h, fieldnames=OUTCOMES_COLUMNS)
            if write_header:
                writer.writeheader()
            for r in new_outcomes:
                writer.writerow(r)
        logger.info("Nightly resolver recorded %d new outcomes.", len(new_outcomes))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
