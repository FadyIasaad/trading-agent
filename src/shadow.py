"""Stage C Shadow Trading logger: records every signal (taken & vetoed) and resolves virtual outcomes."""

from __future__ import annotations

import csv
import json
import os
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.logger import get_logger

logger = get_logger(__name__)

SHADOW_COLUMNS = [
    "signal_id",
    "timestamp",
    "symbol",
    "strategy",
    "regime",
    "session_hour_ny",
    "features_json",
    "decision",
    "committee_votes_json",
    "confidence",
    "planned_entry",
    "planned_stop",
    "planned_target",
    "max_hold_hours",
    "outcome_label",
    "outcome_R",
    "bars_to_outcome",
    "mae",
    "mfe",
]


def log_shadow_signal(
    *,
    timestamp_utc: datetime,
    session_hour_ny: int,
    symbol: str,
    strategy: str,
    regime: str,
    features: dict[str, Any],
    decision: str,
    committee_votes: list[dict[str, Any]] | None,
    confidence: float,
    planned_entry: float,
    planned_stop: float,
    planned_target: float,
    max_hold_hours: int,
    shadow_path: str | Path = "state/shadow_signals.csv",
) -> str:
    """Append a taken or vetoed signal to state/shadow_signals.csv for Stage C learning."""
    path = Path(shadow_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0

    sig_id = f"SIG-{uuid.uuid4().hex[:10].upper()}"
    row = {
        "signal_id": sig_id,
        "timestamp": timestamp_utc.isoformat(),
        "symbol": symbol,
        "strategy": strategy,
        "regime": regime,
        "session_hour_ny": session_hour_ny,
        "features_json": json.dumps(features, ensure_ascii=False),
        "decision": decision,
        "committee_votes_json": json.dumps(committee_votes or [], ensure_ascii=False),
        "confidence": round(confidence, 4),
        "planned_entry": round(planned_entry, 2),
        "planned_stop": round(planned_stop, 2),
        "planned_target": round(planned_target, 2),
        "max_hold_hours": max_hold_hours,
        "outcome_label": "PENDING",
        "outcome_R": "",
        "bars_to_outcome": "",
        "mae": "",
        "mfe": "",
    }

    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHADOW_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return sig_id


def resolve_pending_shadow_signals(
    enriched_data: dict[str, pd.DataFrame],
    now_utc: datetime,
    shadow_path: str | Path = "state/shadow_signals.csv",
) -> int:
    """Evaluate PENDING shadow signals against closed bars to label TP_FIRST / SL_FIRST / TIMEOUT."""
    path = Path(shadow_path)
    if not path.exists() or path.stat().st_size == 0:
        return 0

    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        return 0

    resolved_count = 0
    for row in rows:
        if row.get("outcome_label") != "PENDING":
            continue

        sym = row.get("symbol", "")
        df = enriched_data.get(sym)
        if df is None or df.empty:
            continue

        try:
            sig_dt = datetime.fromisoformat(row["timestamp"])
            if sig_dt.tzinfo is None:
                sig_dt = sig_dt.replace(tzinfo=timezone.utc)
            entry = float(row["planned_entry"])
            stop = float(row["planned_stop"])
            target = float(row["planned_target"])
            hold_hours = int(float(row.get("max_hold_hours") or 4))
        except (ValueError, KeyError):
            continue

        risk_per_share = max(0.01, entry - stop)
        deadline = sig_dt + timedelta(hours=hold_hours)
        sub = df[df["timestamp"] > sig_dt]
        if sub.empty:
            continue

        max_high = entry
        min_low = entry
        outcome_label = ""
        exit_price = entry
        bars_used = 0

        for _, bar in sub.iterrows():
            bars_used += 1
            b_open = float(bar["open"])
            b_high = float(bar["high"])
            b_low = float(bar["low"])
            b_close = float(bar["close"])
            b_ts = bar["timestamp"].to_pydatetime()
            if b_ts.tzinfo is None:
                b_ts = b_ts.replace(tzinfo=timezone.utc)

            max_high = max(max_high, b_high)
            min_low = min(min_low, b_low)

            if b_low <= stop:
                outcome_label = "SL_FIRST"
                exit_price = min(stop, b_open) if b_open <= stop else stop
                break
            if b_high >= target:
                outcome_label = "TP_FIRST"
                exit_price = max(target, b_open) if b_open >= target else target
                break
            if b_ts >= deadline:
                outcome_label = "TIMEOUT"
                exit_price = b_close
                break

        if not outcome_label and now_utc >= deadline:
            outcome_label = "TIMEOUT"
            exit_price = float(sub.iloc[-1]["close"])

        if outcome_label:
            row["outcome_label"] = outcome_label
            row["outcome_R"] = str(round((exit_price - entry) / risk_per_share, 2))
            row["bars_to_outcome"] = str(bars_used)
            row["mae"] = str(round(((entry - min_low) / entry) * 100.0, 2))
            row["mfe"] = str(round(((max_high - entry) / entry) * 100.0, 2))
            resolved_count += 1

    if resolved_count > 0:
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=SHADOW_COLUMNS, extrasaction="ignore")
                writer.writeheader()
                for r in rows:
                    writer.writerow({k: r.get(k, "") for k in SHADOW_COLUMNS})
            os.replace(tmp_name, path)
            logger.info("Resolved %d pending shadow signals.", resolved_count)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    return resolved_count
