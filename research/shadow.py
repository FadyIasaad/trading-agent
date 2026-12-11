"""Forward Lab Shadow Signal Recorder: idempotent logging + Random Twins generation."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

from src.strategies import TradeSignal

SIGNALS_COLUMNS = [
    "signal_id",
    "ts_bar_close",
    "symbol",
    "variant",
    "strategy",
    "regime",
    "time_bucket",
    "features_json",
    "decision",
    "confidence",
    "entry_ref",
    "stop",
    "target",
    "max_hold_hours",
    "cost_bps_assumed",
    "is_twin",
    "twin_of",
]

LIQUID_ETFS = {"SPY", "QQQ", "IWM", "DIA", "GLD", "SLV", "TLT", "XLE", "XLF", "XLK", "XLV", "XLI"}


def make_signal_id(symbol: str, ts_bar_close: str, variant: str, twin_idx: int = 0) -> str:
    """Deterministic SHA-1 id so duplicate runs never double-count the same signal."""
    raw = f"{symbol}|{ts_bar_close}|{variant}|{twin_idx}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def estimate_cost_bps(symbol: str) -> float:
    """Liquidity-adjusted round-trip slippage/spread estimate in basis points."""
    return 2.0 if symbol.upper() in LIQUID_ETFS else 5.0


def _load_existing_ids(path: Path) -> set[str]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {row.get("signal_id", "") for row in csv.DictReader(handle) if row.get("signal_id")}


def record_variant_signal(
    *,
    ts_bar_close: datetime,
    time_bucket: int,
    variant: str,
    signal: TradeSignal,
    decision: str = "SHADOW_ONLY",
    num_twins: int = 3,
    signals_path: str | Path = "research/data/signals.csv",
    seed: int | None = None,
) -> list[str]:
    """Idempotently record a variant signal and 3-5 Random Twins in research/data/signals.csv."""
    path = Path(signals_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = _load_existing_ids(path)

    ts_iso = ts_bar_close.isoformat()
    main_id = make_signal_id(signal.symbol, ts_iso, variant, twin_idx=0)
    if main_id in existing_ids:
        return []

    cost_bps = estimate_cost_bps(signal.symbol)
    write_header = not path.exists() or path.stat().st_size == 0

    rows_to_write: list[dict[str, Any]] = [
        {
            "signal_id": main_id,
            "ts_bar_close": ts_iso,
            "symbol": signal.symbol,
            "variant": variant,
            "strategy": signal.strategy,
            "regime": signal.regime,
            "time_bucket": time_bucket,
            "features_json": json.dumps(signal.indicators_snapshot, ensure_ascii=False),
            "decision": decision,
            "confidence": round(signal.confidence, 4),
            "entry_ref": round(signal.entry_price, 2),
            "stop": round(signal.stop_loss, 2),
            "target": round(signal.take_profit, 2),
            "max_hold_hours": signal.max_hold_hours,
            "cost_bps_assumed": cost_bps,
            "is_twin": "false",
            "twin_of": "",
        }
    ]

    rng = random.Random(seed if seed is not None else int(main_id[:8], 16))
    for k in range(1, num_twins + 1):
        twin_id = make_signal_id(signal.symbol, ts_iso, variant, twin_idx=k)
        if twin_id in existing_ids:
            continue
        # Offset entry bar by +/- 1..4 bars (15-60 mins) within the same session bucket
        offset_mins = rng.choice([-45, -30, -15, 15, 30, 45])
        rows_to_write.append(
            {
                "signal_id": twin_id,
                "ts_bar_close": ts_iso,
                "symbol": signal.symbol,
                "variant": variant,
                "strategy": signal.strategy,
                "regime": signal.regime,
                "time_bucket": time_bucket,
                "features_json": json.dumps({"twin_offset_mins": offset_mins}),
                "decision": "RANDOM_TWIN",
                "confidence": 0.5,
                "entry_ref": round(signal.entry_price, 2),
                "stop": round(signal.stop_loss, 2),
                "target": round(signal.take_profit, 2),
                "max_hold_hours": signal.max_hold_hours,
                "cost_bps_assumed": cost_bps,
                "is_twin": "true",
                "twin_of": main_id,
            }
        )

    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SIGNALS_COLUMNS)
        if write_header:
            writer.writeheader()
        for r in rows_to_write:
            writer.writerow(r)

    return [r["signal_id"] for r in rows_to_write]
