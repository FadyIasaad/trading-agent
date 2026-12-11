"""Persistent state management with atomic writes and trade journal logging."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

JOURNAL_COLUMNS = [
    "timestamp",
    "date",
    "symbol",
    "tactic",
    "event",
    "regime",
    "side",
    "qty",
    "price",
    "stop_price",
    "take_profit",
    "expected_profit_pct",
    "pnl_usd",
    "pnl_pct",
    "reason",
    "fees",
    "slippage",
    "r_multiple",
    "mae",
    "mfe",
    "confidence",
]


class PositionState(BaseModel):
    symbol: str
    strategy: str
    regime: str
    side: str = "BUY"
    qty: float = Field(gt=0.0)
    entry_price: float = Field(gt=0.0)
    stop_loss: float = Field(gt=0.0)
    take_profit: float = Field(gt=0.0)
    trailing_stop: float = Field(gt=0.0)
    expected_profit_pct: float = 0.0
    risk_pct: float = 0.0
    risk_reward_ratio: float = 0.0
    confidence: float = 0.0
    entry_time_utc: str
    entry_time_local: str
    entry_time_ny: str
    planned_exit_date: str = ""
    planned_exit_utc: str = ""
    planned_exit_local: str = ""
    max_hold_days: int = 1
    max_hold_hours: int = 6
    highest_price: float = 0.0
    lowest_price: float = 0.0
    entry_reasons: list[str] = Field(default_factory=list)
    ai_note: str = ""
    news_sentiment_label: str = ""
    vix_level: Optional[float] = None
    order_id: str = ""
    last_checked_utc: str = ""


class BotState(BaseModel):
    schema_version: int = Field(default=2, ge=1)
    last_run_date: Optional[str] = None
    last_run_timestamp: Optional[str] = None
    cash: float = Field(default=10000.0, ge=0.0)
    equity: float = Field(default=10000.0, ge=0.0)
    peak_equity: float = Field(default=10000.0, ge=0.0)
    daily_pnl_marker: float = 0.0
    daily_pnl_date: Optional[str] = None
    total_realized_pnl: float = 0.0
    closed_trades_count: int = 0
    winning_trades_count: int = 0
    open_positions: dict[str, PositionState] = Field(default_factory=dict)
    disabled_strategies: list[str] = Field(default_factory=list)
    day_trade_dates: list[str] = Field(default_factory=list)
    last_processed_bar_ts: dict[str, str] = Field(default_factory=dict)


def load_state(
    path: str | Path = "state/state.json",
    initial_capital: float = 10000.0,
) -> BotState:
    """Load and validate state/state.json, seamlessly migrating older schemas if needed."""
    state_path = Path(path)
    if not state_path.exists():
        return BotState(
            schema_version=2,
            cash=initial_capital,
            equity=initial_capital,
            peak_equity=initial_capital,
        )
    with state_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    if raw.get("schema_version", 1) == 1:
        raw["schema_version"] = 2
        if "cash" not in raw:
            raw["cash"] = initial_capital
        if "equity" not in raw or float(raw.get("equity", 0.0)) <= 0.0:
            raw["equity"] = initial_capital
        if float(raw.get("peak_equity", 0.0)) <= 0.0:
            raw["peak_equity"] = initial_capital

    return BotState.model_validate(raw)


def save_state(state: BotState, path: str | Path = "state/state.json") -> None:
    """Atomically write BotState to JSON."""
    state_path = Path(path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload = state.model_dump(mode="json")

    fd, tmp_name = tempfile.mkstemp(dir=str(state_path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp_name, state_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def append_journal_row(
    row: dict[str, Any],
    journal_path: str | Path = "state/journal.csv",
) -> None:
    """Append a structured trade row to state/journal.csv."""
    path = Path(journal_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0

    if not write_header:
        with path.open("r", encoding="utf-8", newline="") as handle:
            first_line = handle.readline().strip()
        if first_line and first_line != ",".join(JOURNAL_COLUMNS):
            with path.open("r", encoding="utf-8", newline="") as handle:
                lines = handle.readlines()
            if len(lines) <= 1:
                write_header = True

    mode = "w" if write_header else "a"
    with path.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=JOURNAL_COLUMNS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        sanitized = {col: row.get(col, "") for col in JOURNAL_COLUMNS}
        writer.writerow(sanitized)


def is_halted(halt_path: str | Path = "state/HALT") -> bool:
    """Return True if the manual or kill-switch HALT file exists."""
    return Path(halt_path).exists()


def trigger_halt(reason: str, halt_path: str | Path = "state/HALT") -> None:
    """Create the HALT file with a reason to stop further trading automatically."""
    path = Path(halt_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{reason}\n", encoding="utf-8")
