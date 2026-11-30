"""Minimal state validation for Phase 0 (expanded with atomic writes in Phase 4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field


class BotState(BaseModel):
    schema_version: int = Field(ge=1)
    last_run_date: Optional[str] = None
    peak_equity: float = Field(ge=0.0)
    daily_pnl_marker: float = 0.0
    open_positions: dict[str, Any] = Field(default_factory=dict)
    disabled_strategies: list[str] = Field(default_factory=list)


def load_state(path: str | Path = "state/state.json") -> BotState:
    """Load and validate state/state.json."""
    state_path = Path(path)
    if not state_path.exists():
        raise FileNotFoundError(f"State file not found: {state_path}")
    with state_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return BotState.model_validate(raw)


def is_halted(halt_path: str | Path = "state/HALT") -> bool:
    """Return True if the manual or kill-switch HALT file exists."""
    return Path(halt_path).exists()
