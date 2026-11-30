"""Configuration loading and strict Pydantic validation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class ScheduleConfig(BaseModel):
    min_minutes_after_open: int = Field(ge=5, le=60)
    max_minutes_after_open: int = Field(ge=30, le=240)


class RiskConfig(BaseModel):
    risk_per_trade_pct: float = Field(gt=0.0, le=1.0)
    max_open_positions: int = Field(ge=1, le=3)
    max_position_notional_pct: float = Field(gt=0.0, le=25.0)
    max_total_open_risk_pct: float = Field(gt=0.0, le=1.5)
    daily_loss_limit_pct: float = Field(gt=0.0, le=2.0)
    max_drawdown_kill_pct: float = Field(gt=0.0, le=10.0)


class ExecutionConfig(BaseModel):
    max_gap_atr: float = Field(gt=0.0, le=3.0)
    max_slippage_pct: float = Field(gt=0.0, le=1.0)
    entry_order_type: Literal["limit"]


class TrendParams(BaseModel):
    ema_fast: int = Field(ge=5)
    ema_slow: int = Field(ge=20)
    donchian: int = Field(ge=5)
    stop_atr: float = Field(gt=0.0)
    trail_atr: float = Field(gt=0.0)


class MeanRevParams(BaseModel):
    rsi_len: int = Field(ge=2)
    rsi_entry: float = Field(gt=0.0, lt=50.0)
    rsi_exit: float = Field(gt=50.0, lt=100.0)
    sma_exit: int = Field(ge=2)
    stop_atr: float = Field(gt=0.0)
    time_stop_days: int = Field(ge=1)


class StrategiesConfig(BaseModel):
    regime_adx_threshold: float = Field(gt=0.0, lt=100.0)
    trend: TrendParams
    meanrev: MeanRevParams


class BacktestConfig(BaseModel):
    years: int = Field(ge=8)
    slippage_bps_per_side: float = Field(ge=0.0)
    cost_safety_multiplier: float = Field(ge=1.0)
    holdout_months: int = Field(ge=12)


class ThrottleConfig(BaseModel):
    window_trades: int = Field(ge=10)
    window_days: int = Field(ge=30)
    min_profit_factor: float = Field(gt=0.0, le=1.0)


class AlertsConfig(BaseModel):
    telegram_enabled: bool = True


class Settings(BaseModel):
    mode: Literal["paper"]
    symbols: list[str] = Field(min_length=1)
    timeframe: Literal["1D"]
    schedule: ScheduleConfig
    risk: RiskConfig
    execution: ExecutionConfig
    strategies: StrategiesConfig
    backtest: BacktestConfig
    throttle: ThrottleConfig
    alerts: AlertsConfig

    @field_validator("symbols")
    @classmethod
    def validate_symbols(cls, value: list[str]) -> list[str]:
        cleaned = [s.strip().upper() for s in value if s.strip()]
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("Duplicate symbols are not allowed.")
        return cleaned


def load_settings(path: str | Path = "config/settings.yaml") -> Settings:
    """Load YAML configuration and validate against strict MVP rules."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return Settings.model_validate(raw)
