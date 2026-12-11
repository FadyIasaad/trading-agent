"""Configuration loading and strict Pydantic validation with safe live-trading gates."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class ScheduleConfig(BaseModel):
    min_minutes_after_open: int = Field(ge=0, le=60)
    max_minutes_after_open: int = Field(ge=30, le=420)
    enforce_market_hours: bool = True
    flatten_before_close_minutes: int = Field(default=15, ge=0, le=60)
    max_bar_age_minutes: int = Field(default=40, ge=15, le=1440)


class RiskConfig(BaseModel):
    risk_per_trade_pct: float = Field(gt=0.0, le=2.0)
    max_stop_loss_pct: float = Field(default=1.5, gt=0.2, le=5.0)
    auto_breakeven_trigger: float = Field(default=0.5, ge=0.2, le=0.9)
    max_open_positions: int = Field(ge=1, le=10)
    max_positions_per_sector: int = Field(default=1, ge=1, le=5)
    enforce_pdt_guard: bool = False
    max_position_notional_pct: float = Field(gt=0.0, le=35.0)
    max_total_open_risk_pct: float = Field(gt=0.0, le=6.0)
    daily_loss_limit_pct: float = Field(gt=0.0, le=5.0)
    max_drawdown_kill_pct: float = Field(gt=0.0, le=20.0)


class ExecutionConfig(BaseModel):
    max_gap_atr: float = Field(gt=0.0, le=5.0)
    max_slippage_pct: float = Field(gt=0.0, le=2.0)
    entry_order_type: Literal["limit", "market"] = "limit"
    simulated_slippage_bps: float = Field(default=3.0, ge=0.0, le=50.0)
    simulated_fee_pct: float = Field(default=0.0, ge=0.0, le=1.0)
    use_optimized_params: bool = False
    max_deep_candidates: int = Field(default=6, ge=1, le=20)


class TrendParams(BaseModel):
    ema_fast: int = Field(ge=5)
    ema_slow: int = Field(ge=15)
    donchian: int = Field(ge=5)
    stop_atr: float = Field(gt=0.0)
    take_profit_atr: float = Field(default=2.8, gt=0.0)
    trail_atr: float = Field(gt=0.0)
    max_hold_hours: int = Field(default=5, ge=1)


class MeanRevParams(BaseModel):
    rsi_len: int = Field(ge=2)
    rsi_entry: float = Field(gt=0.0, lt=50.0)
    rsi_exit: float = Field(gt=50.0, lt=100.0)
    sma_exit: int = Field(ge=2)
    stop_atr: float = Field(gt=0.0)
    take_profit_atr: float = Field(default=2.4, gt=0.0)
    max_hold_hours: int = Field(default=4, ge=1)


class MomentumParams(BaseModel):
    roc_len: int = Field(default=8, ge=3)
    min_roc_pct: float = Field(default=0.55, gt=0.0)
    volume_surge_ratio: float = Field(default=1.25, gt=0.5)
    stop_atr: float = Field(default=1.3, gt=0.0)
    take_profit_atr: float = Field(default=2.8, gt=0.0)
    trail_atr: float = Field(default=1.6, gt=0.0)
    max_hold_hours: int = Field(default=5, ge=1)


class StrategiesConfig(BaseModel):
    regime_adx_threshold: float = Field(gt=0.0, lt=100.0)
    min_confidence_score: float = Field(default=0.68, ge=0.3, le=0.95)
    min_agreeing_methods: int = Field(default=2, ge=1, le=4)
    trend: TrendParams
    meanrev: MeanRevParams
    momentum: MomentumParams = Field(default_factory=MomentumParams)


class SpecializedAgentsConfig(BaseModel):
    enable_news_sentiment: bool = True
    enable_macro_vix: bool = True
    enable_mtf_filter: bool = True
    enable_earnings_blackout: bool = True
    earnings_blackout_days: int = Field(default=2, ge=0, le=7)
    vix_caution_threshold: float = Field(default=24.0, gt=10.0)
    vix_panic_threshold: float = Field(default=32.0, gt=15.0)


class LearningConfig(BaseModel):
    enabled: bool = True
    min_trades_for_adaptation: int = Field(default=3, ge=1)
    min_weight: float = Field(default=0.4, ge=0.1, le=1.0)
    max_weight: float = Field(default=1.6, ge=1.0, le=2.5)
    window_trades: int = Field(default=20, ge=3)
    min_profit_factor: float = Field(default=0.75, gt=0.0, le=2.0)


class AIAdvisorConfig(BaseModel):
    enabled: bool = True
    provider: Literal["gemini", "openai"] = "gemini"
    model: str = "gemini-2.5-flash"
    allow_ai_veto: bool = True
    enable_bull_bear_debate: bool = True
    timeout_seconds: int = Field(default=15, ge=5, le=60)


class BacktestConfig(BaseModel):
    years: int = Field(ge=1)
    slippage_bps_per_side: float = Field(ge=0.0)
    cost_safety_multiplier: float = Field(ge=1.0)
    holdout_months: int = Field(ge=1)


class ThrottleConfig(BaseModel):
    window_trades: int = Field(ge=5)
    window_days: int = Field(ge=7)
    min_profit_factor: float = Field(gt=0.0, le=2.0)


class AlertsConfig(BaseModel):
    telegram_enabled: bool = True
    language: Literal["ar", "en"] = "ar"
    send_no_trade_summary: bool = True
    quiet_intraday_no_trade: bool = True


class Settings(BaseModel):
    mode: Literal["paper", "live"] = "paper"
    broker: Literal["local_paper", "alpaca"] = "local_paper"
    live_trading_confirmed: bool = False
    initial_capital: float = Field(default=10000.0, gt=0.0)
    timezone_display: str = "Africa/Cairo"
    symbols: list[str] = Field(min_length=1)
    timeframe: Literal["15m", "1h", "1D"] = "15m"
    schedule: ScheduleConfig
    risk: RiskConfig
    execution: ExecutionConfig
    strategies: StrategiesConfig
    specialized_agents: SpecializedAgentsConfig = Field(default_factory=SpecializedAgentsConfig)
    learning: LearningConfig = Field(default_factory=LearningConfig)
    ai_advisor: AIAdvisorConfig = Field(default_factory=AIAdvisorConfig)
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

    @model_validator(mode="after")
    def validate_live_safety(self) -> "Settings":
        if self.mode == "live":
            if self.broker != "alpaca":
                raise ValueError("Live mode requires broker='alpaca'.")
            if not self.live_trading_confirmed:
                raise ValueError(
                    "Live mode is locked. Set live_trading_confirmed: true in settings.yaml "
                    "and ALLOW_LIVE_TRADING=true in environment secrets to enable live trading."
                )
            if os.getenv("ALLOW_LIVE_TRADING", "").strip().lower() != "true":
                raise ValueError(
                    "Live mode requires environment variable ALLOW_LIVE_TRADING=true."
                )
        return self


def load_settings(path: str | Path = "config/settings.yaml") -> Settings:
    """Load YAML configuration and validate safety rules."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return Settings.model_validate(raw)
