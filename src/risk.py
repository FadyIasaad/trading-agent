"""Risk management: position sizing, exposure caps, daily loss limit, and drawdown kill-switch."""

from __future__ import annotations

import math

from src.config import RiskConfig
from src.state import BotState


def calculate_position_size(
    equity: float,
    cash: float,
    entry_price: float,
    stop_loss: float,
    risk_cfg: RiskConfig,
    current_open_risk_usd: float,
) -> float:
    """Compute share quantity respecting per-trade risk, max notional, total open risk, and cash."""
    if equity <= 0 or cash <= 0 or entry_price <= 0 or stop_loss >= entry_price:
        return 0.0

    risk_per_share = entry_price - stop_loss
    max_trade_risk_usd = equity * (risk_cfg.risk_per_trade_pct / 100.0)
    max_total_risk_usd = equity * (risk_cfg.max_total_open_risk_pct / 100.0)
    remaining_risk_usd = max(0.0, max_total_risk_usd - current_open_risk_usd)
    allowed_risk_usd = min(max_trade_risk_usd, remaining_risk_usd)

    if allowed_risk_usd <= 0:
        return 0.0

    qty_by_risk = allowed_risk_usd / risk_per_share
    max_notional_usd = equity * (risk_cfg.max_position_notional_pct / 100.0)
    qty_by_notional = min(max_notional_usd, cash * 0.98) / entry_price

    raw_qty = min(qty_by_risk, qty_by_notional)
    # Use whole shares for ETFs (or fractional if price is very high and raw_qty < 1)
    if raw_qty >= 1.0:
        return float(math.floor(raw_qty))
    return round(raw_qty, 4) if raw_qty * entry_price >= 25.0 else 0.0


def current_open_risk(state: BotState) -> float:
    """Calculate total dollar risk across all currently open positions."""
    total = 0.0
    for pos in state.open_positions.values():
        per_share_risk = max(0.0, pos.entry_price - pos.stop_loss)
        total += per_share_risk * pos.qty
    return round(total, 2)


def check_portfolio_risk_gates(
    state: BotState,
    risk_cfg: RiskConfig,
) -> tuple[bool, bool, str]:
    """
    Check portfolio-level risk gates.
    Returns: (can_open_new_trades, should_trigger_kill_switch, reason_ar)
    """
    if state.peak_equity > 0:
        drawdown_pct = ((state.peak_equity - state.equity) / state.peak_equity) * 100.0
        if drawdown_pct >= risk_cfg.max_drawdown_kill_pct:
            return (
                False,
                True,
                f"تم تفعيل إيقاف الطوارئ التلقائي: تراجع المحفظة وصل إلى {drawdown_pct:.2f}% "
                f"(الحد الأقصى {risk_cfg.max_drawdown_kill_pct:.1f}%).",
            )

    if state.equity > 0 and state.daily_pnl_marker < 0:
        daily_loss_pct = (abs(state.daily_pnl_marker) / state.equity) * 100.0
        if daily_loss_pct >= risk_cfg.daily_loss_limit_pct:
            return (
                False,
                False,
                f"تم بلوغ حد الخسارة اليومي ({daily_loss_pct:.2f}%). تم إيقاف فتح صفقات جديدة لبقية اليوم.",
            )

    if len(state.open_positions) >= risk_cfg.max_open_positions:
        return (
            False,
            False,
            f"تم بلوغ الحد الأقصى للصفقات المفتوحة ({len(state.open_positions)}/{risk_cfg.max_open_positions}).",
        )

    return True, False, ""
