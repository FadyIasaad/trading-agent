"""Risk management: position sizing, sector correlation caps, PDT guard, daily loss & drawdown kill-switch."""

from __future__ import annotations

import math
from datetime import datetime, timedelta

from src.config import RiskConfig
from src.state import BotState

SYMBOL_SECTOR_MAP: dict[str, str] = {
    # Indices & Bonds
    "SPY": "INDEX",
    "QQQ": "INDEX",
    "IWM": "INDEX",
    "DIA": "INDEX",
    "TLT": "BONDS",
    # Commodities & Sector ETFs
    "GLD": "COMMODITIES",
    "SLV": "COMMODITIES",
    "USO": "ENERGY",
    "XLE": "ENERGY",
    "XLF": "FINANCIALS",
    "XLK": "TECH_AI",
    "XLV": "HEALTHCARE",
    "XLI": "INDUSTRIALS",
    # Tech & Software & Crypto-adjacent
    "AAPL": "TECH_AI",
    "MSFT": "TECH_AI",
    "AMZN": "TECH_AI",
    "META": "TECH_AI",
    "GOOGL": "TECH_AI",
    "TSLA": "TECH_AI",
    "NFLX": "TECH_AI",
    "CRM": "TECH_AI",
    "ADBE": "TECH_AI",
    "ORCL": "TECH_AI",
    "PANW": "TECH_AI",
    "CRWD": "TECH_AI",
    "SNOW": "TECH_AI",
    "PLTR": "TECH_AI",
    "UBER": "TECH_AI",
    "ABNB": "TECH_AI",
    "SHOP": "TECH_AI",
    "COIN": "TECH_AI",
    "PYPL": "TECH_AI",
    "SQ": "TECH_AI",
    # Semiconductors
    "NVDA": "SEMIS",
    "AMD": "SEMIS",
    "AVGO": "SEMIS",
    "INTC": "SEMIS",
    "QCOM": "SEMIS",
    "MU": "SEMIS",
    "AMAT": "SEMIS",
    "LRCX": "SEMIS",
    "KLAC": "SEMIS",
    "MRVL": "SEMIS",
    "SMCI": "SEMIS",
    "ARM": "SEMIS",
    # Financials
    "JPM": "FINANCIALS",
    "BAC": "FINANCIALS",
    "WFC": "FINANCIALS",
    "GS": "FINANCIALS",
    "MS": "FINANCIALS",
    "V": "FINANCIALS",
    "MA": "FINANCIALS",
    "AXP": "FINANCIALS",
    "BLK": "FINANCIALS",
    "C": "FINANCIALS",
    "SCHW": "FINANCIALS",
    # Healthcare
    "LLY": "HEALTHCARE",
    "UNH": "HEALTHCARE",
    "JNJ": "HEALTHCARE",
    "MRK": "HEALTHCARE",
    "ABBV": "HEALTHCARE",
    "PFE": "HEALTHCARE",
    "TMO": "HEALTHCARE",
    "ABT": "HEALTHCARE",
    "ISRG": "HEALTHCARE",
    "AMGN": "HEALTHCARE",
    "GILD": "HEALTHCARE",
    # Consumer
    "WMT": "CONSUMER",
    "COST": "CONSUMER",
    "HD": "CONSUMER",
    "LOW": "CONSUMER",
    "MCD": "CONSUMER",
    "SBUX": "CONSUMER",
    "NKE": "CONSUMER",
    "DIS": "CONSUMER",
    "BKNG": "CONSUMER",
    "TGT": "CONSUMER",
    # Industrials & Defense
    "BA": "INDUSTRIALS",
    "CAT": "INDUSTRIALS",
    "GE": "INDUSTRIALS",
    "LMT": "INDUSTRIALS",
    "RTX": "INDUSTRIALS",
    "HON": "INDUSTRIALS",
    "UNP": "INDUSTRIALS",
    "DE": "INDUSTRIALS",
    # Energy
    "XOM": "ENERGY",
    "CVX": "ENERGY",
    "COP": "ENERGY",
    "SLB": "ENERGY",
    "OXY": "ENERGY",
    # Telecom & Materials
    "T": "TELECOM_MATERIALS",
    "VZ": "TELECOM_MATERIALS",
    "TMUS": "TELECOM_MATERIALS",
    "FCX": "TELECOM_MATERIALS",
    "NEM": "TELECOM_MATERIALS",
}


def get_symbol_sector(symbol: str) -> str:
    """Return canonical sector bucket for correlation control."""
    return SYMBOL_SECTOR_MAP.get(symbol.upper(), "OTHER")


def can_open_in_sector(
    symbol: str,
    state: BotState,
    max_per_sector: int = 1,
) -> bool:
    """Return True if opening `symbol` respects the per-sector concentration limit."""
    target_sector = get_symbol_sector(symbol)
    if target_sector == "OTHER":
        return True
    active_in_sector = sum(
        1 for open_sym in state.open_positions if get_symbol_sector(open_sym) == target_sector
    )
    return active_in_sector < max_per_sector


def count_recent_day_trades(day_trade_dates: list[str], today_ny: str, lookback_days: int = 7) -> int:
    """Count round-trip day trades within the rolling 5-business-day (~7 calendar day) PDT window."""
    if not day_trade_dates:
        return 0
    try:
        today_dt = datetime.strptime(today_ny, "%Y-%m-%d").date()
    except ValueError:
        return len(day_trade_dates)
    cutoff = today_dt - timedelta(days=lookback_days)
    count = 0
    for d_str in day_trade_dates:
        try:
            d = datetime.strptime(d_str[:10], "%Y-%m-%d").date()
            if cutoff <= d <= today_dt:
                count += 1
        except ValueError:
            continue
    return count


def check_pdt_guard(
    state: BotState,
    broker: str,
    today_ny: str,
    risk_cfg: RiskConfig,
) -> tuple[bool, str]:
    """
    Protect Alpaca accounts under $25,000 from Pattern Day Trader (PDT) lockouts.
    Allows up to 3 day trades per rolling 5-business-day window when enforced.
    """
    if not risk_cfg.enforce_pdt_guard or broker != "alpaca" or state.equity >= 25000.0:
        return True, ""
    recent_dt = count_recent_day_trades(state.day_trade_dates, today_ny)
    if recent_dt >= 3:
        return (
            False,
            f"حماية قاعدة PDT: تم تنفيذ {recent_dt} صفقات يومية خلال آخر 5 أيام عمل برصيد أقل من $25,000.",
        )
    return True, ""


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
