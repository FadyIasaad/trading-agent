"""Broker abstraction: LocalPaperBroker & AlpacaBroker with native Bracket Orders (SL + TP)."""

from __future__ import annotations

import os
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from src.config import Settings
from src.logger import get_logger
from src.state import BotState

logger = get_logger(__name__)


@dataclass
class OrderFill:
    order_id: str
    symbol: str
    side: str
    qty: float
    fill_price: float
    fees: float
    slippage: float


class BaseBroker(ABC):
    @abstractmethod
    def get_account_equity_and_cash(
        self, state: BotState, latest_prices: dict[str, float]
    ) -> tuple[float, float]:
        """Return (equity, cash)."""

    @abstractmethod
    def submit_buy(
        self,
        symbol: str,
        qty: float,
        reference_price: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
    ) -> OrderFill:
        """Execute a BUY order (with attached SL & TP bracket when supported)."""

    @abstractmethod
    def submit_sell(self, symbol: str, qty: float, reference_price: float) -> OrderFill:
        """Execute a SELL order and return fill details."""


class LocalPaperBroker(BaseBroker):
    """Built-in paper trading simulator using real market prices and realistic slippage."""

    def __init__(self, settings: Settings) -> None:
        self.slippage_rate = settings.execution.simulated_slippage_bps / 10000.0
        self.fee_rate = settings.execution.simulated_fee_pct / 100.0

    def get_account_equity_and_cash(
        self, state: BotState, latest_prices: dict[str, float]
    ) -> tuple[float, float]:
        positions_value = 0.0
        for sym, pos in state.open_positions.items():
            price = latest_prices.get(sym, pos.entry_price)
            positions_value += price * pos.qty
        equity = round(state.cash + positions_value, 2)
        return equity, round(state.cash, 2)

    def submit_buy(
        self,
        symbol: str,
        qty: float,
        reference_price: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
    ) -> OrderFill:
        slippage = round(reference_price * self.slippage_rate, 4)
        fill_price = round(reference_price + slippage, 2)
        fees = round(fill_price * qty * self.fee_rate, 2)
        return OrderFill(
            order_id=f"PAPER-BUY-{uuid.uuid4().hex[:8].upper()}",
            symbol=symbol,
            side="BUY",
            qty=qty,
            fill_price=fill_price,
            fees=fees,
            slippage=slippage,
        )

    def submit_sell(self, symbol: str, qty: float, reference_price: float) -> OrderFill:
        slippage = round(reference_price * self.slippage_rate, 4)
        fill_price = round(max(0.01, reference_price - slippage), 2)
        fees = round(fill_price * qty * self.fee_rate, 2)
        return OrderFill(
            order_id=f"PAPER-SELL-{uuid.uuid4().hex[:8].upper()}",
            symbol=symbol,
            side="SELL",
            qty=qty,
            fill_price=fill_price,
            fees=fees,
            slippage=slippage,
        )


class AlpacaBroker(BaseBroker):
    """Alpaca Trading API broker supporting Paper & Live modes with Bracket SL/TP orders."""

    def __init__(self, settings: Settings) -> None:
        api_key = os.getenv("ALPACA_API_KEY", "").strip()
        secret_key = os.getenv("ALPACA_SECRET_KEY", "").strip()
        if not api_key or not secret_key:
            raise RuntimeError(
                "ALPACA_API_KEY and ALPACA_SECRET_KEY must be set when broker='alpaca'."
            )

        from alpaca.trading.client import TradingClient

        is_paper = settings.mode == "paper"
        self.client = TradingClient(api_key=api_key, secret_key=secret_key, paper=is_paper)
        self.order_type = settings.execution.entry_order_type
        self.max_slippage_pct = settings.execution.max_slippage_pct
        logger.info("Connected to AlpacaBroker (mode=%s).", settings.mode)

    def get_account_equity_and_cash(
        self, state: BotState, latest_prices: dict[str, float]
    ) -> tuple[float, float]:
        account = self.client.get_account()
        return round(float(account.equity), 2), round(float(account.cash), 2)

    def _wait_for_fill(self, order_id: str, fallback_price: float) -> tuple[float, float | None]:
        """Poll briefly for order fill price and quantity."""
        for _ in range(3):
            try:
                order = self.client.get_order_by_id(order_id)
                if order.filled_avg_price:
                    qty_val = float(order.filled_qty) if order.filled_qty else None
                    return float(order.filled_avg_price), qty_val
            except Exception:
                break
            time.sleep(0.4)
        return fallback_price, None

    def cancel_symbol_orders(self, symbol: str) -> None:
        """Cancel open bracket/limit orders for `symbol` before manual market exit."""
        try:
            from alpaca.trading.enums import QueryOrderStatus
            from alpaca.trading.requests import GetOrdersRequest

            orders = self.client.get_orders(
                filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])
            )
            for ord_obj in orders:
                self.client.cancel_order_by_id(str(ord_obj.id))
        except Exception as exc:
            logger.warning("Failed to cancel open orders for %s: %s", symbol, exc)

    def reconcile_positions(self, state: BotState) -> list[str]:
        """Compare local state.open_positions against live Alpaca positions and return warnings."""
        warnings: list[str] = []
        try:
            live_positions = {p.symbol: float(p.qty) for p in self.client.get_all_positions()}
            for sym in list(state.open_positions.keys()):
                if sym not in live_positions:
                    warnings.append(f"الصفقة {sym} مغلقة لدى Alpaca (على الأرجح عبر Bracket SL/TP).")
            for sym, qty in live_positions.items():
                if sym not in state.open_positions and qty > 0:
                    warnings.append(f"يوجد مركز مفتوح لـ {sym} ({qty}) لدى Alpaca غير مسجل محلياً.")
        except Exception as exc:
            logger.warning("Alpaca position reconciliation failed: %s", exc)
        return warnings

    def submit_buy(
        self,
        symbol: str,
        qty: float,
        reference_price: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
    ) -> OrderFill:
        from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
        from alpaca.trading.requests import (
            LimitOrderRequest,
            MarketOrderRequest,
            StopLossRequest,
            TakeProfitRequest,
        )

        use_bracket = stop_loss is not None and take_profit is not None and qty >= 1.0
        extra_kwargs = {}
        if use_bracket:
            extra_kwargs = {
                "order_class": OrderClass.BRACKET,
                "stop_loss": StopLossRequest(stop_price=round(stop_loss, 2)),
                "take_profit": TakeProfitRequest(limit_price=round(take_profit, 2)),
            }

        if self.order_type == "limit":
            limit_price = round(reference_price * (1.0 + self.max_slippage_pct / 100.0), 2)
            if use_bracket and take_profit is not None and stop_loss is not None:
                limit_price = min(limit_price, round(take_profit - 0.02, 2))
                limit_price = max(limit_price, round(stop_loss + 0.02, 2))
            req = LimitOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
                limit_price=limit_price,
                **extra_kwargs,
            )
        else:
            req = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
                **extra_kwargs,
            )
        order = self.client.submit_order(order_data=req)
        fill_price, filled_qty = self._wait_for_fill(str(order.id), reference_price)
        if filled_qty and filled_qty > 0:
            qty = filled_qty
        return OrderFill(
            order_id=str(order.id),
            symbol=symbol,
            side="BUY",
            qty=qty,
            fill_price=round(fill_price, 2),
            fees=0.0,
            slippage=round(abs(fill_price - reference_price), 4),
        )

    def submit_sell(self, symbol: str, qty: float, reference_price: float) -> OrderFill:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        self.cancel_symbol_orders(symbol)
        req = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
        )
        order = self.client.submit_order(order_data=req)
        fill_price, _ = self._wait_for_fill(str(order.id), reference_price)
        return OrderFill(
            order_id=str(order.id),
            symbol=symbol,
            side="SELL",
            qty=qty,
            fill_price=round(fill_price, 2),
            fees=0.0,
            slippage=round(abs(fill_price - reference_price), 4),
        )


def build_broker(settings: Settings) -> BaseBroker:
    """Factory that returns LocalPaperBroker or AlpacaBroker based on settings."""
    if settings.broker == "alpaca":
        return AlpacaBroker(settings)
    return LocalPaperBroker(settings)
