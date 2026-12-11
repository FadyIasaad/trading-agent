"""Broker abstraction: LocalPaperBroker & AlpacaBroker with native Bracket Orders (SL + TP)."""

from __future__ import annotations

import os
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
        fill_price = float(order.filled_avg_price) if order.filled_avg_price else reference_price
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

        req = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
        )
        order = self.client.submit_order(order_data=req)
        fill_price = float(order.filled_avg_price) if order.filled_avg_price else reference_price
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
