"""Clear, human-friendly Arabic/English Telegram notifications for fast trading events."""

from __future__ import annotations

import os
from typing import Optional

import requests

from src.logger import get_logger
from src.state import BotState, PositionState
from src.strategies import REGIME_NAMES_AR, STRATEGY_NAMES_AR

logger = get_logger(__name__)


def _mode_badge(mode: str, broker: str) -> str:
    if mode == "live":
        return "🔴 تداول فعلي (LIVE - Alpaca)"
    if broker == "alpaca":
        return "🟡 تداول تجريبي (Paper - Alpaca)"
    return "🧪 تداول تجريبي سريع (Fast Paper Trading)"


def format_trade_opened_message(
    pos: PositionState,
    mode: str,
    broker: str,
    equity: float,
    ai_summary: str,
    timeframe: str = "15m",
    used_llm: bool = False,
) -> str:
    """Format a clear Arabic Telegram notification when a new fast trade is opened."""
    strat_ar = STRATEGY_NAMES_AR.get(pos.strategy, pos.strategy)
    regime_ar = REGIME_NAMES_AR.get(pos.regime, pos.regime)
    trade_value = round(pos.entry_price * pos.qty, 2)
    expected_profit_usd = round((pos.take_profit - pos.entry_price) * pos.qty, 2)
    reasons_block = "\n".join(f"• {r}" for r in pos.entry_reasons[:4])
    exit_window = pos.planned_exit_local or pos.planned_exit_date
    ai_badge = "🤖 وكلاء Gemini AI (نشط)" if used_llm else "🤖 لجنة الوكلاء الكمية"

    lines = [
        f"🟢 <b>صفقة سريعة جديدة — شراء {pos.symbol} ({timeframe})</b>",
        f"الوضع: {_mode_badge(mode, broker)}",
        "",
        f"🕒 <b>وقت الدخول المحدد:</b> {pos.entry_time_local}",
        f"🗽 (توقيت السوق NY: {pos.entry_time_ny})",
        f"⏳ <b>وقت الخروج المخطط:</b> حتى {exit_window} (حد أقصى {pos.max_hold_hours} ساعات أو تحقق الهدف/الوقف)",
        "",
        f"💵 <b>سعر الدخول:</b> ${pos.entry_price:,.2f}  |  <b>الكمية:</b> {pos.qty:g} سهم",
        f"💼 <b>قيمة الصفقة:</b> ${trade_value:,.2f}",
        (
            f"🎯 <b>هدف الربح (Take Profit):</b> ${pos.take_profit:,.2f} "
            f"(<b>+{pos.expected_profit_pct:.2f}%</b> ≈ +${expected_profit_usd:,.2f})"
        ),
        f"🛡️ <b>وقف الخسارة (Stop Loss):</b> ${pos.stop_loss:,.2f} (<b>-{pos.risk_pct:.2f}%</b>)",
        f"⚖️ <b>نسبة العائد للمخاطرة:</b> 1 : {pos.risk_reward_ratio:.2f}",
        "",
        f"📊 <b>نوع التحليل:</b> {strat_ar}",
        f"🧭 <b>حالة السوق:</b> {regime_ar}",
        f"🎯 <b>درجة الثقة:</b> {pos.confidence * 100:.0f}%",
    ]

    meta_bits = []
    if pos.news_sentiment_label:
        meta_bits.append(f"📰 الأخبار: {pos.news_sentiment_label}")
    if pos.vix_level is not None:
        meta_bits.append(f"📉 VIX: {pos.vix_level:.1f}")
    if meta_bits:
        lines.append(" | ".join(meta_bits))

    lines.extend(["", "<b>أسباب الدخول:</b>", reasons_block])
    if ai_summary:
        lines.extend(["", f"<b>{ai_badge}:</b> {ai_summary}"])
    lines.extend(["", f"💰 رصيد المحفظة الحالي: <b>${equity:,.2f}</b>"])
    return "\n".join(lines)


def format_trade_closed_message(
    pos: PositionState,
    exit_price: float,
    exit_time_local: str,
    exit_time_ny: str,
    pnl_usd: float,
    pnl_pct: float,
    r_multiple: float,
    reason_ar: str,
    learning_note_ar: str,
    mode: str,
    broker: str,
    new_equity: float,
) -> str:
    """Format a clear Arabic Telegram notification with the final result of a closed trade."""
    is_win = pnl_usd >= 0
    header_icon = "✅" if is_win else "❌"
    result_word = "ربح" if is_win else "خسارة"
    strat_ar = STRATEGY_NAMES_AR.get(pos.strategy, pos.strategy)

    lines = [
        f"{header_icon} <b>إغلاق صفقة {pos.symbol} — النتيجة: {result_word}</b>",
        f"الوضع: {_mode_badge(mode, broker)}",
        "",
        f"🕒 <b>وقت الدخول:</b> {pos.entry_time_local}",
        f"🏁 <b>وقت الخروج الفعلي:</b> {exit_time_local}",
        f"🗽 (توقيت السوق NY: {exit_time_ny})",
        "",
        f"💵 <b>سعر الدخول:</b> ${pos.entry_price:,.2f}  ⬅️  <b>سعر الخروج:</b> ${exit_price:,.2f}",
        f"📦 <b>الكمية:</b> {pos.qty:g} سهم",
        f"💰 <b>صافي النتيجة:</b> <b>{pnl_usd:+,.2f}$ ({pnl_pct:+.2f}%)</b>",
        f"📐 <b>مضاعف المخاطرة:</b> {r_multiple:+.2f}R",
        f"📌 <b>سبب الإغلاق:</b> {reason_ar}",
        f"📊 <b>الاستراتيجية:</b> {strat_ar}",
    ]
    if learning_note_ar:
        lines.extend(["", f"🧠 <b>التطوير الذاتي (ماذا تعلم البوت):</b>\n{learning_note_ar}"])
    lines.extend(["", f"🏦 <b>رصيد المحفظة بعد الصفقة:</b> <b>${new_equity:,.2f}</b>"])
    return "\n".join(lines)


def format_status_summary_message(
    state: BotState,
    latest_prices: dict[str, float],
    weights: dict[str, float],
    scanned_count: int,
    opened_count: int,
    closed_count: int,
    now_local: str,
    now_ny: str,
    mode: str,
    broker: str,
    note_ar: str = "",
    vix_level: Optional[float] = None,
    llm_active: bool = False,
) -> str:
    """Format a clear summary message showing portfolio status and open positions."""
    win_rate = (
        (state.winning_trades_count / state.closed_trades_count) * 100.0
        if state.closed_trades_count > 0
        else 0.0
    )

    lines = [
        "📊 <b>تقرير متابعة البوت</b>",
        f"الوضع: {_mode_badge(mode, broker)}",
        f"🕒 الوقت: {now_local} (NY: {now_ny})",
        f"🤖 وكلاء Gemini AI: <b>{'نشط ✅' if llm_active else 'وضع كمي (بدون مفتاح API)'}</b>",
    ]
    if vix_level is not None:
        lines.append(f"📉 مؤشر الخوف (VIX): <b>{vix_level:.1f}</b>")

    lines.extend(
        [
            "",
            f"🏦 <b>رصيد المحفظة:</b> ${state.equity:,.2f} (الكاش: ${state.cash:,.2f})",
            f"📈 <b>إجمالي الربح/الخسارة المحقق:</b> {state.total_realized_pnl:+,.2f}$",
            f"🎯 <b>الصفقات المغلقة:</b> {state.closed_trades_count} (نسبة النجاح: {win_rate:.0f}%)",
            "",
            (
                f"🔎 <b>نتيجة الفحص:</b> تم تحليل {scanned_count} أسهم | "
                f"صفقات جديدة: {opened_count} | صفقات مغلقة: {closed_count}"
            ),
        ]
    )

    if note_ar:
        lines.append(f"💬 {note_ar}")

    if state.open_positions:
        lines.append("")
        lines.append(f"📂 <b>الصفقات المفتوحة حالياً ({len(state.open_positions)}):</b>")
        for sym, pos in state.open_positions.items():
            cur = latest_prices.get(sym, pos.entry_price)
            upnl = (cur - pos.entry_price) * pos.qty
            upnl_pct = ((cur - pos.entry_price) / pos.entry_price) * 100.0
            icon = "🟢" if upnl >= 0 else "🔻"
            lines.append(
                f"{icon} <b>{sym}</b>: دخول ${pos.entry_price:.2f} | الحالي ${cur:.2f} "
                f"({upnl_pct:+.2f}% / {upnl:+.2f}$) | الهدف ${pos.take_profit:.2f} | الوقف ${pos.stop_loss:.2f}"
            )
    else:
        lines.append("📂 لا توجد صفقات مفتوحة حالياً (في انتظار فرصة سريعة قوية).")

    weight_parts = [
        f"الاتجاه: {weights.get('trend_following', 1.0):.2f}",
        f"الارتداد: {weights.get('mean_reversion', 1.0):.2f}",
        f"الزخم: {weights.get('momentum_breakout', 1.0):.2f}",
    ]
    lines.extend(["", f"🧠 <b>أوزان التعلم الذاتي:</b> {' | '.join(weight_parts)}"])
    return "\n".join(lines)


def send_telegram_message(
    text: str,
    bot_token: Optional[str] = None,
    chat_id: Optional[str] = None,
    timeout: int = 10,
    parse_mode: Optional[str] = "HTML",
) -> bool:
    """Send a Telegram message. Returns True on success, False otherwise."""
    token = bot_token if bot_token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")
    target_chat = chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")

    if not token or not target_chat:
        logger.warning("Telegram credentials not set; skipping notification.")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload: dict[str, str] = {
        "chat_id": target_chat,
        "text": text,
    }
    if parse_mode:
        payload["parse_mode"] = parse_mode

    try:
        response = requests.post(url, json=payload, timeout=timeout)
        if response.status_code == 200:
            logger.info("Telegram notification sent successfully.")
            return True
        logger.error("Telegram API returned status code %s.", response.status_code)
        return False
    except requests.RequestException as exc:
        logger.error("Telegram request failed: %s", exc.__class__.__name__)
        return False
