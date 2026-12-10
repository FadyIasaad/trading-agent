"""Watchdog monitor: alerts in clear Arabic ONLY if the bot missed a scheduled weekday run."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from src.config import load_settings
from src.logger import get_logger
from src.notify import send_telegram_message
from src.state import load_state

logger = get_logger(__name__)
NY_TZ = ZoneInfo("America/New_York")


def main(
    config_path: str = "config/settings.yaml",
    state_path: str = "state/state.json",
) -> int:
    """Verify that the trading agent ran today (Mon-Fri); send a clear Arabic alert only if missed."""
    settings = load_settings(config_path)
    state = load_state(state_path, initial_capital=settings.initial_capital)
    now_ny = datetime.now(NY_TZ)
    today_ny = now_ny.strftime("%Y-%m-%d")

    logger.info("Watchdog check: today_ny=%s, last_run_date=%s", today_ny, state.last_run_date)

    # Skip weekends
    if now_ny.weekday() >= 5:
        logger.info("Weekend detected; skipping watchdog alert.")
        return 0

    if state.last_run_date != today_ny:
        msg = (
            "⚠️ <b>تنبيه مراقبة البوت (Watchdog)</b>\n"
            f"📅 التاريخ (NY): {today_ny}\n"
            f"🕒 آخر تشغيل مسجل: {state.last_run_date or 'لم يعمل بعد'}\n"
            "لم يقم البوت بالتشغيل اليوم حتى الآن. يرجى مراجعة تبويب Actions على GitHub للتأكد من عدم وجود خطأ."
        )
        if settings.alerts.telegram_enabled:
            send_telegram_message(msg)
    else:
        logger.info("Watchdog OK: bot already ran today (%s).", today_ny)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
