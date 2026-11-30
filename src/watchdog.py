"""Phase 0 dry-run watchdog script."""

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
    """Check last_run_date in state.json (dry-run in Phase 0, broker calendar added in Phase 5a)."""
    settings = load_settings(config_path)
    state = load_state(state_path)
    today_ny = datetime.now(NY_TZ).strftime("%Y-%m-%d")

    logger.info("Watchdog check: today_ny=%s, last_run_date=%s", today_ny, state.last_run_date)

    if state.last_run_date != today_ny:
        msg = (
            f"[Watchdog - Phase 0 Dry Run]\n"
            f"Date (NY): {today_ny}\n"
            f"last_run_date is {state.last_run_date} (normal during Phase 0 dry-run)."
        )
        if settings.alerts.telegram_enabled:
            send_telegram_message(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
