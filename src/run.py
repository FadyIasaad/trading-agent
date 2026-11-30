"""Phase 0 dry-run entry point (no broker calls)."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from src.config import load_settings
from src.logger import get_logger
from src.notify import send_telegram_message
from src.state import is_halted, load_state

logger = get_logger(__name__)
NY_TZ = ZoneInfo("America/New_York")


def main(
    config_path: str = "config/settings.yaml",
    state_path: str = "state/state.json",
    halt_path: str = "state/HALT",
) -> int:
    """Run Phase 0 verification: validate config, check HALT, validate state, ping Telegram."""
    logger.info("Starting Trading Agent MVP (Phase 0 dry-run).")

    settings = load_settings(config_path)
    logger.info(
        "Config validated: mode=%s, symbols=%s, timeframe=%s",
        settings.mode,
        ",".join(settings.symbols),
        settings.timeframe,
    )

    if is_halted(halt_path):
        msg = "Trading Agent HALTED: state/HALT file detected. No action taken."
        logger.warning(msg)
        if settings.alerts.telegram_enabled:
            send_telegram_message(msg)
        return 0

    state = load_state(state_path)
    logger.info(
        "State validated: schema_version=%s, last_run_date=%s, open_positions=%d",
        state.schema_version,
        state.last_run_date,
        len(state.open_positions),
    )

    now_ny = datetime.now(NY_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")
    report = (
        f"[Trading Agent MVP - Phase 0 Dry Run]\n"
        f"Time (NY): {now_ny}\n"
        f"Mode: {settings.mode}\n"
        f"Symbols: {', '.join(settings.symbols)}\n"
        f"Status: OK (Config & State valid, no broker connected yet)"
    )

    if settings.alerts.telegram_enabled:
        send_telegram_message(report)

    logger.info("Phase 0 dry-run completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
