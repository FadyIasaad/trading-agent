"""Telegram alert sender with strict secret protection."""

from __future__ import annotations

import os
from typing import Optional

import requests

from src.logger import get_logger

logger = get_logger(__name__)


def send_telegram_message(
    text: str,
    bot_token: Optional[str] = None,
    chat_id: Optional[str] = None,
    timeout: int = 10,
) -> bool:
    """Send a Telegram message. Returns True on success, False otherwise."""
    token = bot_token if bot_token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")
    target_chat = chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")

    if not token or not target_chat:
        logger.warning("Telegram credentials not set; skipping notification.")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": target_chat,
        "text": text,
    }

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
