"""Specialized Financial News & Sentiment Agent (fetches live headlines & scores sentiment)."""

from __future__ import annotations

from dataclasses import dataclass, field

import requests

from src.logger import get_logger

logger = get_logger(__name__)

YAHOO_SEARCH_URL = "https://query1.finance.yahoo.com/v1/finance/search"
USER_AGENT = "Mozilla/5.0 (compatible; TradingAgent/2.5; +https://github.com/FadyIasaad/trading-agent)"

POSITIVE_WORDS = (
    "surge", "rally", "beat", "beats", "upgrade", "bullish", "record", "growth",
    "soar", "gain", "gains", "strong", "rebound", "breakout", "outperform", "buy",
    "boost", "profit", "optimism", "cuts rates", "rate cut", "cooling inflation",
)
NEGATIVE_WORDS = (
    "crash", "plunge", "miss", "misses", "downgrade", "bearish", "recession", "slump",
    "drop", "drops", "fall", "falls", "selloff", "sell-off", "warning", "lawsuit",
    "fraud", "default", "fear", "panic", "inflation spike", "rate hike", "tariff",
    "war", "crisis", "bankruptcy", "weak",
)


@dataclass
class NewsSentimentReport:
    symbol: str
    score: float = 0.0  # -1.0 (very bearish) to +1.0 (very bullish)
    label_ar: str = "محايد"
    headlines: list[str] = field(default_factory=list)


def fetch_news_sentiment(symbol: str, max_items: int = 5, timeout: int = 10) -> NewsSentimentReport:
    """Fetch recent financial news headlines for a symbol and compute a sentiment score."""
    try:
        resp = requests.get(
            YAHOO_SEARCH_URL,
            params={"q": symbol, "newsCount": max_items, "quotesCount": 0},
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        resp.raise_for_status()
        news_items = resp.json().get("news") or []
    except Exception as exc:
        logger.warning("News fetch failed for %s: %s", symbol, exc)
        return NewsSentimentReport(symbol=symbol)

    headlines: list[str] = []
    pos_hits = 0
    neg_hits = 0

    for item in news_items[:max_items]:
        title = str(item.get("title", "")).strip()
        if not title:
            continue
        headlines.append(title)
        lower = title.lower()
        pos_hits += sum(1 for w in POSITIVE_WORDS if w in lower)
        neg_hits += sum(1 for w in NEGATIVE_WORDS if w in lower)

    total = pos_hits + neg_hits
    score = round((pos_hits - neg_hits) / total, 2) if total > 0 else 0.0
    if score >= 0.25:
        label_ar = "إيجابي"
    elif score <= -0.25:
        label_ar = "سلبي"
    else:
        label_ar = "محايد"

    return NewsSentimentReport(
        symbol=symbol,
        score=score,
        label_ar=label_ar,
        headlines=headlines[:3],
    )
