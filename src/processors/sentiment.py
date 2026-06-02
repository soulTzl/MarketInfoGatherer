"""
Sentiment analysis for financial news.
Uses VADER (fast, no GPU required) plus a domain-specific financial lexicon
layered on top for commodity/precious-metal/oil terminology.
Falls back gracefully if vaderSentiment is not installed.
"""
import logging
import re
from typing import Optional

from src.models.news_item import NewsItem, Sentiment

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Domain-specific lexicon adjustments (delta scores added to VADER compound)
# ---------------------------------------------------------------------------
BULLISH_PHRASES: dict[str, float] = {
    # Gold/Silver bullish signals
    "safe haven demand": 0.4,
    "safe-haven demand": 0.4,
    "record high": 0.45,
    "all-time high": 0.5,
    "strong demand": 0.35,
    "central bank buying": 0.5,
    "gold rally": 0.4,
    "silver rally": 0.4,
    "bullion demand": 0.3,
    "inflation hedge": 0.35,
    "dollar weakens": 0.3,
    "dollar weakness": 0.3,
    "fed cut": 0.35,
    "rate cut": 0.35,
    "dovish": 0.3,
    "stimulus": 0.25,
    "geopolitical tension": 0.3,
    "geopolitical risk": 0.3,
    "supply squeeze": 0.4,
    "supply deficit": 0.4,
    "production cut": 0.35,   # oil/gas
    "opec cut": 0.45,
    "opec+ cut": 0.45,
    "output cut": 0.4,
    "shortage": 0.35,
    "tight supply": 0.35,
    "breakout": 0.35,
    "upside": 0.2,
    "outperform": 0.3,
    "bullish": 0.4,
    "long position": 0.3,
    "price surge": 0.4,
    "price spike": 0.35,
}

BEARISH_PHRASES: dict[str, float] = {
    "record low": -0.45,
    "all-time low": -0.5,
    "price crash": -0.5,
    "sell off": -0.4,
    "sell-off": -0.4,
    "dollar strengthens": -0.3,
    "dollar strength": -0.3,
    "hawkish": -0.3,
    "rate hike": -0.35,
    "rate rise": -0.3,
    "oversupply": -0.4,
    "supply glut": -0.4,
    "demand weakness": -0.35,
    "weak demand": -0.35,
    "recession fears": -0.4,
    "economic slowdown": -0.3,
    "opec increase": -0.4,
    "opec+ increase": -0.4,
    "output increase": -0.35,
    "production boost": -0.3,
    "bearish": -0.4,
    "short position": -0.3,
    "downside": -0.2,
    "underperform": -0.3,
    "price drop": -0.35,
    "price fall": -0.35,
    "correction": -0.25,
    "liquidation": -0.35,
    "etf outflow": -0.35,
    "outflow": -0.25,
}

# High-impact macro keywords that amplify existing sentiment
AMPLIFIER_KEYWORDS: set[str] = {
    "major", "significant", "dramatic", "massive", "historic",
    "unprecedented", "sharp", "steep", "surge", "plunge",
}


def _load_vader():
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        return SentimentIntensityAnalyzer()
    except ImportError:
        logger.warning("vaderSentiment not installed — using simple lexicon only")
        return None


_ANALYZER = None


def _get_analyzer():
    global _ANALYZER
    if _ANALYZER is None:
        _ANALYZER = _load_vader()
    return _ANALYZER


def _domain_delta(text: str) -> float:
    """Compute cumulative delta from domain-specific phrase lexicon."""
    text_lower = text.lower()
    delta = 0.0
    for phrase, score in BULLISH_PHRASES.items():
        if phrase in text_lower:
            delta += score
    for phrase, score in BEARISH_PHRASES.items():
        if phrase in text_lower:
            delta += score  # score is already negative
    # Amplify if amplifier keywords present
    if any(amp in text_lower for amp in AMPLIFIER_KEYWORDS):
        delta *= 1.3
    return delta


def _clamp(value: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def analyze_sentiment(item: NewsItem) -> float:
    """
    Returns a compound sentiment score in [-1.0, +1.0].
    Positive = bullish, negative = bearish.
    Also sets item.sentiment and item.sentiment_score.
    """
    combined_text = f"{item.title}. {item.content}"

    analyzer = _get_analyzer()
    if analyzer:
        vs = analyzer.polarity_scores(combined_text)
        base_score = vs["compound"]  # already in [-1, 1]
    else:
        base_score = 0.0

    domain_delta = _domain_delta(combined_text)

    # Blend: 60% VADER, 40% domain lexicon (domain is more reliable for finance)
    raw_score = _clamp(base_score * 0.6 + domain_delta * 0.4)

    # Apply influencer/engagement boost for social media items
    if item.raw_data and "influencer_boost" in item.raw_data:
        raw_score = _clamp(raw_score * item.raw_data["influencer_boost"])

    item.sentiment_score = raw_score

    if raw_score >= 0.5:
        item.sentiment = Sentiment.STRONGLY_BULLISH
    elif raw_score >= 0.15:
        item.sentiment = Sentiment.BULLISH
    elif raw_score <= -0.5:
        item.sentiment = Sentiment.STRONGLY_BEARISH
    elif raw_score <= -0.15:
        item.sentiment = Sentiment.BEARISH
    else:
        item.sentiment = Sentiment.NEUTRAL

    return raw_score


def analyze_batch(items: list[NewsItem]) -> list[NewsItem]:
    for item in items:
        analyze_sentiment(item)
        item.compute_quality_score()
    return items
