"""
Deduplication and ranking of news items.
"""
import hashlib
import logging
from collections import defaultdict

from src.models.news_item import NewsItem, Asset, Signal
from src.config import STRONG_SIGNAL_THRESHOLD, SIGNAL_THRESHOLD

logger = logging.getLogger(__name__)


def _fingerprint(item: NewsItem) -> str:
    """Rough content fingerprint for deduplication."""
    title_norm = " ".join(item.title.lower().split())[:80]
    return hashlib.md5(title_norm.encode()).hexdigest()


def deduplicate(items: list[NewsItem]) -> list[NewsItem]:
    """Remove near-duplicate articles (same title hash), keeping highest tier."""
    seen: dict[str, NewsItem] = {}
    for item in items:
        fp = _fingerprint(item)
        if fp not in seen:
            seen[fp] = item
        else:
            # Keep the higher-quality source (lower tier number)
            if item.source_tier.value < seen[fp].source_tier.value:
                seen[fp] = item
    result = list(seen.values())
    logger.info("Dedup: %d → %d items", len(items), len(result))
    return result


def rank(items: list[NewsItem]) -> list[NewsItem]:
    """Sort by absolute quality_score descending (most impactful first)."""
    return sorted(items, key=lambda x: abs(x.quality_score), reverse=True)


def aggregate_signal(items: list[NewsItem], asset: Asset) -> dict:
    """
    Aggregate all scored items for a specific asset into a final trading signal.

    Returns a dict with:
        signal: Signal enum
        score: float (weighted average quality score)
        confidence: float 0-1
        bullish_count: int
        bearish_count: int
        neutral_count: int
        top_items: list[NewsItem]  (up to 5 most impactful)
    """
    from src.models.news_item import Sentiment

    relevant = [
        item for item in items
        if asset in item.assets
        or (asset == Asset.GOLD and Asset.PRECIOUS_METALS in item.assets)
        or (asset == Asset.OIL_WTI and Asset.OIL_GAS in item.assets)
    ]

    if not relevant:
        return {
            "signal": Signal.NEUTRAL,
            "score": 0.0,
            "confidence": 0.0,
            "bullish_count": 0,
            "bearish_count": 0,
            "neutral_count": 0,
            "top_items": [],
            "asset": asset,
            "total_articles": 0,
        }

    # Weighted average of quality scores (weight = abs(quality_score) for variance)
    total_weight = sum(abs(item.quality_score) for item in relevant) or 1.0
    weighted_score = sum(item.quality_score for item in relevant) / len(relevant)

    bullish = sum(1 for i in relevant if i.sentiment in (Sentiment.BULLISH, Sentiment.STRONGLY_BULLISH))
    bearish = sum(1 for i in relevant if i.sentiment in (Sentiment.BEARISH, Sentiment.STRONGLY_BEARISH))
    neutral = len(relevant) - bullish - bearish

    # Confidence: ratio of agreement + source tier quality
    agreement_ratio = max(bullish, bearish) / len(relevant) if relevant else 0
    avg_tier_weight = sum(i.tier_weight for i in relevant) / len(relevant)
    confidence = min(1.0, agreement_ratio * avg_tier_weight * (1 + len(relevant) / 50))

    # Signal determination
    if weighted_score >= STRONG_SIGNAL_THRESHOLD and confidence >= 0.4:
        signal = Signal.STRONG_LONG
    elif weighted_score >= SIGNAL_THRESHOLD:
        signal = Signal.LONG
    elif weighted_score <= -STRONG_SIGNAL_THRESHOLD and confidence >= 0.4:
        signal = Signal.STRONG_SHORT
    elif weighted_score <= -SIGNAL_THRESHOLD:
        signal = Signal.SHORT
    else:
        signal = Signal.NEUTRAL

    top_items = sorted(relevant, key=lambda x: abs(x.quality_score), reverse=True)[:5]

    return {
        "signal": signal,
        "score": round(weighted_score, 4),
        "confidence": round(confidence, 3),
        "bullish_count": bullish,
        "bearish_count": bearish,
        "neutral_count": neutral,
        "top_items": top_items,
        "asset": asset,
        "total_articles": len(relevant),
    }
