from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class SourceTier(Enum):
    """Source quality tiers. Lower number = higher quality."""
    TIER_1_EXCHANGE = 1       # Official exchanges, central banks, regulatory bodies
    TIER_2_WIRE = 2           # Wire services (Reuters, Bloomberg, AP)
    TIER_3_FINANCIAL_PRESS = 3  # FT, WSJ, NYT, CNBC, MarketWatch
    TIER_4_GENERAL_MEDIA = 4  # BBC Business, Guardian, The Economist
    TIER_5_SOCIAL = 5         # X/Twitter (fast, lower quality)


class Sentiment(Enum):
    STRONGLY_BULLISH = 2
    BULLISH = 1
    NEUTRAL = 0
    BEARISH = -1
    STRONGLY_BEARISH = -2


class Signal(Enum):
    STRONG_LONG = "STRONG LONG"
    LONG = "LONG"
    NEUTRAL = "NEUTRAL"
    SHORT = "SHORT"
    STRONG_SHORT = "STRONG SHORT"


class Asset(Enum):
    GOLD = "gold"
    SILVER = "silver"
    PLATINUM = "platinum"
    PALLADIUM = "palladium"
    COPPER = "copper"
    OIL_WTI = "oil_wti"
    OIL_BRENT = "oil_brent"
    NATURAL_GAS = "natural_gas"
    PRECIOUS_METALS = "precious_metals"  # generic
    OIL_GAS = "oil_gas"  # generic


@dataclass
class NewsItem:
    title: str
    content: str
    url: str
    source_name: str
    source_tier: SourceTier
    published_at: datetime
    assets: list[Asset] = field(default_factory=list)
    sentiment: Optional[Sentiment] = None
    sentiment_score: float = 0.0       # Raw score from -1.0 to 1.0
    quality_score: float = 0.0         # Weighted final score
    author: Optional[str] = None
    raw_data: Optional[dict] = None

    @property
    def tier_weight(self) -> float:
        """Higher tier = lower weight. Tier 1 = 1.0, Tier 5 = 0.2."""
        weights = {
            SourceTier.TIER_1_EXCHANGE: 1.0,
            SourceTier.TIER_2_WIRE: 0.85,
            SourceTier.TIER_3_FINANCIAL_PRESS: 0.65,
            SourceTier.TIER_4_GENERAL_MEDIA: 0.45,
            SourceTier.TIER_5_SOCIAL: 0.25,
        }
        return weights[self.source_tier]

    @property
    def recency_weight(self) -> float:
        """
        Decay weight based on age.
        Social media decays fast; financial press decays slowly.
        """
        age_minutes = (datetime.now(tz=self.published_at.tzinfo) - self.published_at).total_seconds() / 60.0
        age_minutes = max(0.0, age_minutes)

        if self.source_tier == SourceTier.TIER_5_SOCIAL:
            # Social: half-life ~30 min
            half_life = 30.0
        elif self.source_tier == SourceTier.TIER_1_EXCHANGE:
            # Exchange announcements: half-life ~4 hours
            half_life = 240.0
        else:
            # Financial press: half-life ~2 hours
            half_life = 120.0

        import math
        return math.exp(-0.693 * age_minutes / half_life)  # e^(-ln2 * t/T½)

    def compute_quality_score(self) -> float:
        """
        Final weighted score combining sentiment, source tier, and recency.
        Range: -1.0 (strong short) to +1.0 (strong long)
        """
        self.quality_score = self.sentiment_score * self.tier_weight * self.recency_weight
        return self.quality_score

    def __repr__(self) -> str:
        return (
            f"NewsItem(source={self.source_name!r}, tier={self.source_tier.name}, "
            f"sentiment={self.sentiment_score:+.3f}, quality={self.quality_score:+.3f}, "
            f"title={self.title[:60]!r})"
        )
