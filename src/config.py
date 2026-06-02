"""
Central configuration. Sensitive values are loaded from environment variables.
Copy .env.example to .env and fill in your API keys.
"""
import os
from dataclasses import dataclass, field
from src.models.news_item import SourceTier


# ---------------------------------------------------------------------------
# API Keys (loaded from environment)
# ---------------------------------------------------------------------------
NEWSAPI_KEY: str = os.getenv("NEWSAPI_KEY", "")
TWITTER_BEARER_TOKEN: str = os.getenv("TWITTER_BEARER_TOKEN", "")
ALPHA_VANTAGE_KEY: str = os.getenv("ALPHA_VANTAGE_KEY", "")

# ---------------------------------------------------------------------------
# Keyword filters — articles must match at least one keyword per category
# ---------------------------------------------------------------------------
PRECIOUS_METALS_KEYWORDS = [
    "gold", "silver", "platinum", "palladium", "copper",
    "bullion", "XAU", "XAG", "COMEX", "precious metals",
    "safe haven", "gold futures", "silver futures",
    "gold price", "silver price", "mint", "troy ounce",
]

OIL_GAS_KEYWORDS = [
    "oil", "crude", "WTI", "Brent", "OPEC", "OPEC+",
    "natural gas", "LNG", "petroleum", "refinery",
    "energy prices", "oil futures", "barrel", "shale",
    "drilling", "pipeline", "Saudi Aramco", "EIA",
]

ALL_KEYWORDS = PRECIOUS_METALS_KEYWORDS + OIL_GAS_KEYWORDS

# Combined query string for NewsAPI
NEWSAPI_QUERY = (
    "gold OR silver OR platinum OR palladium OR "
    "\"oil price\" OR \"crude oil\" OR WTI OR Brent OR OPEC OR "
    "\"natural gas\" OR \"precious metals\""
)

# X/Twitter search query
TWITTER_QUERY = (
    "(gold OR silver OR platinum OR palladium OR "
    "\"oil price\" OR WTI OR Brent OR OPEC OR \"natural gas\") "
    "lang:en -is:retweet"
)

# ---------------------------------------------------------------------------
# RSS Feed Sources
# ---------------------------------------------------------------------------
@dataclass
class RSSSource:
    name: str
    url: str
    tier: SourceTier


RSS_SOURCES: list[RSSSource] = [
    # Tier 1 — Official / Exchange
    RSSSource("COMEX CME Group",         "https://www.cmegroup.com/rss/market-data.xml",                          SourceTier.TIER_1_EXCHANGE),
    RSSSource("EIA Energy",              "https://www.eia.gov/rss/news.xml",                                       SourceTier.TIER_1_EXCHANGE),
    RSSSource("World Gold Council",      "https://www.gold.org/rss.xml",                                           SourceTier.TIER_1_EXCHANGE),
    RSSSource("Federal Reserve",         "https://www.federalreserve.gov/feeds/press_all.xml",                     SourceTier.TIER_1_EXCHANGE),
    RSSSource("ECB Press",               "https://www.ecb.europa.eu/rss/press.html",                               SourceTier.TIER_1_EXCHANGE),
    RSSSource("LBMA",                    "https://www.lbma.org.uk/rss",                                            SourceTier.TIER_1_EXCHANGE),

    # Tier 2 — Wire services
    RSSSource("Reuters Business",        "https://feeds.reuters.com/reuters/businessNews",                          SourceTier.TIER_2_WIRE),
    RSSSource("Reuters Commodities",     "https://feeds.reuters.com/reuters/commoditiesNews",                       SourceTier.TIER_2_WIRE),
    RSSSource("AP Business",             "https://feeds.apnews.com/rss/apf-business",                              SourceTier.TIER_2_WIRE),
    RSSSource("Bloomberg Markets",       "https://feeds.bloomberg.com/markets/news.rss",                           SourceTier.TIER_2_WIRE),

    # Tier 3 — Financial press
    RSSSource("Financial Times",         "https://www.ft.com/rss/home",                                            SourceTier.TIER_3_FINANCIAL_PRESS),
    RSSSource("WSJ Markets",             "https://feeds.a.dj.com/rss/RSSMarketsMain.xml",                          SourceTier.TIER_3_FINANCIAL_PRESS),
    RSSSource("NYT Business",            "https://rss.nytimes.com/services/xml/rss/nyt/Business.xml",              SourceTier.TIER_3_FINANCIAL_PRESS),
    RSSSource("NYT Economy",             "https://rss.nytimes.com/services/xml/rss/nyt/Economy.xml",               SourceTier.TIER_3_FINANCIAL_PRESS),
    RSSSource("CNBC Economy",            "https://www.cnbc.com/id/20910258/device/rss/rss.html",                   SourceTier.TIER_3_FINANCIAL_PRESS),
    RSSSource("CNBC Energy",             "https://www.cnbc.com/id/10000103/device/rss/rss.html",                   SourceTier.TIER_3_FINANCIAL_PRESS),
    RSSSource("MarketWatch",             "https://feeds.content.dowjones.io/public/rss/mw_realtimeheadlines",      SourceTier.TIER_3_FINANCIAL_PRESS),
    RSSSource("Kitco News",              "https://www.kitco.com/rss/kitconewsrss.xml",                             SourceTier.TIER_3_FINANCIAL_PRESS),
    RSSSource("OilPrice.com",            "https://oilprice.com/rss/main",                                          SourceTier.TIER_3_FINANCIAL_PRESS),
    RSSSource("Investing.com Commodities","https://www.investing.com/rss/news_25.rss",                             SourceTier.TIER_3_FINANCIAL_PRESS),

    # Tier 4 — General media
    RSSSource("BBC Business",            "https://feeds.bbci.co.uk/news/business/rss.xml",                         SourceTier.TIER_4_GENERAL_MEDIA),
    RSSSource("Guardian Business",       "https://www.theguardian.com/business/rss",                               SourceTier.TIER_4_GENERAL_MEDIA),
    RSSSource("The Economist Finance",   "https://www.economist.com/finance-and-economics/rss.xml",                SourceTier.TIER_4_GENERAL_MEDIA),
    RSSSource("Zero Hedge",              "https://feeds.feedburner.com/zerohedge/feed",                             SourceTier.TIER_4_GENERAL_MEDIA),
]

# ---------------------------------------------------------------------------
# Fetch settings
# ---------------------------------------------------------------------------
FETCH_TIMEOUT_SECONDS: int = 15
MAX_ARTICLES_PER_SOURCE: int = 30
NEWSAPI_PAGE_SIZE: int = 50
TWITTER_MAX_RESULTS: int = 100
TWITTER_INFLUENCER_ACCOUNTS: list[str] = [
    "zerohedge", "KitcoNews", "ScottMinerd", "LynAldenContact",
    "RealVision", "OilPrice_com", "GoldmanSachs", "jpmorgan",
]

# ---------------------------------------------------------------------------
# Scoring thresholds → Signal
# ---------------------------------------------------------------------------
STRONG_SIGNAL_THRESHOLD: float = 0.35
SIGNAL_THRESHOLD: float = 0.12

# ---------------------------------------------------------------------------
# Display settings
# ---------------------------------------------------------------------------
MAX_DISPLAY_ITEMS: int = 20
