"""
NewsAPI scraper — fetches articles from 80,000+ sources.
Requires NEWSAPI_KEY in environment.
Docs: https://newsapi.org/docs
"""
import logging
from datetime import datetime, timezone, timedelta
from typing import Optional

import aiohttp

from src.config import (
    NEWSAPI_KEY, NEWSAPI_QUERY, NEWSAPI_PAGE_SIZE, FETCH_TIMEOUT_SECONDS
)
from src.models.news_item import NewsItem, SourceTier
from src.scrapers.rss_scraper import detect_assets

logger = logging.getLogger(__name__)

# Map known NewsAPI source domains → tiers
DOMAIN_TIER_MAP: dict[str, SourceTier] = {
    "reuters.com":          SourceTier.TIER_2_WIRE,
    "apnews.com":           SourceTier.TIER_2_WIRE,
    "bloomberg.com":        SourceTier.TIER_2_WIRE,
    "ft.com":               SourceTier.TIER_3_FINANCIAL_PRESS,
    "wsj.com":              SourceTier.TIER_3_FINANCIAL_PRESS,
    "nytimes.com":          SourceTier.TIER_3_FINANCIAL_PRESS,
    "cnbc.com":             SourceTier.TIER_3_FINANCIAL_PRESS,
    "marketwatch.com":      SourceTier.TIER_3_FINANCIAL_PRESS,
    "kitco.com":            SourceTier.TIER_3_FINANCIAL_PRESS,
    "oilprice.com":         SourceTier.TIER_3_FINANCIAL_PRESS,
    "investing.com":        SourceTier.TIER_3_FINANCIAL_PRESS,
    "bbc.co.uk":            SourceTier.TIER_4_GENERAL_MEDIA,
    "bbc.com":              SourceTier.TIER_4_GENERAL_MEDIA,
    "theguardian.com":      SourceTier.TIER_4_GENERAL_MEDIA,
    "economist.com":        SourceTier.TIER_4_GENERAL_MEDIA,
    "zerohedge.com":        SourceTier.TIER_4_GENERAL_MEDIA,
}

NEWSAPI_BASE = "https://newsapi.org/v2/everything"


def _tier_from_url(url: str) -> SourceTier:
    for domain, tier in DOMAIN_TIER_MAP.items():
        if domain in url:
            return tier
    return SourceTier.TIER_4_GENERAL_MEDIA


def _parse_newsapi_date(date_str: Optional[str]) -> datetime:
    if not date_str:
        return datetime.now(tz=timezone.utc)
    try:
        return datetime.fromisoformat(date_str.replace("Z", "+00:00"))
    except Exception:
        return datetime.now(tz=timezone.utc)


async def fetch_newsapi(session: aiohttp.ClientSession | None = None) -> list[NewsItem]:
    if session is None:
        async with aiohttp.ClientSession() as _session:
            return await fetch_newsapi(_session)

    if not NEWSAPI_KEY:
        logger.warning("NEWSAPI_KEY not set — skipping NewsAPI")
        return []

    params = {
        "q": NEWSAPI_QUERY,
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": NEWSAPI_PAGE_SIZE,
        "from": (datetime.now(tz=timezone.utc) - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "apiKey": NEWSAPI_KEY,
    }

    items: list[NewsItem] = []
    try:
        async with session.get(
            NEWSAPI_BASE,
            params=params,
            timeout=aiohttp.ClientTimeout(total=FETCH_TIMEOUT_SECONDS),
        ) as resp:
            data = await resp.json()

        if data.get("status") != "ok":
            logger.error("NewsAPI error: %s", data.get("message", "unknown"))
            return []

        for article in data.get("articles", []):
            url = article.get("url", "")
            title = (article.get("title") or "").strip()
            content = (article.get("description") or article.get("content") or "").strip()
            source_name = article.get("source", {}).get("name", "Unknown")
            published_at = _parse_newsapi_date(article.get("publishedAt"))
            tier = _tier_from_url(url)
            assets = detect_assets(title + " " + content)

            if not title:
                continue

            items.append(NewsItem(
                title=title,
                content=content,
                url=url,
                source_name=f"NewsAPI/{source_name}",
                source_tier=tier,
                published_at=published_at,
                assets=assets,
                author=article.get("author"),
                raw_data={"source": "newsapi"},
            ))

    except Exception as exc:
        logger.error("NewsAPI fetch failed: %s", exc)

    logger.info("NewsAPI: fetched %d articles", len(items))
    return items
