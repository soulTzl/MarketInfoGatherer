"""
Async RSS/Atom feed scraper.
Fetches all configured RSS sources concurrently and returns NewsItem objects.
"""
import asyncio
import logging
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Optional

import aiohttp
import feedparser

from src.config import RSS_SOURCES, FETCH_TIMEOUT_SECONDS, MAX_ARTICLES_PER_SOURCE, ALL_KEYWORDS
from src.models.news_item import NewsItem, SourceTier, Asset

logger = logging.getLogger(__name__)

ASSET_KEYWORD_MAP: dict[Asset, list[str]] = {
    Asset.GOLD:         ["gold", "xau", "bullion", "gold futures", "gold price", "troy ounce", "gold mine"],
    Asset.SILVER:       ["silver", "xag", "silver futures", "silver price"],
    Asset.PLATINUM:     ["platinum"],
    Asset.PALLADIUM:    ["palladium"],
    Asset.COPPER:       ["copper"],
    Asset.OIL_WTI:      ["wti", "west texas", "crude oil", "oil price", "oil futures"],
    Asset.OIL_BRENT:    ["brent", "brent crude"],
    Asset.NATURAL_GAS:  ["natural gas", "lng", "gas price"],
    Asset.PRECIOUS_METALS: ["precious metals", "comex", "lbma", "bullion", "mint"],
    Asset.OIL_GAS:      ["opec", "petroleum", "refinery", "barrel", "shale", "drilling", "pipeline", "eia"],
}


def detect_assets(text: str) -> list[Asset]:
    text_lower = text.lower()
    found: list[Asset] = []
    for asset, keywords in ASSET_KEYWORD_MAP.items():
        if any(kw in text_lower for kw in keywords):
            found.append(asset)
    return found or [Asset.PRECIOUS_METALS]  # default fallback


def is_relevant(title: str, summary: str) -> bool:
    combined = (title + " " + summary).lower()
    return any(kw.lower() in combined for kw in ALL_KEYWORDS)


def parse_date(entry) -> datetime:
    """Try multiple feed date fields; fall back to now."""
    for field in ("published", "updated", "created"):
        raw = entry.get(field)
        if raw:
            try:
                return parsedate_to_datetime(raw)
            except Exception:
                pass
        parsed = entry.get(f"{field}_parsed")
        if parsed:
            try:
                import time as _time
                return datetime.fromtimestamp(_time.mktime(parsed), tz=timezone.utc)
            except Exception:
                pass
    return datetime.now(tz=timezone.utc)


async def fetch_feed(session: aiohttp.ClientSession, source) -> list[NewsItem]:
    """Fetch a single RSS source and return parsed NewsItem list."""
    items: list[NewsItem] = []
    try:
        async with session.get(
            source.url,
            timeout=aiohttp.ClientTimeout(total=FETCH_TIMEOUT_SECONDS),
            headers={"User-Agent": "MarketInfoGatherer/1.0 (financial research bot)"},
        ) as resp:
            text = await resp.text(errors="replace")

        feed = feedparser.parse(text)
        entries = feed.entries[:MAX_ARTICLES_PER_SOURCE]

        for entry in entries:
            title = entry.get("title", "").strip()
            summary = entry.get("summary", entry.get("description", "")).strip()
            url = entry.get("link", "")

            if not is_relevant(title, summary):
                continue

            published_at = parse_date(entry)
            assets = detect_assets(title + " " + summary)

            items.append(NewsItem(
                title=title,
                content=summary,
                url=url,
                source_name=source.name,
                source_tier=source.tier,
                published_at=published_at,
                assets=assets,
                author=entry.get("author"),
                raw_data={"feed_url": source.url},
            ))

    except asyncio.TimeoutError:
        logger.warning("Timeout fetching RSS: %s", source.name)
    except Exception as exc:
        logger.warning("Error fetching RSS %s: %s", source.name, exc)

    return items


async def fetch_all_rss() -> list[NewsItem]:
    """Fetch all configured RSS sources concurrently."""
    connector = aiohttp.TCPConnector(limit=20, ssl=False)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [fetch_feed(session, source) for source in RSS_SOURCES]
        results = await asyncio.gather(*tasks)

    all_items: list[NewsItem] = []
    for batch in results:
        all_items.extend(batch)

    logger.info("RSS: fetched %d relevant articles from %d sources", len(all_items), len(RSS_SOURCES))
    return all_items
