"""
X (Twitter) scraper via Twitter API v2.
Requires TWITTER_BEARER_TOKEN in environment.
Docs: https://developer.twitter.com/en/docs/twitter-api
"""
import logging
from datetime import datetime, timezone, timedelta

import aiohttp

from src.config import (
    TWITTER_BEARER_TOKEN, TWITTER_QUERY, TWITTER_MAX_RESULTS,
    TWITTER_INFLUENCER_ACCOUNTS, FETCH_TIMEOUT_SECONDS
)
from src.models.news_item import NewsItem, SourceTier, Asset
from src.scrapers.rss_scraper import detect_assets, is_relevant

logger = logging.getLogger(__name__)

TWITTER_SEARCH_URL = "https://api.twitter.com/2/tweets/search/recent"
TWITTER_USER_LOOKUP = "https://api.twitter.com/2/users/by"


def _parse_twitter_date(date_str: str) -> datetime:
    try:
        return datetime.fromisoformat(date_str.replace("Z", "+00:00"))
    except Exception:
        return datetime.now(tz=timezone.utc)


def _build_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {TWITTER_BEARER_TOKEN}"}


async def _resolve_user_ids(
    session: aiohttp.ClientSession, usernames: list[str]
) -> dict[str, str]:
    """Returns {username: user_id}."""
    if not usernames:
        return {}
    params = {"usernames": ",".join(usernames), "user.fields": "id,name"}
    try:
        async with session.get(
            TWITTER_USER_LOOKUP,
            params=params,
            headers=_build_headers(),
            timeout=aiohttp.ClientTimeout(total=FETCH_TIMEOUT_SECONDS),
        ) as resp:
            data = await resp.json()
        return {u["username"].lower(): u["id"] for u in data.get("data", [])}
    except Exception as exc:
        logger.warning("Twitter user lookup failed: %s", exc)
        return {}


async def _search_tweets(
    session: aiohttp.ClientSession,
    query: str,
    max_results: int = 100,
) -> list[dict]:
    params = {
        "query": query,
        "max_results": min(max_results, 100),
        "tweet.fields": "created_at,author_id,public_metrics,context_annotations",
        "expansions": "author_id",
        "user.fields": "name,username,verified,public_metrics",
        "start_time": (datetime.now(tz=timezone.utc) - timedelta(hours=6)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
    }
    try:
        async with session.get(
            TWITTER_SEARCH_URL,
            params=params,
            headers=_build_headers(),
            timeout=aiohttp.ClientTimeout(total=FETCH_TIMEOUT_SECONDS),
        ) as resp:
            if resp.status == 429:
                logger.warning("Twitter rate limit hit")
                return []
            if resp.status != 200:
                body = await resp.text()
                logger.warning("Twitter API %d: %s", resp.status, body[:200])
                return []
            return (await resp.json()).get("data", [])
    except Exception as exc:
        logger.error("Twitter search failed: %s", exc)
        return []


def _influencer_boost(author_id: str, user_map: dict[str, str]) -> float:
    """Returns 1.2 if author is a known influencer, else 1.0."""
    influencer_ids = set(user_map.values())
    return 1.2 if author_id in influencer_ids else 1.0


async def fetch_twitter() -> list[NewsItem]:
    if not TWITTER_BEARER_TOKEN:
        logger.warning("TWITTER_BEARER_TOKEN not set — skipping Twitter")
        return []

    async with aiohttp.ClientSession() as session:
        user_map = await _resolve_user_ids(session, TWITTER_INFLUENCER_ACCOUNTS)
        tweets = await _search_tweets(session, TWITTER_QUERY, TWITTER_MAX_RESULTS)

    items: list[NewsItem] = []
    for tweet in tweets:
        text = tweet.get("text", "").strip()
        if not is_relevant(text, ""):
            continue

        tweet_id = tweet.get("id", "")
        author_id = tweet.get("author_id", "")
        created_at = _parse_twitter_date(tweet.get("created_at", ""))
        assets = detect_assets(text)

        metrics = tweet.get("public_metrics", {})
        engagement = (
            metrics.get("retweet_count", 0) * 2
            + metrics.get("like_count", 0)
            + metrics.get("quote_count", 0) * 3
            + metrics.get("reply_count", 0)
        )
        # Encode influencer + engagement into raw_data for scorer
        boost = _influencer_boost(author_id, user_map)

        items.append(NewsItem(
            title=text[:200],
            content=text,
            url=f"https://twitter.com/i/web/status/{tweet_id}",
            source_name="X (Twitter)",
            source_tier=SourceTier.TIER_5_SOCIAL,
            published_at=created_at,
            assets=assets,
            raw_data={
                "tweet_id": tweet_id,
                "author_id": author_id,
                "engagement": engagement,
                "influencer_boost": boost,
            },
        ))

    logger.info("Twitter: fetched %d relevant tweets", len(items))
    return items
