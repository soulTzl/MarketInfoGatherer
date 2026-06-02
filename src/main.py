"""
MarketInfoGatherer — Main entry point.
Fetches news from all sources, analyzes sentiment, ranks articles,
and outputs trading signals for precious metals and oil/gas.

Usage:
    python -m src.main
    python -m src.main --assets gold silver oil_wti
    python -m src.main --loop --interval 300
    python -m src.main --json          # Output signals as JSON
"""
import argparse
import asyncio
import json
import logging
import sys
from datetime import datetime, timezone

from src.config import MAX_DISPLAY_ITEMS
from src.models.news_item import Asset, NewsItem
from src.processors.alerts import fire_alerts
from src.processors.display import (
    console,
    print_asset_deep_dive,
    print_header,
    print_news_feed,
    print_signal_summary,
)
from src.processors.ranker import aggregate_signal, deduplicate, rank
from src.processors.sentiment import analyze_batch
from src.scrapers.newsapi_scraper import fetch_newsapi
from src.scrapers.price_fetcher import PriceData, fetch_prices
from src.scrapers.rss_scraper import fetch_all_rss
from src.scrapers.twitter_scraper import fetch_twitter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)

# Assets to track and report on
TRACKED_ASSETS = [
    Asset.GOLD,
    Asset.SILVER,
    Asset.PLATINUM,
    Asset.PALLADIUM,
    Asset.OIL_WTI,
    Asset.OIL_BRENT,
    Asset.NATURAL_GAS,
]

ASSET_NAME_MAP = {
    "gold":        Asset.GOLD,
    "silver":      Asset.SILVER,
    "platinum":    Asset.PLATINUM,
    "palladium":   Asset.PALLADIUM,
    "copper":      Asset.COPPER,
    "oil_wti":     Asset.OIL_WTI,
    "wti":         Asset.OIL_WTI,
    "oil_brent":   Asset.OIL_BRENT,
    "brent":       Asset.OIL_BRENT,
    "natural_gas": Asset.NATURAL_GAS,
    "gas":         Asset.NATURAL_GAS,
}


async def gather_all(assets: list[Asset]) -> tuple[list[NewsItem], dict[Asset, PriceData]]:
    """Fetch news from all sources and live prices concurrently."""
    news_results, prices = await asyncio.gather(
        asyncio.gather(
            fetch_all_rss(),
            fetch_newsapi(),
            fetch_twitter(),
            return_exceptions=True,
        ),
        fetch_prices(),
        return_exceptions=False,
    )

    all_items: list[NewsItem] = []
    for result in news_results:
        if isinstance(result, list):
            all_items.extend(result)
        elif isinstance(result, Exception):
            logger.error("News source error: %s", result)

    return all_items, prices


def run_pipeline(
    assets: list[Asset],
    enable_alerts: bool = False,
    force_alerts: bool = False,
) -> tuple[list[NewsItem], list[dict], dict[Asset, PriceData]]:
    """Full pipeline: fetch → deduplicate → sentiment → rank → signal → [alert]."""
    raw_items, prices = asyncio.run(gather_all(assets))
    logger.info("Total raw articles: %d | Prices: %d assets", len(raw_items), len(prices))

    unique_items = deduplicate(raw_items)
    analyzed_items = analyze_batch(unique_items)
    ranked_items = rank(analyzed_items)

    signals = [aggregate_signal(ranked_items, asset) for asset in assets]

    if enable_alerts:
        triggered = asyncio.run(fire_alerts(signals, prices, force=force_alerts))
        if triggered:
            logger.info("Alerts fired for: %s", [a.value for a in triggered])

    return ranked_items, signals, prices


def output_json(ranked_items: list[NewsItem], signals: list[dict], prices: dict[Asset, PriceData]):
    """Emit structured JSON to stdout."""
    def serialize_item(item: NewsItem) -> dict:
        return {
            "title": item.title,
            "url": item.url,
            "source": item.source_name,
            "tier": item.source_tier.value,
            "published_at": item.published_at.isoformat(),
            "assets": [a.value for a in item.assets],
            "sentiment_score": item.sentiment_score,
            "quality_score": item.quality_score,
            "sentiment": item.sentiment.name if item.sentiment else None,
        }

    def serialize_price(pd: PriceData) -> dict:
        return {
            "price": pd.price,
            "prev_close": pd.prev_close,
            "change_pct": pd.change_pct,
            "currency": pd.currency,
            "unit": pd.unit,
            "fetched_at": pd.fetched_at.isoformat(),
        }

    output = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "signals": [
            {
                "asset": s["asset"].value,
                "signal": s["signal"].value,
                "score": s["score"],
                "confidence": s["confidence"],
                "bullish_count": s["bullish_count"],
                "bearish_count": s["bearish_count"],
                "neutral_count": s["neutral_count"],
                "total_articles": s["total_articles"],
                "price": serialize_price(prices[s["asset"]]) if s["asset"] in prices else None,
                "top_items": [serialize_item(i) for i in s["top_items"]],
            }
            for s in signals
        ],
        "articles": [serialize_item(i) for i in ranked_items[:50]],
        "prices": {a.value: serialize_price(pd) for a, pd in prices.items()},
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(
        description="Market News Intelligence — precious metals & oil/gas trading signals"
    )
    parser.add_argument(
        "--assets",
        nargs="+",
        metavar="ASSET",
        help=f"Assets to track. Choices: {', '.join(ASSET_NAME_MAP.keys())}",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON to stdout instead of rich terminal display",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Run continuously on a timer",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=300,
        help="Refresh interval in seconds when --loop is active (default: 300)",
    )
    parser.add_argument(
        "--deep-dive",
        nargs="*",
        metavar="ASSET",
        help="Show detailed breakdown for specified assets (default: all tracked)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=MAX_DISPLAY_ITEMS,
        help=f"Number of articles to display (default: {MAX_DISPLAY_ITEMS})",
    )
    parser.add_argument(
        "--alerts",
        action="store_true",
        help="Enable alerts (Discord/Slack/desktop) when signal changes",
    )
    parser.add_argument(
        "--force-alerts",
        action="store_true",
        help="Force-send alerts regardless of previous signal state (useful for testing)",
    )
    args = parser.parse_args()

    # Resolve assets
    if args.assets:
        assets = []
        for name in args.assets:
            asset = ASSET_NAME_MAP.get(name.lower())
            if not asset:
                console.print(f"[red]Unknown asset: {name!r}[/red]")
                sys.exit(1)
            assets.append(asset)
    else:
        assets = TRACKED_ASSETS

    # Resolve deep-dive assets
    deep_dive_assets = set()
    if args.deep_dive is not None:
        if args.deep_dive:
            for name in args.deep_dive:
                asset = ASSET_NAME_MAP.get(name.lower())
                if asset:
                    deep_dive_assets.add(asset)
        else:
            deep_dive_assets = set(assets)

    def run_once():
        ranked_items, signals, prices = run_pipeline(
            assets,
            enable_alerts=args.alerts or args.force_alerts,
            force_alerts=args.force_alerts,
        )

        if args.json:
            output_json(ranked_items, signals, prices)
            return

        print_header()
        print_signal_summary(signals, prices)
        print_news_feed(ranked_items, max_items=args.top)

        for sig in signals:
            if sig["asset"] in deep_dive_assets:
                print_asset_deep_dive(sig, prices.get(sig["asset"]))

    if args.loop:
        import time
        console.print(f"[cyan]Running in loop mode — refreshing every {args.interval}s[/cyan]")
        while True:
            run_once()
            time.sleep(args.interval)
    else:
        run_once()


if __name__ == "__main__":
    main()
