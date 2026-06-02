"""
Live spot price fetcher via Alpha Vantage.
Requires ALPHA_VANTAGE_KEY in environment.

Endpoints used:
  - Precious metals: CURRENCY_EXCHANGE_RATE (XAU, XAG, XPT, XPD → USD)
  - Energy: WTI, BRENT, NATURAL_GAS commodity functions
  - Copper: COPPER commodity function

Free tier: 25 requests/day, 5/minute. All asset fetches run in parallel.
"""
import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import aiohttp

from src.config import ALPHA_VANTAGE_KEY, FETCH_TIMEOUT_SECONDS
from src.models.news_item import Asset

logger = logging.getLogger(__name__)

AV_BASE = "https://www.alphavantage.co/query"


@dataclass
class PriceData:
    asset: Asset
    price: float               # Current price in USD
    prev_close: Optional[float]  # Previous close / reference price
    currency: str = "USD"
    unit: str = ""             # e.g. "per troy oz", "per barrel", "per MMBtu"
    fetched_at: datetime = None

    def __post_init__(self):
        if self.fetched_at is None:
            self.fetched_at = datetime.now(tz=timezone.utc)

    @property
    def change_pct(self) -> Optional[float]:
        if self.prev_close and self.prev_close != 0:
            return (self.price - self.prev_close) / self.prev_close * 100.0
        return None

    @property
    def change_str(self) -> str:
        pct = self.change_pct
        if pct is None:
            return "N/A"
        sign = "+" if pct >= 0 else ""
        return f"{sign}{pct:.2f}%"


# ---------------------------------------------------------------------------
# Fetcher helpers
# ---------------------------------------------------------------------------

async def _fetch_forex_rate(
    session: aiohttp.ClientSession, from_currency: str, asset: Asset, unit: str
) -> Optional[PriceData]:
    """Fetch metal spot via CURRENCY_EXCHANGE_RATE endpoint."""
    params = {
        "function": "CURRENCY_EXCHANGE_RATE",
        "from_currency": from_currency,
        "to_currency": "USD",
        "apikey": ALPHA_VANTAGE_KEY,
    }
    try:
        async with session.get(
            AV_BASE, params=params,
            timeout=aiohttp.ClientTimeout(total=FETCH_TIMEOUT_SECONDS)
        ) as resp:
            data = await resp.json()

        rate_data = data.get("Realtime Currency Exchange Rate", {})
        if not rate_data:
            logger.warning("Alpha Vantage: no data for %s", from_currency)
            return None

        price = float(rate_data.get("5. Exchange Rate", 0))
        bid = float(rate_data.get("8. Bid Price", 0) or 0)
        ask = float(rate_data.get("9. Ask Price", 0) or 0)
        prev_close = ((bid + ask) / 2) if bid and ask else None

        return PriceData(asset=asset, price=price, prev_close=prev_close, unit=unit)

    except Exception as exc:
        logger.warning("Alpha Vantage forex %s error: %s", from_currency, exc)
        return None


async def _fetch_commodity(
    session: aiohttp.ClientSession, function: str, asset: Asset, unit: str
) -> Optional[PriceData]:
    """Fetch energy/commodity price — returns latest daily value."""
    params = {
        "function": function,
        "interval": "daily",
        "apikey": ALPHA_VANTAGE_KEY,
    }
    try:
        async with session.get(
            AV_BASE, params=params,
            timeout=aiohttp.ClientTimeout(total=FETCH_TIMEOUT_SECONDS)
        ) as resp:
            data = await resp.json()

        series = data.get("data", [])
        if len(series) < 1:
            logger.warning("Alpha Vantage: empty series for %s", function)
            return None

        latest = series[0]
        prev = series[1] if len(series) > 1 else None

        price = float(latest.get("value", 0) or 0)
        prev_close = float(prev.get("value", 0) or 0) if prev else None

        return PriceData(asset=asset, price=price, prev_close=prev_close, unit=unit)

    except Exception as exc:
        logger.warning("Alpha Vantage commodity %s error: %s", function, exc)
        return None


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

async def fetch_prices() -> dict[Asset, PriceData]:
    """
    Fetch all tracked asset prices concurrently.
    Returns a dict of Asset → PriceData.
    Missing prices are omitted from the result.
    """
    if not ALPHA_VANTAGE_KEY:
        logger.warning("ALPHA_VANTAGE_KEY not set — skipping price fetch")
        return {}

    async with aiohttp.ClientSession() as session:
        tasks = [
            _fetch_forex_rate(session, "XAU", Asset.GOLD,      "per troy oz"),
            _fetch_forex_rate(session, "XAG", Asset.SILVER,    "per troy oz"),
            _fetch_forex_rate(session, "XPT", Asset.PLATINUM,  "per troy oz"),
            _fetch_forex_rate(session, "XPD", Asset.PALLADIUM, "per troy oz"),
            _fetch_commodity(session,  "WTI",         Asset.OIL_WTI,     "per barrel"),
            _fetch_commodity(session,  "BRENT",        Asset.OIL_BRENT,   "per barrel"),
            _fetch_commodity(session,  "NATURAL_GAS",  Asset.NATURAL_GAS, "per MMBtu"),
            _fetch_commodity(session,  "COPPER",       Asset.COPPER,      "per lb"),
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    prices: dict[Asset, PriceData] = {}
    for result in results:
        if isinstance(result, PriceData):
            prices[result.asset] = result
        elif isinstance(result, Exception):
            logger.warning("Price fetch error: %s", result)

    logger.info("Prices fetched: %d assets", len(prices))
    return prices
