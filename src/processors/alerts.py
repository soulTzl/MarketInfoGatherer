"""
Alert system for strong trading signals.

Channels supported:
  - Discord webhook
  - Slack webhook
  - Desktop notification (via plyer — cross-platform)

Signal state is persisted to disk so alerts only fire on signal *changes*,
preventing spam on repeated runs.
"""
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import aiohttp

from src.models.news_item import Asset, Signal
from src.scrapers.price_fetcher import PriceData

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config (from environment)
# ---------------------------------------------------------------------------
DISCORD_WEBHOOK_URL: str = os.getenv("DISCORD_WEBHOOK_URL", "")
SLACK_WEBHOOK_URL: str = os.getenv("SLACK_WEBHOOK_URL", "")
ALERT_MIN_SIGNAL: set[Signal] = {Signal.STRONG_LONG, Signal.LONG, Signal.SHORT, Signal.STRONG_SHORT}

STATE_FILE = Path(__file__).parent.parent.parent / "signal_state.json"

# Signal strength ordering for change detection
SIGNAL_RANK = {
    Signal.STRONG_SHORT: -2,
    Signal.SHORT: -1,
    Signal.NEUTRAL: 0,
    Signal.LONG: 1,
    Signal.STRONG_LONG: 2,
}


# ---------------------------------------------------------------------------
# State persistence
# ---------------------------------------------------------------------------

def _load_state() -> dict[str, str]:
    """Returns {asset_value: signal_value}"""
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:
            pass
    return {}


def _save_state(state: dict[str, str]):
    try:
        STATE_FILE.write_text(json.dumps(state, indent=2))
    except Exception as exc:
        logger.warning("Could not save signal state: %s", exc)


def _has_signal_changed(asset: Asset, new_signal: Signal, state: dict[str, str]) -> bool:
    prev_value = state.get(asset.value)
    if prev_value is None:
        # First run — only alert on strong signals
        return new_signal in {Signal.STRONG_LONG, Signal.STRONG_SHORT}
    return prev_value != new_signal.value


# ---------------------------------------------------------------------------
# Alert formatters
# ---------------------------------------------------------------------------

SIGNAL_EMOJI = {
    Signal.STRONG_LONG:  ":rocket:",
    Signal.LONG:         ":chart_with_upwards_trend:",
    Signal.NEUTRAL:      ":white_circle:",
    Signal.SHORT:        ":chart_with_downtrending:",
    Signal.STRONG_SHORT: ":red_circle:",
}

ASSET_DISPLAY = {
    Asset.GOLD:        "Gold (XAU/USD)",
    Asset.SILVER:      "Silver (XAG/USD)",
    Asset.PLATINUM:    "Platinum (XPT/USD)",
    Asset.PALLADIUM:   "Palladium (XPD/USD)",
    Asset.COPPER:      "Copper",
    Asset.OIL_WTI:     "Crude Oil WTI",
    Asset.OIL_BRENT:   "Crude Oil Brent",
    Asset.NATURAL_GAS: "Natural Gas",
}


def _build_discord_payload(sig: dict, price: Optional[PriceData]) -> dict:
    asset: Asset = sig["asset"]
    signal: Signal = sig["signal"]
    emoji = SIGNAL_EMOJI.get(signal, "")
    asset_name = ASSET_DISPLAY.get(asset, asset.value.upper())
    score = sig["score"]
    confidence = sig["confidence"] * 100
    bull, bear, neut = sig["bullish_count"], sig["bearish_count"], sig["neutral_count"]
    now = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    color_map = {
        Signal.STRONG_LONG:  0x00FF00,  # bright green
        Signal.LONG:         0x00CC00,
        Signal.NEUTRAL:      0xFFFF00,
        Signal.SHORT:        0xFF4444,
        Signal.STRONG_SHORT: 0xFF0000,
    }
    color = color_map.get(signal, 0xCCCCCC)

    price_line = ""
    if price:
        chg = price.change_str
        price_line = f"\n**Price:** ${price.price:,.2f} {price.unit}  |  Change: {chg}"

    top_headlines = "\n".join(
        f"> • {item.title[:100]}" for item in sig.get("top_items", [])[:3]
    )

    embed = {
        "title": f"{emoji} {asset_name} — {signal.value}",
        "description": (
            f"**Score:** {score:+.4f}   **Confidence:** {confidence:.0f}%\n"
            f"**Sentiment:** {bull} bull / {bear} bear / {neut} neutral\n"
            f"**Articles analyzed:** {sig['total_articles']}"
            f"{price_line}"
        ),
        "color": color,
        "fields": [
            {"name": "Top Headlines", "value": top_headlines or "N/A", "inline": False}
        ],
        "footer": {"text": f"MarketInfoGatherer | {now}"},
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
    }
    return {"embeds": [embed]}


def _build_slack_payload(sig: dict, price: Optional[PriceData]) -> dict:
    asset: Asset = sig["asset"]
    signal: Signal = sig["signal"]
    asset_name = ASSET_DISPLAY.get(asset, asset.value.upper())
    score = sig["score"]
    confidence = sig["confidence"] * 100
    now = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    price_line = ""
    if price:
        price_line = f"  |  *Price:* ${price.price:,.2f}  ({price.change_str})"

    top = " | ".join(item.title[:60] for item in sig.get("top_items", [])[:2])

    text = (
        f"*{asset_name} — {signal.value}*{price_line}\n"
        f"Score: `{score:+.4f}` | Confidence: `{confidence:.0f}%` | "
        f"Bull/Bear: `{sig['bullish_count']}/{sig['bearish_count']}`\n"
        f">{top}\n"
        f"_{now}_"
    )
    return {"text": text}


# ---------------------------------------------------------------------------
# Desktop notification
# ---------------------------------------------------------------------------

def _send_desktop_notification(sig: dict, price: Optional[PriceData]):
    try:
        from plyer import notification
        asset_name = ASSET_DISPLAY.get(sig["asset"], sig["asset"].value)
        signal: Signal = sig["signal"]
        price_line = f" @ ${price.price:,.2f}" if price else ""
        notification.notify(
            title=f"MarketInfoGatherer: {signal.value}",
            message=f"{asset_name}{price_line}  |  Confidence: {sig['confidence']*100:.0f}%",
            app_name="MarketInfoGatherer",
            timeout=10,
        )
    except ImportError:
        logger.debug("plyer not installed — desktop notifications disabled")
    except Exception as exc:
        logger.warning("Desktop notification failed: %s", exc)


# ---------------------------------------------------------------------------
# HTTP send helpers
# ---------------------------------------------------------------------------

async def _post_webhook(session: aiohttp.ClientSession, url: str, payload: dict, name: str):
    try:
        async with session.post(
            url, json=payload,
            timeout=aiohttp.ClientTimeout(total=10)
        ) as resp:
            if resp.status not in (200, 204):
                body = await resp.text()
                logger.warning("%s webhook returned %d: %s", name, resp.status, body[:200])
            else:
                logger.info("%s alert sent", name)
    except Exception as exc:
        logger.warning("%s webhook error: %s", name, exc)


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

async def fire_alerts(
    signals: list[dict],
    prices: dict[Asset, PriceData],
    force: bool = False,
) -> list[Asset]:
    """
    Check each signal for alert-worthy changes and fire configured channels.

    Args:
        signals: list of signal dicts from ranker.aggregate_signal()
        prices: live price data per asset
        force: if True, send alerts regardless of state (useful for testing)

    Returns:
        list of assets that triggered alerts
    """
    state = _load_state()
    new_state = dict(state)
    triggered: list[Asset] = []
    alert_sigs: list[tuple[dict, Optional[PriceData]]] = []

    for sig in signals:
        asset: Asset = sig["asset"]
        signal: Signal = sig["signal"]

        if signal not in ALERT_MIN_SIGNAL:
            new_state[asset.value] = signal.value
            continue

        if force or _has_signal_changed(asset, signal, state):
            price = prices.get(asset)
            alert_sigs.append((sig, price))
            triggered.append(asset)

        new_state[asset.value] = signal.value

    _save_state(new_state)

    if not alert_sigs:
        return triggered

    # Send all webhooks concurrently
    async with aiohttp.ClientSession() as session:
        tasks = []
        for sig, price in alert_sigs:
            if DISCORD_WEBHOOK_URL:
                payload = _build_discord_payload(sig, price)
                tasks.append(_post_webhook(session, DISCORD_WEBHOOK_URL, payload, "Discord"))
            if SLACK_WEBHOOK_URL:
                payload = _build_slack_payload(sig, price)
                tasks.append(_post_webhook(session, SLACK_WEBHOOK_URL, payload, "Slack"))

        if tasks:
            await asyncio.gather(*tasks)

    # Desktop notifications (sync, fire for each)
    for sig, price in alert_sigs:
        _send_desktop_notification(sig, price)

    return triggered


import asyncio
