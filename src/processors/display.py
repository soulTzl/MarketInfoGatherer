"""
Rich terminal display for market signals and news feed.
"""
from datetime import datetime, timezone
from typing import Optional

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich.rule import Rule
from rich import box

from src.models.news_item import Asset, Signal, SourceTier, NewsItem
from src.scrapers.price_fetcher import PriceData

# Force UTF-8 output on Windows to avoid cp1252 encoding errors
console = Console(highlight=False)

SIGNAL_COLORS = {
    Signal.STRONG_LONG:  "bold bright_green",
    Signal.LONG:         "green",
    Signal.NEUTRAL:      "yellow",
    Signal.SHORT:        "red",
    Signal.STRONG_SHORT: "bold bright_red",
}

TIER_LABELS = {
    SourceTier.TIER_1_EXCHANGE:         "[T1]",
    SourceTier.TIER_2_WIRE:             "[T2]",
    SourceTier.TIER_3_FINANCIAL_PRESS:  "[T3]",
    SourceTier.TIER_4_GENERAL_MEDIA:    "[T4]",
    SourceTier.TIER_5_SOCIAL:           "[T5]",
}

ASSET_LABELS = {
    Asset.GOLD:            "GOLD  (XAU)",
    Asset.SILVER:          "SILVER (XAG)",
    Asset.PLATINUM:        "PLATINUM",
    Asset.PALLADIUM:       "PALLADIUM",
    Asset.COPPER:          "COPPER",
    Asset.OIL_WTI:         "CRUDE OIL (WTI)",
    Asset.OIL_BRENT:       "CRUDE OIL (Brent)",
    Asset.NATURAL_GAS:     "NATURAL GAS",
    Asset.PRECIOUS_METALS: "PRECIOUS METALS",
    Asset.OIL_GAS:         "OIL & GAS",
}


def _age_str(published_at: datetime) -> str:
    delta = datetime.now(tz=published_at.tzinfo) - published_at
    mins = int(delta.total_seconds() / 60)
    if mins < 60:
        return f"{mins}m ago"
    hours = mins // 60
    if hours < 24:
        return f"{hours}h ago"
    return f"{hours // 24}d ago"


def _sentiment_bar(score: float, width: int = 20) -> str:
    """Mini ASCII bar: negative = red, positive = green."""
    normalized = int((score + 1.0) / 2.0 * width)
    mid = width // 2
    bar = ["-"] * width
    if normalized < mid:
        for i in range(normalized, mid):
            bar[i] = "#"
    elif normalized > mid:
        for i in range(mid, normalized):
            bar[i] = "#"
    bar[mid] = "|"
    return "".join(bar)


def print_header():
    console.print()
    console.print(Rule("[bold cyan]Market Intelligence Feed[/bold cyan]", style="cyan"))
    console.print(
        f"  [dim]Run at {datetime.now(tz=timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}[/dim]",
    )
    console.print()


def print_signal_summary(signals: list[dict], prices: dict[Asset, PriceData] | None = None):
    """Print aggregated signal table for all tracked assets."""
    prices = prices or {}
    has_prices = bool(prices)

    table = Table(
        title="[bold]Aggregated Trading Signals[/bold]",
        box=box.DOUBLE_EDGE,
        show_header=True,
        header_style="bold magenta",
        expand=True,
    )
    table.add_column("Asset",           style="bold white",  min_width=18)
    table.add_column("Signal",          min_width=13, justify="center")
    table.add_column("Score",           width=9,  justify="right")
    table.add_column("Confidence",      width=11, justify="right")
    table.add_column("Bull/Bear/Neut",  width=15, justify="center")
    table.add_column("Articles",        width=9,  justify="right")
    if has_prices:
        table.add_column("Price (USD)",     min_width=14, justify="right")
        table.add_column("Chg %",           width=8,  justify="right")
    table.add_column("Sentiment Bar",   min_width=22)

    for sig in signals:
        asset: Asset = sig["asset"]
        signal: Signal = sig["signal"]
        color = SIGNAL_COLORS[signal]
        label = ASSET_LABELS.get(asset, asset.value.upper())
        bull = sig["bullish_count"]
        bear = sig["bearish_count"]
        neut = sig["neutral_count"]
        conf_pct = f"{sig['confidence'] * 100:.0f}%"
        bar = _sentiment_bar(sig["score"])

        row = [
            label,
            f"[{color}]{signal.value}[/{color}]",
            f"{sig['score']:+.4f}",
            conf_pct,
            f"[green]{bull}[/green]/[red]{bear}[/red]/[yellow]{neut}[/yellow]",
            str(sig["total_articles"]),
        ]

        if has_prices:
            pd = prices.get(asset)
            if pd:
                price_str = f"${pd.price:,.2f}"
                chg = pd.change_pct
                if chg is not None:
                    chg_color = "green" if chg >= 0 else "red"
                    chg_str = f"[{chg_color}]{pd.change_str}[/]"
                else:
                    chg_str = "[dim]--[/dim]"
            else:
                price_str = "[dim]--[/dim]"
                chg_str = "[dim]--[/dim]"
            row.extend([price_str, chg_str])

        row.append(f"[dim]{bar}[/dim]")
        table.add_row(*row)

    console.print(table)
    console.print()


def print_news_feed(items: list[NewsItem], max_items: int = 20):
    """Print ranked news items."""
    table = Table(
        title=f"[bold]Top {min(len(items), max_items)} Market-Moving Articles (ranked by impact)[/bold]",
        box=box.SIMPLE_HEAVY,
        show_header=True,
        header_style="bold blue",
        expand=True,
    )
    table.add_column("#",       min_width=3,  max_width=3,  justify="right", style="dim")
    table.add_column("Tier",    min_width=4,  max_width=4,  justify="center")
    table.add_column("Source",  min_width=14, max_width=20, no_wrap=True)
    table.add_column("Age",     min_width=7,  max_width=8,  justify="right")
    table.add_column("Impact",  min_width=7,  max_width=8,  justify="right")
    table.add_column("Sent",    min_width=6,  max_width=6,  justify="right")
    table.add_column("Headline", ratio=1, no_wrap=True)

    for i, item in enumerate(items[:max_items], 1):
        tier_label = TIER_LABELS.get(item.source_tier, "?")
        age = _age_str(item.published_at)

        score = item.quality_score
        score_str = f"[bold {'green' if score >= 0 else 'red'}]{score:+.3f}[/]"

        sent_score = item.sentiment_score
        sent_str = f"[{'green' if sent_score >= 0 else 'red'}]{sent_score:+.2f}[/]"

        tier_color = {
            SourceTier.TIER_1_EXCHANGE:         "bright_cyan",
            SourceTier.TIER_2_WIRE:             "cyan",
            SourceTier.TIER_3_FINANCIAL_PRESS:  "blue",
            SourceTier.TIER_4_GENERAL_MEDIA:    "white",
            SourceTier.TIER_5_SOCIAL:           "dim",
        }.get(item.source_tier, "white")

        headline = item.title[:120]
        if item.sentiment and item.sentiment.value > 1:
            headline = f"[bold green]{headline}[/]"
        elif item.sentiment and item.sentiment.value < -1:
            headline = f"[bold red]{headline}[/]"

        table.add_row(
            str(i),
            f"[{tier_color}]{tier_label}[/]",
            f"[{tier_color}]{item.source_name[:18]}[/]",
            f"[dim]{age}[/dim]",
            score_str,
            sent_str,
            headline,
        )

    console.print(table)
    console.print()


def print_asset_deep_dive(sig: dict, price: PriceData | None = None):
    """Print detailed breakdown for one asset's top articles."""
    asset = sig["asset"]
    signal = sig["signal"]
    color = SIGNAL_COLORS[signal]
    label = ASSET_LABELS.get(asset, asset.value.upper())

    price_line = ""
    if price:
        chg_color = "green" if (price.change_pct or 0) >= 0 else "red"
        price_line = (
            f"   [{chg_color}]${price.price:,.2f} {price.unit}  {price.change_str}[/]"
        )

    console.print(
        Panel(
            f"  Signal: [{color}]{signal.value}[/{color}]   "
            f"Score: {sig['score']:+.4f}   "
            f"Confidence: {sig['confidence'] * 100:.0f}%   "
            f"Articles: {sig['total_articles']}{price_line}",
            title=f"[bold]{label} — Deep Dive[/bold]",
            border_style=color.split()[-1] if " " in color else color,
        )
    )
    for item in sig.get("top_items", []):
        age = _age_str(item.published_at)
        tier = TIER_LABELS.get(item.source_tier, "?")
        console.print(
            f"  {tier} [dim]{item.source_name}[/dim] [{age}]  "
            f"Impact:[{'green' if item.quality_score >= 0 else 'red'}]"
            f"{item.quality_score:+.3f}[/]  "
            f"{item.title[:100]}"
        )
    console.print()
