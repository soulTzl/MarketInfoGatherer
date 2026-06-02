#!/usr/bin/env python3
"""
display_trades.py — Rich Trade Visualization for MarketInfoGatherer

Generates detailed trade annotation charts with full trade cards,
winning/losing shading, news headlines, source tiers, PnL overlays,
and deception warning regions.

Usage:
  python display_trades.py                         # Gold, all timeframes
  python display_trades.py --assets gold oil_wti   # Multiple assets
  python display_trades.py --timeframe daily       # One timeframe
  python display_trades.py --capital 50000
  python display_trades.py --no-news               # MA signals only
  python display_trades.py --show                  # Open charts interactively
  python display_trades.py --strategy follower     # One strategy only
"""

import argparse
import asyncio
import logging
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

try:
    from load_env import *  # noqa: F401,F403
except ImportError:
    pass

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule

# Import all logic from backtest.py
from backtest import (
    ASSET_TICKERS,
    CHARTS_DIR,
    DECEPTION_THRESHOLD,
    EMA_COLORS,
    INITIAL_CAPITAL,
    LEVERAGE,
    LONG_COLOR,
    SHORT_COLOR,
    DECEPTION_COLOR,
    TIMEFRAME_CONFIGS,
    BacktestResult,
    Trade,
    compute_deception_score,
    compute_emas,
    fetch_price_data,
    generate_ma_signals,
    inject_news_signal,
    run_backtest,
)

console = Console(highlight=False)
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
)
logger = logging.getLogger("display_trades")

DISPLAY_CHARTS_DIR = CHARTS_DIR  # same charts/ folder, different prefix

# ─────────────────────────────────────────────────────────────────────────────
# STYLE
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "figure.facecolor":  "#0d1117",
    "axes.facecolor":    "#161b22",
    "axes.edgecolor":    "#30363d",
    "axes.labelcolor":   "#c9d1d9",
    "xtick.color":       "#8b949e",
    "ytick.color":       "#8b949e",
    "text.color":        "#c9d1d9",
    "grid.color":        "#21262d",
    "grid.linewidth":    0.5,
    "legend.facecolor":  "#161b22",
    "legend.edgecolor":  "#30363d",
    "font.family":       "monospace",
    "font.size":         9,
})

WIN_SHADE  = "#00E676"   # green  — profitable trade shading
LOSS_SHADE = "#FF5252"   # red    — losing trade shading
ENTRY_ALPHA = 0.13
CARD_BG    = "#0d1117"


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — build card text for a single trade
# ─────────────────────────────────────────────────────────────────────────────

def _build_card(trade_num: int, t: Trade, strategy: str) -> tuple[str, str]:
    """
    Returns (card_text, color) for a trade annotation card.
    """
    color = LONG_COLOR if t.direction == 1 else SHORT_COLOR
    arrow = "^" if t.direction == 1 else "v"
    dir_label = f"{arrow} {t.direction_label}"

    pnl_sign = "+" if t.pnl_usd >= 0 else ""
    pnl_line = f"PnL: {pnl_sign}{t.pnl_pct:.1f}%  {pnl_sign}${t.pnl_usd:,.0f}"

    entry_str = t.entry_date.strftime("%Y-%m-%d")
    exit_str  = t.exit_date.strftime("%Y-%m-%d") if t.exit_date else "open"

    headline = (t.news_headline or "MA Signal")
    if len(headline) > 60:
        headline = headline[:57] + "..."

    tier_str    = f"T{t.news_tier}" if t.news_tier else "MA"
    source_str  = (t.news_source[:20] if t.news_source else "Technical")
    quality_str = f"{t.news_quality:+.3f}" if t.news_quality else "n/a"
    sig_str     = "NEWS" if t.signal_type == "news" else "MA"
    dec_str     = "  [!] DECEPTION WARNING" if t.deception_flag else ""

    lines = [
        f"#{trade_num}  {dir_label}  {sig_str}",
        f"Entry : {entry_str}  ${t.entry_price:,.2f}",
        f"Exit  : {exit_str}  " + (f"${t.exit_price:,.2f}" if t.exit_price else "--"),
        f"Hold  : {t.duration_days}d",
        pnl_line,
        f"Src   : {source_str}  [{tier_str}]  q={quality_str}",
        headline,
    ]
    if dec_str:
        lines.append(dec_str)

    return "\n".join(lines), color


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CHART BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def _add_ema_right_labels(ax, view: pd.DataFrame, tf_config: dict):
    """Add EMA value labels at the right edge of the price panel."""
    fast, slow = tf_config["ema_fast"], tf_config["ema_slow"]
    ema_periods = [fast, slow] + tf_config.get("ema_extra", [])
    last_date = view.index[-1]
    last_price = float(view["Close"].iloc[-1])

    for p in ema_periods:
        col = f"ema{p}"
        if col not in view.columns:
            continue
        val = float(view[col].iloc[-1])
        color = EMA_COLORS.get(p, "#888888")
        ax.annotate(
            f"EMA{p}={val:,.1f}",
            xy=(last_date, val),
            xytext=(8, 0),
            textcoords="offset points",
            fontsize=6.5,
            color=color,
            va="center",
            ha="left",
            clip_on=False,
        )


def _plot_deception_regions(ax, deception_dates: list, view: pd.DataFrame):
    """Shade a band around each deception-flagged date and add warning text."""
    if not deception_dates:
        return
    y_min, y_max = ax.get_ylim()
    for dt in deception_dates:
        if dt not in view.index:
            continue
        span_start = dt - pd.Timedelta(days=2)
        span_end   = dt + pd.Timedelta(days=2)
        ax.axvspan(span_start, span_end, alpha=0.18, color=DECEPTION_COLOR, zorder=0)
        ax.text(
            dt, y_max * 0.99,
            "! DECEPTION",
            color=DECEPTION_COLOR, fontsize=5.5,
            ha="center", va="top", rotation=90, alpha=0.85,
            zorder=7,
        )


def _add_stats_header(ax, result: BacktestResult, strategy: str, asset_label: str, tf_config: dict):
    """Embed a stats summary box in the upper portion of the price panel."""
    closed = result.closed
    wins   = sum(1 for t in closed if t.pnl_usd > 0)
    total  = len(closed)
    wr     = wins / total * 100 if total else 0.0
    total_r = result.total_return_pct()
    total_usd = result.total_pnl_usd()
    dd      = result.max_drawdown_pct()
    sharpe  = result.sharpe()
    pf      = result.profit_factor()
    news_n  = result.news_driven_count()
    open_n  = len(result.open_trades)

    sign = "+" if total_usd >= 0 else ""
    pf_str = f"{pf:.2f}" if pf < 999 else "inf"

    header = (
        f" Strategy: {strategy.upper()}  |  {asset_label}  |  {tf_config['label']}  |  Leverage: {LEVERAGE:.0f}x  |  Capital: ${INITIAL_CAPITAL:,.0f}\n"
        f" Trades: {total} closed  {open_n} open  |  Win Rate: {wr:.1f}%  |  "
        f"Total Return: {sign}{total_r:.2f}%  {sign}${total_usd:,.0f}  |  "
        f"Max DD: {dd:.2f}%  |  Sharpe: {sharpe:.2f}  |  PF: {pf_str}  |  News-driven: {news_n}"
    )
    ax.set_title(header, fontsize=7.5, color="#c9d1d9", pad=6, loc="left", wrap=True)


def generate_display_chart(
    asset: str,
    timeframe_key: str,
    df: pd.DataFrame,
    result: BacktestResult,
    strategy: str,
    tf_config: dict,
    deception_score: float,
    deception_reason: str,
    deception_dates: list,
    show: bool = False,
) -> Path:
    _, _, asset_label, unit = ASSET_TICKERS.get(asset, ("", "", asset.upper(), "USD"))

    window_days = tf_config["trade_window_days"]
    cutoff = df.index[-1] - pd.Timedelta(days=window_days)
    view = df[df.index >= cutoff].copy()

    # ── Figure layout: price (top, large) + PnL + cumulative trade log ───────
    fig = plt.figure(figsize=(24, 18), facecolor="#0d1117")

    gs = gridspec.GridSpec(
        3, 1,
        figure=fig,
        height_ratios=[4, 1.2, 1.0],
        hspace=0.06,
    )
    ax_price = fig.add_subplot(gs[0])
    ax_pnl   = fig.add_subplot(gs[1], sharex=ax_price)
    ax_dd    = fig.add_subplot(gs[2], sharex=ax_price)

    # ── Price + EMAs ──────────────────────────────────────────────────────────
    ax_price.plot(view.index, view["Close"], color="#58a6ff", linewidth=1.4,
                  zorder=2, label="Price")

    fast, slow = tf_config["ema_fast"], tf_config["ema_slow"]
    for p in [fast, slow] + tf_config.get("ema_extra", []):
        col = f"ema{p}"
        if col in view.columns:
            ax_price.plot(view.index, view[col],
                          color=EMA_COLORS.get(p, "#888"),
                          linewidth=1.0, linestyle="--", alpha=0.75,
                          label=f"EMA{p}", zorder=2)

    # ── Trade shading + markers + annotation cards ────────────────────────────
    sorted_trades = sorted(result.trades, key=lambda t: t.entry_date)

    # Track annotation y-offsets to avoid stacking cards
    annotation_positions: list[tuple] = []   # (x_num, y_center)

    for trade_num, t in enumerate(sorted_trades, start=1):
        is_winner = t.pnl_usd >= 0
        shade_color = WIN_SHADE if is_winner else LOSS_SHADE
        marker_color = LONG_COLOR if t.direction == 1 else SHORT_COLOR

        # Profitable vs losing shading (distinct colors)
        if t.exit_date is not None:
            ax_price.axvspan(t.entry_date, t.exit_date,
                             alpha=ENTRY_ALPHA, color=shade_color, zorder=1)

        # Entry marker — large triangle with trade number
        marker_shape = "^" if t.direction == 1 else "v"
        ax_price.scatter(
            t.entry_date, t.entry_price,
            marker=marker_shape, color=marker_color,
            s=180, zorder=6, edgecolors="white", linewidths=0.6,
        )
        ax_price.text(
            t.entry_date, t.entry_price,
            f"#{trade_num}",
            color="white", fontsize=6, fontweight="bold",
            ha="center", va="center", zorder=7,
        )

        # Exit marker — circle
        if t.exit_date is not None and t.exit_price is not None:
            ax_price.scatter(
                t.exit_date, t.exit_price,
                marker="o", color=shade_color,
                s=70, zorder=6, alpha=0.9,
                edgecolors="white", linewidths=0.5,
            )
            # PnL label at exit
            pnl_sign = "+" if t.pnl_usd >= 0 else ""
            ax_price.text(
                t.exit_date, t.exit_price,
                f"{pnl_sign}{t.pnl_pct:.1f}%",
                color=shade_color, fontsize=6,
                ha="center",
                va="bottom" if t.direction == 1 else "top",
                zorder=8,
                path_effects=[pe.withStroke(linewidth=1.5, foreground="#0d1117")],
            )

        # ── Annotation card ──────────────────────────────────────────────────
        card_text, card_color = _build_card(trade_num, t, strategy)

        y_min_v = float(view["Low"].min())
        y_max_v = float(view["High"].max())
        y_range = y_max_v - y_min_v

        # Direction: longs annotate above entry, shorts below
        base_offset = y_range * 0.14
        y_target = t.entry_price + (base_offset if t.direction == 1 else -base_offset)

        # Nudge to avoid overlap with other cards
        x_num = mdates.date2num(t.entry_date.to_pydatetime())
        min_y_gap = y_range * 0.08
        for (px, py) in annotation_positions:
            if abs(px - x_num) < 5 and abs(py - y_target) < min_y_gap:
                y_target += (min_y_gap * 1.5 if t.direction == 1 else -min_y_gap * 1.5)

        annotation_positions.append((x_num, y_target))

        va_dir = "bottom" if t.direction == 1 else "top"

        try:
            ax_price.annotate(
                card_text,
                xy=(t.entry_date, t.entry_price),
                xytext=(t.entry_date, y_target),
                fontsize=6.2,
                color=card_color,
                ha="center",
                va=va_dir,
                alpha=0.95,
                arrowprops=dict(
                    arrowstyle="->",
                    color=card_color,
                    lw=0.9,
                    alpha=0.8,
                ),
                bbox=dict(
                    boxstyle="round,pad=0.35",
                    facecolor=CARD_BG,
                    edgecolor=card_color,
                    alpha=0.92,
                    linewidth=1.0,
                ),
                zorder=10,
            )
        except Exception:
            pass

    # ── Deception regions ─────────────────────────────────────────────────────
    _plot_deception_regions(ax_price, deception_dates, view)

    # ── EMA right-edge labels ─────────────────────────────────────────────────
    ax_price.set_ylabel(f"Price ({unit})", fontsize=8)
    ax_price.grid(True, alpha=0.3)
    ax_price.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_price.xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.setp(ax_price.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=7)

    _add_ema_right_labels(ax_price, view, tf_config)

    # Legend
    legend_handles = [
        mpatches.Patch(color=WIN_SHADE,       alpha=0.5,  label="Winning Trade"),
        mpatches.Patch(color=LOSS_SHADE,      alpha=0.5,  label="Losing Trade"),
        mpatches.Patch(color=LONG_COLOR,      alpha=0.8,  label="LONG Entry (^)"),
        mpatches.Patch(color=SHORT_COLOR,     alpha=0.8,  label="SHORT Entry (v)"),
        mpatches.Patch(color=DECEPTION_COLOR, alpha=0.5,  label="Deception Warning"),
    ]
    ax_price.legend(handles=legend_handles, loc="upper left",
                    fontsize=7, framealpha=0.7, ncol=5)

    # Stats header (inside price panel title)
    _add_stats_header(ax_price, result, strategy, asset_label, tf_config)

    # Deception sub-title if flagged
    if deception_score >= DECEPTION_THRESHOLD:
        ax_price.annotate(
            f"[!] MANIPULATION RISK  score={deception_score:.3f}  |  {deception_reason}",
            xy=(0.5, 0.01),
            xycoords="axes fraction",
            ha="center", va="bottom",
            fontsize=7, color=DECEPTION_COLOR,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#1a1400",
                      edgecolor=DECEPTION_COLOR, alpha=0.9),
            zorder=12,
        )

    # ── PnL Equity Curve ──────────────────────────────────────────────────────
    if not result.equity.empty:
        pnl = (result.equity / result.equity.iloc[0] - 1) * 100
        color_line = WIN_SHADE if pnl.iloc[-1] >= 0 else LOSS_SHADE
        ax_pnl.plot(pnl.index, pnl.values, color=color_line, linewidth=1.2)
        ax_pnl.fill_between(pnl.index, pnl.values, 0,
                             alpha=0.12,
                             color=WIN_SHADE if pnl.iloc[-1] >= 0 else LOSS_SHADE)
        ax_pnl.axhline(0, color="#555", linewidth=0.6, linestyle=":")

        # Mark individual trade close points on PnL panel
        for t in result.closed:
            if t.exit_date in result.equity.index:
                pnl_at_exit = (result.equity[t.exit_date] / result.equity.iloc[0] - 1) * 100
                color_t = WIN_SHADE if t.pnl_usd >= 0 else LOSS_SHADE
                ax_pnl.scatter(t.exit_date, pnl_at_exit,
                               s=35, color=color_t, zorder=5,
                               edgecolors="white", linewidths=0.4)

    ax_pnl.set_ylabel("Equity PnL %", fontsize=8)
    ax_pnl.grid(True, alpha=0.3)
    pnl_total = result.total_return_pct()
    sign_pnl = "+" if pnl_total >= 0 else ""
    ax_pnl.set_title(f"Equity Curve  |  Total Return: {sign_pnl}{pnl_total:.2f}%",
                     fontsize=7.5, color="#c9d1d9", loc="left")
    plt.setp(ax_pnl.xaxis.get_majorticklabels(), visible=False)

    # ── Drawdown ──────────────────────────────────────────────────────────────
    if not result.equity.empty and len(result.equity) >= 2:
        peak = result.equity.expanding().max()
        dd = (result.equity - peak) / peak * 100
        ax_dd.fill_between(dd.index, dd.values, 0, alpha=0.3, color=LOSS_SHADE)
        ax_dd.plot(dd.index, dd.values, color=LOSS_SHADE, linewidth=0.9)
        ax_dd.axhline(0, color="#555", linewidth=0.5, linestyle=":")

        max_dd = result.max_drawdown_pct()
        max_dd_dur = result.max_drawdown_duration()
        ax_dd.set_title(
            f"Drawdown  |  Max: {max_dd:.2f}%  |  Max Duration: {max_dd_dur} bars",
            fontsize=7.5, color="#c9d1d9", loc="left",
        )

    ax_dd.set_ylabel("Drawdown %", fontsize=8)
    ax_dd.grid(True, alpha=0.3)
    ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_dd.xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.setp(ax_dd.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=7)

    # Hide middle x-axis ticks
    plt.setp(ax_pnl.get_xticklabels(), visible=False)

    # ── Figure title ──────────────────────────────────────────────────────────
    strat_color = "#00E676" if strategy == "follower" else "#FF8C00"
    fig.suptitle(
        f"{asset_label}  |  {tf_config['label']}  |  "
        f"Strategy: {strategy.upper()}  |  Leverage: {LEVERAGE:.0f}x  |  "
        f"Capital: ${INITIAL_CAPITAL:,.0f}",
        fontsize=13, color=strat_color, fontweight="bold", y=0.995,
    )

    # Save
    fname = DISPLAY_CHARTS_DIR / f"display_{strategy}_{asset}_{timeframe_key}.png"
    plt.savefig(fname, dpi=130, bbox_inches="tight", facecolor="#0d1117")
    if show:
        plt.show()
    plt.close(fig)
    console.print(f"  [green]Saved:[/green] {fname}")
    return fname


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE — fetch data, run backtest, draw charts
# ─────────────────────────────────────────────────────────────────────────────

async def _fetch_news(assets: list[str]):
    """Attempt to fetch live news; returns (ranked_items, signals) or ({}, {})."""
    try:
        from src.main import run_pipeline
        from src.models.news_item import Asset as AssetEnum
        asset_enums = []
        _map = {
            "gold": AssetEnum.GOLD, "silver": AssetEnum.SILVER,
            "platinum": AssetEnum.PLATINUM, "palladium": AssetEnum.PALLADIUM,
            "oil_wti": AssetEnum.OIL_WTI, "oil_brent": AssetEnum.OIL_BRENT,
            "natural_gas": AssetEnum.NATURAL_GAS,
        }
        for a in assets:
            if a in _map:
                asset_enums.append(_map[a])
        ranked_items, signals, _ = await run_pipeline(asset_enums, enable_alerts=False)
        return ranked_items, signals
    except Exception as exc:
        logger.warning("News fetch failed: %s", exc)
        return [], {}


def _prepare_data(asset: str, tf_key: str, tf_config: dict,
                  ranked_items: list, signals: dict):
    """Fetch price data and run backtest for both strategies."""
    from src.models.news_item import Asset as AssetEnum
    _asset_map = {
        "gold": AssetEnum.GOLD, "silver": AssetEnum.SILVER,
        "platinum": AssetEnum.PLATINUM, "palladium": AssetEnum.PALLADIUM,
        "oil_wti": AssetEnum.OIL_WTI, "oil_brent": AssetEnum.OIL_BRENT,
        "natural_gas": AssetEnum.NATURAL_GAS,
    }

    _, _, asset_label, _ = ASSET_TICKERS[asset]
    df = fetch_price_data(asset, tf_config["history_days"])
    if df is None:
        console.print(f"  [red]No price data for {asset_label}[/red]")
        return None, None, None, 0.0, "", []

    df = generate_ma_signals(df, tf_config["ema_fast"], tf_config["ema_slow"])

    # Extra EMAs
    extras = tf_config.get("ema_extra", [])
    if extras:
        from backtest import compute_emas
        df = compute_emas(df, extras)

    # Inject live news signal
    asset_enum = _asset_map.get(asset)
    if asset_enum and signals and asset_enum in signals:
        sig = signals[asset_enum]
        df = inject_news_signal(df, sig, ranked_items, tf_config)

    # Deception score
    dec_score, dec_reason = compute_deception_score(ranked_items)
    dec_dates = [df.index[-1]] if dec_score >= DECEPTION_THRESHOLD and len(df) > 0 else []

    follower    = run_backtest(df, "follower",    tf_config, asset_label, tf_key)
    contrarian  = run_backtest(df, "contrarian",  tf_config, asset_label, tf_key)

    return df, follower, contrarian, dec_score, dec_reason, dec_dates


def run_display(
    assets: list[str],
    timeframes: list[str],
    strategies: list[str],
    no_news: bool,
    show: bool,
    capital: float,
):
    import backtest as bt_module
    bt_module.INITIAL_CAPITAL = capital

    # Fetch news once
    if no_news:
        ranked_items, signals = [], {}
        console.print("[dim]Skipping news fetch (--no-news)[/dim]")
    else:
        console.print("[cyan]Fetching live news...[/cyan]")
        try:
            ranked_items, signals = asyncio.run(_fetch_news(assets))
            console.print(f"  [green]{len(ranked_items)} items fetched[/green]")
        except Exception as e:
            console.print(f"  [yellow]News unavailable: {e}[/yellow]")
            ranked_items, signals = [], {}

    total_charts = 0

    for asset in assets:
        _, _, asset_label, _ = ASSET_TICKERS[asset]
        console.print(Rule(f"[bold cyan]{asset_label}[/bold cyan]"))

        for tf_key in timeframes:
            tf_config = TIMEFRAME_CONFIGS[tf_key]
            console.print(f"  [bold]{tf_config['label']}[/bold]")

            df, follower, contrarian, dec_score, dec_reason, dec_dates = _prepare_data(
                asset, tf_key, tf_config, ranked_items, signals
            )
            if df is None:
                continue

            results_map = {"follower": follower, "contrarian": contrarian}

            for strategy in strategies:
                result = results_map[strategy]
                n_trades = len(result.trades)
                n_closed = len(result.closed)
                console.print(
                    f"    [dim]{strategy.upper()}[/dim]  "
                    f"trades={n_trades}  closed={n_closed}  "
                    f"return={result.total_return_pct():+.2f}%"
                )

                if n_trades == 0:
                    console.print(f"    [yellow]No trades — skipping chart[/yellow]")
                    continue

                generate_display_chart(
                    asset=asset,
                    timeframe_key=tf_key,
                    df=df,
                    result=result,
                    strategy=strategy,
                    tf_config=tf_config,
                    deception_score=dec_score,
                    deception_reason=dec_reason,
                    deception_dates=dec_dates,
                    show=show,
                )
                total_charts += 1

    console.print()
    console.print(Panel(
        f"[bold green]{total_charts} charts saved to [cyan]{DISPLAY_CHARTS_DIR}/[/cyan][/bold green]",
        border_style="green",
    ))


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="display_trades.py — Rich trade visualization charts"
    )
    parser.add_argument(
        "--assets",
        nargs="+",
        default=["gold"],
        choices=list(ASSET_TICKERS.keys()),
        help="Assets to chart (default: gold)",
    )
    parser.add_argument(
        "--timeframe",
        nargs="+",
        default=list(TIMEFRAME_CONFIGS.keys()),
        choices=list(TIMEFRAME_CONFIGS.keys()),
        dest="timeframes",
        help="Timeframes to chart (default: all)",
    )
    parser.add_argument(
        "--strategy",
        nargs="+",
        default=["follower", "contrarian"],
        choices=["follower", "contrarian"],
        dest="strategies",
        help="Strategies to chart (default: both)",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=INITIAL_CAPITAL,
        help=f"Starting capital (default: {INITIAL_CAPITAL:,.0f})",
    )
    parser.add_argument(
        "--no-news",
        action="store_true",
        help="Skip live news fetch — use MA signals only",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open charts interactively after saving",
    )
    args = parser.parse_args()

    run_display(
        assets=args.assets,
        timeframes=args.timeframes,
        strategies=args.strategies,
        no_news=args.no_news,
        show=args.show,
        capital=args.capital,
    )


if __name__ == "__main__":
    main()
