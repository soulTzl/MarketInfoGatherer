#!/usr/bin/env python3
"""
backtest.py — MarketInfoGatherer Complete Backtesting Engine

Runs the full live news pipeline, fetches historical OHLCV data,
and simulates two strategies across three timeframes with full analytics.

STRATEGIES
  Follower   : Long on bullish signals, Short on bearish signals (3x leverage)
  Contrarian : Opposite side of every signal (3x leverage)

TIMEFRAMES
  daily  : Constant trading, EMA 5/20, every news signal followed, 1-5 day holds
  medium : Weekly to 3 months, EMA 20/50, stronger signals only
  long   : 6-8 months, EMA 50/200, T1-T2 high-quality signals only

DECEPTION DETECTION
  Compares T1-T2 (wire/exchange) sentiment vs T3-T5 (press/social) sentiment.
  Flags periods of divergence as potential market manipulation or noise.

Usage:
  python backtest.py                        # Gold, all timeframes
  python backtest.py --assets gold oil_wti  # Multiple assets
  python backtest.py --timeframe daily      # One timeframe
  python backtest.py --capital 50000        # Starting capital
  python backtest.py --no-news             # Skip live news fetch (MA signals only)
  python backtest.py --show                # Open charts interactively
"""

import argparse
import asyncio
import logging
import math
import sys
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Load .env file if present
try:
    from load_env import *  # noqa: F401,F403
except ImportError:
    pass

from rich.console import Console
from rich.table import Table
from rich import box
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text

console = Console(highlight=False)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
)
logger = logging.getLogger("backtest")

CHARTS_DIR = Path("charts")
CHARTS_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

LEVERAGE = 3.0
INITIAL_CAPITAL = 100_000.0

TIMEFRAME_CONFIGS = {
    "daily": {
        "label":                 "Daily Trader",
        "subtitle":              "Constant trading — every news signal followed, 1-5 day holds",
        "history_days":          90,
        "trade_window_days":     30,
        "ema_fast":              5,
        "ema_slow":              20,
        "ema_extra":             [50],
        "min_quality":           0.08,
        "min_tier":              5,
        "min_hold":              1,
        "max_hold":              5,
        "max_annotate":          8,      # max news labels on chart
    },
    "medium": {
        "label":                 "Weekly-Monthly (max 3 months)",
        "subtitle":              "Stronger signals, week-to-3-month positions",
        "history_days":          365,
        "trade_window_days":     90,
        "ema_fast":              20,
        "ema_slow":              50,
        "ema_extra":             [200],
        "min_quality":           0.15,
        "min_tier":              4,
        "min_hold":              5,
        "max_hold":              60,
        "max_annotate":          6,
    },
    "long": {
        "label":                 "Long-term (6-8 months)",
        "subtitle":              "High-quality T1-T2 signals, 6-8 month positions",
        "history_days":          730,
        "trade_window_days":     240,
        "ema_fast":              50,
        "ema_slow":              200,
        "ema_extra":             [],
        "min_quality":           0.25,
        "min_tier":              3,
        "min_hold":              20,
        "max_hold":              180,
        "max_annotate":          4,
    },
}

ASSET_TICKERS = {
    "gold":        ("GC=F",  "GLD",  "Gold (XAU/USD)",         "USD/troy oz"),
    "silver":      ("SI=F",  "SLV",  "Silver (XAG/USD)",       "USD/troy oz"),
    "platinum":    ("PL=F",  "PPLT", "Platinum (XPT/USD)",     "USD/troy oz"),
    "palladium":   ("PA=F",  "PALL", "Palladium (XPD/USD)",    "USD/troy oz"),
    "oil_wti":     ("CL=F",  "USO",  "Crude Oil WTI (USD/bbl)","USD/barrel"),
    "oil_brent":   ("BZ=F",  "BNO",  "Crude Oil Brent",        "USD/barrel"),
    "natural_gas": ("NG=F",  "UNG",  "Natural Gas",            "USD/MMBtu"),
}

DECEPTION_THRESHOLD = 0.38   # T1-T2 vs T3-T5 avg sentiment divergence
SIGNAL_INVERSION_THRESHOLD = 0.35  # Price MA direction vs news direction divergence

EMA_COLORS = {5: "#FFD700", 20: "#FF8C00", 50: "#00BFFF", 200: "#FF69B4"}
LONG_COLOR  = "#00E676"
SHORT_COLOR = "#FF5252"
DECEPTION_COLOR = "#FFD600"
ANNOTATION_ALPHA = 0.88


# ─────────────────────────────────────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Trade:
    direction:       int              # 1 = long, -1 = short
    entry_date:      pd.Timestamp
    entry_price:     float
    signal_type:     str = "ma"       # "ma" | "news"
    news_headline:   str = ""
    news_source:     str = ""
    news_tier:       int = 0
    news_quality:    float = 0.0
    deception_flag:  bool = False
    capital_at_entry: float = INITIAL_CAPITAL
    exit_date:       Optional[pd.Timestamp] = None
    exit_price:      Optional[float] = None
    pnl_pct:         float = 0.0
    pnl_usd:         float = 0.0

    @property
    def is_open(self) -> bool:
        return self.exit_date is None

    @property
    def direction_label(self) -> str:
        return "LONG" if self.direction == 1 else "SHORT"

    @property
    def duration_days(self) -> int:
        end = self.exit_date if self.exit_date is not None else pd.Timestamp.now()
        return max(1, (end - self.entry_date).days)


@dataclass
class BacktestResult:
    strategy:      str
    timeframe:     str
    asset:         str
    trades:        list[Trade]        = field(default_factory=list)
    equity:        pd.Series          = field(default_factory=pd.Series)
    price_df:      Optional[pd.DataFrame] = None
    deception_dates: list[pd.Timestamp]   = field(default_factory=list)

    # ── derived stats ──────────────────────────────────────────────────────

    @property
    def closed(self) -> list[Trade]:
        return [t for t in self.trades if not t.is_open]

    @property
    def open_trades(self) -> list[Trade]:
        return [t for t in self.trades if t.is_open]

    def total_return_pct(self) -> float:
        if self.equity.empty:
            return 0.0
        return (self.equity.iloc[-1] - self.equity.iloc[0]) / self.equity.iloc[0] * 100.0

    def win_rate(self) -> float:
        ct = self.closed
        return sum(1 for t in ct if t.pnl_usd > 0) / len(ct) * 100.0 if ct else 0.0

    def max_drawdown_pct(self) -> float:
        if self.equity.empty or len(self.equity) < 2:
            return 0.0
        peak = self.equity.expanding().max()
        dd = (self.equity - peak) / peak * 100.0
        return float(dd.min())

    def max_drawdown_duration(self) -> int:
        if self.equity.empty:
            return 0
        peak = self.equity.expanding().max()
        in_dd = (self.equity < peak).astype(int)
        max_dur, cur = 0, 0
        for v in in_dd:
            cur = cur + 1 if v else 0
            max_dur = max(max_dur, cur)
        return max_dur

    def sharpe(self) -> float:
        if len(self.equity) < 10:
            return 0.0
        r = self.equity.pct_change().dropna()
        return float(r.mean() / r.std() * math.sqrt(252)) if r.std() > 0 else 0.0

    def profit_factor(self) -> float:
        gp = sum(t.pnl_usd for t in self.closed if t.pnl_usd > 0)
        gl = abs(sum(t.pnl_usd for t in self.closed if t.pnl_usd < 0))
        return gp / gl if gl > 0 else float("inf")

    def avg_duration(self) -> float:
        ct = self.closed
        return sum(t.duration_days for t in ct) / len(ct) if ct else 0.0

    def best_trade(self) -> Optional[Trade]:
        ct = self.closed
        return max(ct, key=lambda t: t.pnl_usd) if ct else None

    def worst_trade(self) -> Optional[Trade]:
        ct = self.closed
        return min(ct, key=lambda t: t.pnl_usd) if ct else None

    def total_pnl_usd(self) -> float:
        return sum(t.pnl_usd for t in self.closed)

    def news_driven_count(self) -> int:
        return sum(1 for t in self.closed if t.signal_type == "news")


# ─────────────────────────────────────────────────────────────────────────────
# PRICE DATA
# ─────────────────────────────────────────────────────────────────────────────

def fetch_price_data(asset: str, history_days: int) -> Optional[pd.DataFrame]:
    primary, fallback, label, unit = ASSET_TICKERS[asset]
    period = f"{max(history_days, 60)}d"

    for ticker in (primary, fallback):
        try:
            df = yf.download(ticker, period=period, interval="1d", progress=False, auto_adjust=True)
            if df is not None and len(df) > 20:
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
                df.index = pd.to_datetime(df.index)
                if df.index.tz is not None:
                    df.index = df.index.tz_localize(None)
                logger.info("Price data: %s (%s) — %d bars", label, ticker, len(df))
                return df
        except Exception as exc:
            logger.warning("yfinance %s failed: %s", ticker, exc)

    logger.error("Could not fetch price data for %s", asset)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def compute_emas(df: pd.DataFrame, periods: list[int]) -> pd.DataFrame:
    for p in periods:
        df[f"ema{p}"] = df["Close"].ewm(span=p, adjust=False).mean()
    return df


def generate_ma_signals(df: pd.DataFrame, fast: int, slow: int) -> pd.DataFrame:
    """
    MA crossover stance signal.
    +1 = fast EMA above slow EMA (bullish stance)
    -1 = fast EMA below slow EMA (bearish stance)
    Only generates a trade event when stance changes.
    """
    df = compute_emas(df, [fast, slow])
    df["stance"] = np.where(df[f"ema{fast}"] > df[f"ema{slow}"], 1, -1)
    df["signal_event"] = df["stance"].diff().fillna(0) != 0  # True on crossover bar
    df["signal_type"] = "ma"
    df["news_headline"] = ""
    df["news_source"] = ""
    df["news_tier"] = 0
    df["news_quality"] = 0.0
    df["deception_flag"] = False
    return df


def inject_news_signal(
    df: pd.DataFrame,
    news_signal: dict,
    ranked_items: list,
    tf_config: dict,
) -> pd.DataFrame:
    """
    Overlay the current live news signal onto the most recent bar.
    Only injects if signal is strong enough for this timeframe.
    """
    score = news_signal.get("score", 0.0)
    confidence = news_signal.get("confidence", 0.0)
    top_items = news_signal.get("top_items", [])

    if abs(score) < tf_config["min_quality"]:
        return df

    # For long timeframe, require T1-T2 backing
    if tf_config.get("min_tier", 5) <= 3:
        t1t2 = [i for i in top_items if i.source_tier.value <= 2]
        if not t1t2:
            return df

    direction = 1 if score > 0 else -1
    best_item = top_items[0] if top_items else None

    last_idx = df.index[-1]
    df.at[last_idx, "stance"] = direction
    df.at[last_idx, "signal_event"] = True
    df.at[last_idx, "signal_type"] = "news"
    df.at[last_idx, "news_quality"] = score

    if best_item:
        df.at[last_idx, "news_headline"] = best_item.title[:90]
        df.at[last_idx, "news_source"] = best_item.source_name
        df.at[last_idx, "news_tier"] = best_item.source_tier.value

    return df


def compute_deception_score(ranked_items: list) -> tuple[float, str]:
    """
    Returns (deception_score, reason_string).
    deception_score > DECEPTION_THRESHOLD → manipulation risk flag.
    """
    if not ranked_items:
        return 0.0, ""

    high_tier = [i for i in ranked_items if i.source_tier.value <= 2]
    mid_tier  = [i for i in ranked_items if i.source_tier.value == 3]
    low_tier  = [i for i in ranked_items if i.source_tier.value >= 4]

    if not high_tier:
        return 0.0, "Insufficient T1-T2 data"

    ht_avg = np.mean([i.sentiment_score for i in high_tier])
    lt_avg = np.mean([i.sentiment_score for i in low_tier]) if low_tier else ht_avg

    divergence = abs(ht_avg - lt_avg)
    reasons = []

    if divergence >= DECEPTION_THRESHOLD:
        ht_dir = "bullish" if ht_avg > 0 else "bearish"
        lt_dir = "bullish" if lt_avg > 0 else "bearish"
        reasons.append(f"T1-T2 {ht_dir} vs T3-T5 {lt_dir} (divergence {divergence:.2f})")

    # Social media blitz detection
    social_count = sum(1 for i in ranked_items if i.source_tier.value == 5)
    if social_count > 20:
        reasons.append(f"Social media surge ({social_count} tweets)")

    # Single-source dominance
    from collections import Counter
    source_counts = Counter(i.source_name for i in ranked_items)
    top_source, top_count = source_counts.most_common(1)[0]
    dom_ratio = top_count / len(ranked_items)
    if dom_ratio > 0.6 and len(ranked_items) > 10:
        reasons.append(f"Single-source dominance: {top_source} ({dom_ratio:.0%})")

    return divergence, " | ".join(reasons) if reasons else ""


def is_signal_vs_price_inverted(df: pd.DataFrame, news_score: float) -> bool:
    """True if news direction contradicts prevailing price trend (MA direction)."""
    if len(df) < 10:
        return False
    recent_ma_direction = np.sign(df["stance"].iloc[-1]) if "stance" in df.columns else 0
    news_direction = np.sign(news_score)
    return recent_ma_direction != 0 and news_direction != 0 and recent_ma_direction != news_direction


# ─────────────────────────────────────────────────────────────────────────────
# BACKTESTING ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest(
    df: pd.DataFrame,
    strategy: str,          # "follower" | "contrarian"
    tf_config: dict,
    asset_label: str,
    timeframe_key: str,
) -> BacktestResult:
    """
    Simulate trading on the given price+signal DataFrame.
    """
    result = BacktestResult(
        strategy=strategy,
        timeframe=timeframe_key,
        asset=asset_label,
        price_df=df,
    )

    window_days = tf_config["trade_window_days"]
    cutoff = df.index[-1] - pd.Timedelta(days=window_days)
    working = df[df.index >= cutoff].copy()

    if len(working) < 5:
        return result

    capital = INITIAL_CAPITAL
    position = 0          # current stance: 1=long, -1=short, 0=flat
    entry_price = None
    current_trade: Optional[Trade] = None
    equity_vals = [capital]
    equity_idx  = [working.index[0]]

    # Bootstrap: enter immediately at window open based on initial stance
    # This avoids waiting for a crossover inside the window when trend is steady
    initial_stance_raw = int(working["stance"].iloc[0])
    initial_stance = initial_stance_raw if strategy == "follower" else -initial_stance_raw
    if initial_stance != 0:
        position = initial_stance
        entry_price = float(working["Close"].iloc[0])
        fast = tf_config["ema_fast"]
        slow = tf_config["ema_slow"]
        current_trade = Trade(
            direction        = position,
            entry_date       = working.index[0],
            entry_price      = entry_price,
            signal_type      = "ma",
            news_headline    = f"MA({fast}/{slow}) window open — {working.index[0].strftime('%Y-%m-%d')}",
            news_source      = "Technical Signal",
            capital_at_entry = capital,
        )

    for i in range(len(working)):
        row = working.iloc[i]
        close = float(row["Close"])
        date  = working.index[i]

        # Update equity for open position
        if position != 0 and entry_price is not None and i > 0:
            prev_close = float(working.iloc[i - 1]["Close"])
            bar_ret = (close - prev_close) / prev_close * position * LEVERAGE
            capital *= (1 + bar_ret)

        equity_vals.append(capital)
        equity_idx.append(date)

        # Check for signal event (explicit scalar extraction to avoid pandas ambiguity)
        sig_event = working["signal_event"].iloc[i]
        if hasattr(sig_event, "item"):
            sig_event = sig_event.item()
        if not bool(sig_event):
            continue

        raw_stance = int(working["stance"].iloc[i])
        new_stance = raw_stance if strategy == "follower" else -raw_stance

        if new_stance == position:
            continue

        # Check minimum hold period
        sig_type_val = str(working["signal_type"].iloc[i])
        if current_trade is not None and current_trade.is_open:
            hold = (date - current_trade.entry_date).days
            if hold < tf_config["min_hold"] and sig_type_val == "ma":
                continue   # Don't exit too early on weak MA signals

        # Close existing position
        if position != 0 and current_trade is not None:
            pnl_pct = (close - entry_price) / entry_price * position * LEVERAGE
            pnl_usd = current_trade.capital_at_entry * pnl_pct
            current_trade.exit_date  = date
            current_trade.exit_price = close
            current_trade.pnl_pct    = round(pnl_pct * 100, 3)
            current_trade.pnl_usd    = round(pnl_usd, 2)
            result.trades.append(current_trade)
            current_trade = None

        # Open new position
        def _scalar(col, default):
            try:
                v = working[col].iloc[i]
                return v.item() if hasattr(v, "item") else v
            except Exception:
                return default

        if new_stance != 0:
            position = new_stance
            entry_price = close
            sig_type  = str(_scalar("signal_type", "ma"))
            headline  = str(_scalar("news_headline", ""))
            source    = str(_scalar("news_source", ""))
            tier      = int(_scalar("news_tier", 0) or 0)
            quality   = float(_scalar("news_quality", 0.0) or 0.0)
            dec_flag  = bool(_scalar("deception_flag", False))

            if sig_type == "ma":
                fast = tf_config["ema_fast"]
                slow = tf_config["ema_slow"]
                headline = f"MA({fast}/{slow}) crossover — {date.strftime('%Y-%m-%d')}"
                source = "Technical Signal"

            current_trade = Trade(
                direction       = position,
                entry_date      = date,
                entry_price     = entry_price,
                signal_type     = sig_type,
                news_headline   = headline[:90],
                news_source     = source,
                news_tier       = tier,
                news_quality    = quality,
                deception_flag  = dec_flag,
                capital_at_entry= capital,
            )

    # Close any open trade at end of window
    if current_trade is not None and current_trade.is_open and len(working) > 0:
        last_close = float(working.iloc[-1]["Close"])
        last_date  = working.index[-1]
        pnl_pct = (last_close - entry_price) / entry_price * position * LEVERAGE
        pnl_usd = current_trade.capital_at_entry * pnl_pct
        current_trade.exit_date  = last_date
        current_trade.exit_price = last_close
        current_trade.pnl_pct    = round(pnl_pct * 100, 3)
        current_trade.pnl_usd    = round(pnl_usd, 2)
        result.trades.append(current_trade)

    result.equity = pd.Series(equity_vals, index=equity_idx)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# CHARTING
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


def _plot_price_panel(
    ax,
    df: pd.DataFrame,
    tf_config: dict,
    follower_result: BacktestResult,
    contrarian_result: BacktestResult,
    deception_dates: list,
):
    window_days = tf_config["trade_window_days"]
    cutoff = df.index[-1] - pd.Timedelta(days=window_days)
    view = df[df.index >= cutoff]

    # Price line
    ax.plot(view.index, view["Close"], color="#58a6ff", linewidth=1.2, zorder=2, label="Price")

    # EMAs
    fast, slow = tf_config["ema_fast"], tf_config["ema_slow"]
    for p in [fast, slow] + tf_config.get("ema_extra", []):
        col = f"ema{p}"
        if col in view.columns:
            ax.plot(view.index, view[col], color=EMA_COLORS.get(p, "#888"),
                    linewidth=0.9, linestyle="--", alpha=0.75, label=f"EMA{p}", zorder=2)

    # Trade shading + markers
    max_ann = tf_config["max_annotate"]
    annotated = 0
    news_trades_f = sorted(
        [t for t in follower_result.trades if t.signal_type == "news"],
        key=lambda t: abs(t.news_quality), reverse=True
    )
    annotate_set = {id(t) for t in news_trades_f[:max_ann]}
    # Also annotate best/worst MA trades if slots remain
    ma_trades_f = sorted(
        [t for t in follower_result.trades if t.signal_type == "ma"],
        key=lambda t: abs(t.pnl_usd), reverse=True
    )
    annotate_set.update({id(t) for t in ma_trades_f[: max(0, max_ann - len(news_trades_f))]})

    for t in follower_result.trades:
        color = LONG_COLOR if t.direction == 1 else SHORT_COLOR
        alpha = 0.10

        if t.exit_date is not None:
            ax.axvspan(t.entry_date, t.exit_date, alpha=alpha, color=color, zorder=1)

        marker = "^" if t.direction == 1 else "v"
        ax.scatter(t.entry_date, t.entry_price, marker=marker, color=color,
                   s=80, zorder=5, edgecolors="white", linewidths=0.4)
        if t.exit_date is not None and t.exit_price is not None:
            ax.scatter(t.exit_date, t.exit_price, marker="o", color=color,
                       s=40, zorder=5, alpha=0.7, edgecolors="white", linewidths=0.3)

        # Annotation
        if annotated < max_ann and id(t) in annotate_set:
            _annotate_trade(ax, t, view)
            annotated += 1

    # Deception warning markers
    for dt in deception_dates:
        if dt >= cutoff and dt in view.index:
            ax.scatter(dt, view.at[dt, "Close"], marker="D", color=DECEPTION_COLOR,
                       s=60, zorder=6, edgecolors="#ff8f00", linewidths=0.8)

    ax.set_ylabel("Price (USD)", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=7)

    # Legend
    handles = [
        mpatches.Patch(color=LONG_COLOR,  alpha=0.7, label="LONG (Follower)"),
        mpatches.Patch(color=SHORT_COLOR, alpha=0.7, label="SHORT (Follower)"),
        mpatches.Patch(color=DECEPTION_COLOR, alpha=0.7, label="Deception Warning"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=7, framealpha=0.6)


def _annotate_trade(ax, t: Trade, view: pd.DataFrame):
    direction_label = "LONG  " if t.direction == 1 else "SHORT "
    color = LONG_COLOR if t.direction == 1 else SHORT_COLOR

    headline = t.news_headline[:55] if t.news_headline else "MA Signal"
    source_str = f"[{t.news_source[:18]}]" if t.news_source else ""
    tier_str = f"T{t.news_tier}" if t.news_tier else "MA"

    label_lines = [
        f"{direction_label} ({tier_str})",
        f"{headline}",
        source_str,
    ]
    label = "\n".join(l for l in label_lines if l)

    y_base = t.entry_price
    y_min  = float(view["Low"].min())
    y_max  = float(view["High"].max())
    y_range = y_max - y_min

    # Place above for long, below for short
    offset = y_range * (0.12 if t.direction == 1 else -0.12)
    y_ann  = y_base + offset

    try:
        ax.annotate(
            label,
            xy=(t.entry_date, y_base),
            xytext=(t.entry_date, y_ann),
            fontsize=6.5,
            color=color,
            ha="center",
            va="bottom" if t.direction == 1 else "top",
            alpha=ANNOTATION_ALPHA,
            arrowprops=dict(
                arrowstyle="->",
                color=color,
                lw=0.8,
                alpha=0.7,
            ),
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="#0d1117",
                edgecolor=color,
                alpha=0.85,
                linewidth=0.8,
            ),
            zorder=10,
        )
    except Exception:
        pass


def _plot_pnl_panel(ax, follower: BacktestResult, contrarian: BacktestResult):
    if not follower.equity.empty:
        pnl_f = (follower.equity / follower.equity.iloc[0] - 1) * 100
        ax.plot(pnl_f.index, pnl_f.values, color="#00E676", linewidth=1.0,
                label=f"Follower ({follower.total_return_pct():+.1f}%)")

    if not contrarian.equity.empty:
        pnl_c = (contrarian.equity / contrarian.equity.iloc[0] - 1) * 100
        ax.plot(pnl_c.index, pnl_c.values, color="#FF5252", linewidth=1.0,
                linestyle="--", label=f"Contrarian ({contrarian.total_return_pct():+.1f}%)")

    ax.axhline(0, color="#555", linewidth=0.6, linestyle=":")
    ax.fill_between(
        pnl_f.index if not follower.equity.empty else [],
        pnl_f.values if not follower.equity.empty else [],
        0,
        alpha=0.08,
        color="#00E676" if not follower.equity.empty and pnl_f.iloc[-1] >= 0 else "#FF5252",
    )
    ax.set_ylabel("PnL %", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=7, framealpha=0.6)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=7)


def _plot_drawdown_panel(ax, follower: BacktestResult, contrarian: BacktestResult):
    for res, color, label, ls in [
        (follower,   "#00E676", "Follower DD",   "-"),
        (contrarian, "#FF5252", "Contrarian DD", "--"),
    ]:
        if res.equity.empty or len(res.equity) < 2:
            continue
        peak = res.equity.expanding().max()
        dd = (res.equity - peak) / peak * 100
        ax.fill_between(dd.index, dd.values, 0, alpha=0.25, color=color)
        ax.plot(dd.index, dd.values, color=color, linewidth=0.8, linestyle=ls,
                label=f"{label} ({res.max_drawdown_pct():.1f}%)")

    ax.set_ylabel("Drawdown %", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=7, framealpha=0.6)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=7)


def generate_chart(
    asset: str,
    timeframe_key: str,
    df: pd.DataFrame,
    follower: BacktestResult,
    contrarian: BacktestResult,
    tf_config: dict,
    deception_score: float,
    deception_reason: str,
    deception_dates: list,
    show: bool = False,
) -> Path:
    _, _, asset_label, unit = ASSET_TICKERS.get(asset, ("", "", asset.upper(), "USD"))
    tf_label   = tf_config["label"]
    tf_subtitle = tf_config["subtitle"]

    fig = plt.figure(figsize=(17, 13), facecolor="#0d1117")
    fig.suptitle(
        f"{asset_label}  |  {tf_label}  |  Follower vs Contrarian  |  Leverage: {LEVERAGE:.0f}x",
        fontsize=12, color="#c9d1d9", fontweight="bold", y=0.98,
    )

    gs = gridspec.GridSpec(
        3, 1,
        figure=fig,
        height_ratios=[3, 1, 1],
        hspace=0.08,
    )
    ax_price = fig.add_subplot(gs[0])
    ax_pnl   = fig.add_subplot(gs[1], sharex=ax_price)
    ax_dd    = fig.add_subplot(gs[2], sharex=ax_price)

    _plot_price_panel(ax_price, df, tf_config, follower, contrarian, deception_dates)
    _plot_pnl_panel(ax_pnl, follower, contrarian)
    _plot_drawdown_panel(ax_dd, follower, contrarian)

    # Subtitle + deception warning
    dec_text = ""
    if deception_score >= DECEPTION_THRESHOLD:
        dec_text = f"  [!] DECEPTION RISK: {deception_reason}"
    ax_price.set_title(
        f"{tf_subtitle}{dec_text}",
        fontsize=8, color=DECEPTION_COLOR if dec_text else "#8b949e", pad=4,
    )

    # Deception legend entry
    fast, slow = tf_config["ema_fast"], tf_config["ema_slow"]
    ax_price.set_title(
        f"EMA{fast} / EMA{slow} crossover signals  |  {tf_subtitle}",
        fontsize=8, color="#8b949e", pad=4,
    )

    plt.setp(ax_price.get_xticklabels(), visible=False)
    plt.setp(ax_pnl.get_xticklabels(),   visible=False)

    fname = CHARTS_DIR / f"{asset}_{timeframe_key}.png"
    plt.savefig(fname, dpi=140, bbox_inches="tight", facecolor="#0d1117")
    if show:
        plt.show()
    plt.close(fig)
    logger.info("Chart saved: %s", fname)
    return fname


# ─────────────────────────────────────────────────────────────────────────────
# TERMINAL SUMMARY (Rich tables)
# ─────────────────────────────────────────────────────────────────────────────

def _fmt_usd(v: float) -> str:
    sign = "+" if v >= 0 else ""
    return f"{sign}${v:,.0f}"

def _fmt_pct(v: float) -> str:
    sign = "+" if v >= 0 else ""
    return f"{sign}{v:.2f}%"

def _color_val(v: float, positive: str = "green", negative: str = "red") -> str:
    color = positive if v >= 0 else negative
    return color


def print_summary_table(
    asset: str,
    timeframe_key: str,
    follower: BacktestResult,
    contrarian: BacktestResult,
    deception_score: float,
    deception_reason: str,
):
    _, _, asset_label, unit = ASSET_TICKERS.get(asset, ("", "", asset.upper(), "USD"))
    tf = TIMEFRAME_CONFIGS[timeframe_key]

    title = (
        f"[bold cyan]{asset_label}[/bold cyan]  |  "
        f"[bold]{tf['label']}[/bold]  |  "
        f"Leverage: {LEVERAGE:.0f}x  |  Capital: ${INITIAL_CAPITAL:,.0f}"
    )
    console.print(Panel(title, border_style="cyan", padding=(0, 1)))

    if deception_score >= DECEPTION_THRESHOLD:
        console.print(
            f"  [bold yellow][!] DECEPTION / MANIPULATION RISK[/bold yellow]  "
            f"score={deception_score:.3f}  |  {deception_reason}"
        )
        console.print()

    table = Table(
        box=box.DOUBLE_EDGE, show_header=True, header_style="bold magenta",
        expand=True, title="[bold]Strategy Comparison[/bold]",
    )
    table.add_column("Metric",             style="dim",       min_width=26)
    table.add_column("Follower (3x)",      justify="right",   min_width=18)
    table.add_column("Contrarian (3x)",    justify="right",   min_width=18)

    def row(label, f_val, c_val, fmt_fn=str, higher_is_better=True):
        try:
            fv = float(f_val)
            cv = float(c_val)
            f_str = fmt_fn(fv)
            c_str = fmt_fn(cv)
            f_color = "green" if (fv >= cv if higher_is_better else fv <= cv) else "red"
            c_color = "green" if (cv >= fv if higher_is_better else cv <= fv) else "red"
            table.add_row(label,
                          f"[{f_color}]{f_str}[/]",
                          f"[{c_color}]{c_str}[/]")
        except Exception:
            table.add_row(label, str(f_val), str(c_val))

    f, c = follower, contrarian

    row("Total Return",            f.total_return_pct(),   c.total_return_pct(),   _fmt_pct)
    row("Total PnL (USD)",         f.total_pnl_usd(),      c.total_pnl_usd(),      _fmt_usd)
    row("Sharpe Ratio",            f.sharpe(),             c.sharpe(),             lambda x: f"{x:.3f}")
    row("Profit Factor",           f.profit_factor(),      c.profit_factor(),      lambda x: f"{x:.2f}" if x < 999 else "inf")
    row("Win Rate",                f.win_rate(),           c.win_rate(),           lambda x: f"{x:.1f}%")
    row("Max Drawdown",            f.max_drawdown_pct(),   c.max_drawdown_pct(),   lambda x: f"{x:.2f}%", higher_is_better=False)
    row("Max DD Duration (bars)",  f.max_drawdown_duration(), c.max_drawdown_duration(), str, higher_is_better=False)
    row("Total Trades",            len(f.closed),          len(c.closed),          str)
    row("News-Driven Trades",      f.news_driven_count(),  c.news_driven_count(),  str)
    row("Avg Trade Duration (d)",  f.avg_duration(),       c.avg_duration(),       lambda x: f"{x:.1f}d")

    best_f = f.best_trade()
    best_c = c.best_trade()
    worst_f = f.worst_trade()
    worst_c = c.worst_trade()

    table.add_row("[bold]Best Trade[/bold]",
                  f"[green]{_fmt_usd(best_f.pnl_usd)}[/]" if best_f else "--",
                  f"[green]{_fmt_usd(best_c.pnl_usd)}[/]" if best_c else "--")
    table.add_row("[bold]Worst Trade[/bold]",
                  f"[red]{_fmt_usd(worst_f.pnl_usd)}[/]" if worst_f else "--",
                  f"[red]{_fmt_usd(worst_c.pnl_usd)}[/]" if worst_c else "--")

    open_f = f.open_trades
    open_c = c.open_trades
    table.add_row("Open Positions",
                  f"[yellow]{len(open_f)} {('LONG' if open_f[0].direction==1 else 'SHORT') if open_f else ''}[/]",
                  f"[yellow]{len(open_c)} {('LONG' if open_c[0].direction==1 else 'SHORT') if open_c else ''}[/]")

    console.print(table)

    # Top trades detail
    if f.closed:
        _print_trade_log(f, "Follower", asset_label, timeframe_key)
    console.print()


def _print_trade_log(result: BacktestResult, strategy_name: str, asset_label: str, tf_key: str):
    table = Table(
        title=f"[bold]{strategy_name} — Trade Log ({asset_label} / {TIMEFRAME_CONFIGS[tf_key]['label']})[/bold]",
        box=box.SIMPLE_HEAVY, show_header=True, header_style="bold blue", expand=True,
    )
    table.add_column("Dir",     width=6,  justify="center")
    table.add_column("Entry",   width=12)
    table.add_column("Exit",    width=12)
    table.add_column("Days",    width=5,  justify="right")
    table.add_column("Entr Px", width=10, justify="right")
    table.add_column("Exit Px", width=10, justify="right")
    table.add_column("PnL %",   width=9,  justify="right")
    table.add_column("PnL USD", width=10, justify="right")
    table.add_column("Type",    width=5,  justify="center")
    table.add_column("News / Signal",                      ratio=1, no_wrap=True)

    sorted_trades = sorted(result.closed, key=lambda t: t.entry_date)
    for t in sorted_trades:
        dir_color  = "bright_green" if t.direction == 1 else "bright_red"
        pnl_color  = "green" if t.pnl_usd >= 0 else "red"
        type_label = "[cyan]NEWS[/]" if t.signal_type == "news" else "[dim]MA[/dim]"
        dec_marker = " [yellow][!][/]" if t.deception_flag else ""

        headline = (t.news_headline or "")[:80]
        if t.signal_type == "news" and t.news_source:
            source_str = f"[{t.news_source[:16]}] "
        else:
            source_str = ""

        table.add_row(
            f"[{dir_color}]{t.direction_label}[/]",
            t.entry_date.strftime("%Y-%m-%d"),
            t.exit_date.strftime("%Y-%m-%d") if t.exit_date else "--",
            str(t.duration_days),
            f"${t.entry_price:,.2f}",
            f"${t.exit_price:,.2f}" if t.exit_price else "--",
            f"[{pnl_color}]{_fmt_pct(t.pnl_pct)}[/]",
            f"[{pnl_color}]{_fmt_usd(t.pnl_usd)}[/]",
            f"{type_label}{dec_marker}",
            f"[dim]{source_str}[/dim]{headline}",
        )

    console.print(table)


def print_deception_report(
    ranked_items: list,
    deception_score: float,
    deception_reason: str,
):
    console.print(Rule("[bold yellow]Source Quality & Deception Analysis[/bold yellow]", style="yellow"))

    from collections import Counter
    tier_counts = Counter(i.source_tier.value for i in ranked_items)
    avg_by_tier: dict[int, list] = {}
    for item in ranked_items:
        avg_by_tier.setdefault(item.source_tier.value, []).append(item.sentiment_score)

    tier_names = {
        1: "T1 Exchange/Official",
        2: "T2 Wire Services",
        3: "T3 Financial Press",
        4: "T4 General Media",
        5: "T5 Social (X/Twitter)",
    }

    table = Table(box=box.SIMPLE_HEAVY, expand=True, title="[bold]Source Tier Sentiment Breakdown[/bold]")
    table.add_column("Tier",       min_width=22)
    table.add_column("Articles",   width=10, justify="right")
    table.add_column("Avg Sent.",  width=12, justify="right")
    table.add_column("Worthiness", min_width=20)

    for tier_num in sorted(tier_counts.keys()):
        scores = avg_by_tier.get(tier_num, [])
        avg_s = np.mean(scores) if scores else 0.0
        count = tier_counts[tier_num]
        color = "green" if avg_s > 0.05 else "red" if avg_s < -0.05 else "yellow"
        worthiness_map = {
            1: "[bright_cyan]Daily + Medium + Long[/]",
            2: "[cyan]Daily + Medium + Long[/]",
            3: "[blue]Daily + Medium[/]",
            4: "[white]Daily only[/]",
            5: "[dim]Noise filter / caution[/]",
        }
        table.add_row(
            tier_names.get(tier_num, f"T{tier_num}"),
            str(count),
            f"[{color}]{avg_s:+.3f}[/]",
            worthiness_map.get(tier_num, "--"),
        )

    console.print(table)

    if deception_score >= DECEPTION_THRESHOLD:
        console.print(
            Panel(
                f"[bold yellow]MANIPULATION / DECEPTION RISK DETECTED[/bold yellow]\n\n"
                f"Divergence score: [bold]{deception_score:.3f}[/bold]  (threshold: {DECEPTION_THRESHOLD:.2f})\n"
                f"Reason: {deception_reason}\n\n"
                f"[dim]Recommendation: Reduce position size. "
                f"Prefer T1-T2 signals only. Avoid following social media.[/dim]",
                border_style="yellow",
            )
        )
    else:
        console.print(
            f"  [green]Source consensus looks healthy[/green]  "
            f"(divergence={deception_score:.3f}, threshold={DECEPTION_THRESHOLD:.2f})"
        )
    console.print()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

async def _run_news_pipeline() -> tuple[list, dict]:
    """Run the full news pipeline and return (ranked_items, signals_by_asset)."""
    from src.models.news_item import Asset
    from src.processors.ranker import aggregate_signal, deduplicate, rank
    from src.processors.sentiment import analyze_batch
    from src.scrapers.newsapi_scraper import fetch_newsapi
    from src.scrapers.rss_scraper import fetch_all_rss
    from src.scrapers.twitter_scraper import fetch_twitter

    raw, _, _ = await asyncio.gather(
        asyncio.gather(fetch_all_rss(), fetch_newsapi(), fetch_twitter(), return_exceptions=True),
        asyncio.sleep(0),
        asyncio.sleep(0),
    )
    raw = raw[0] if isinstance(raw, tuple) else raw

    all_items = []
    for r in raw:
        if isinstance(r, list):
            all_items.extend(r)

    unique  = deduplicate(all_items)
    analyzed = analyze_batch(unique)
    ranked  = rank(analyzed)

    from src.main import TRACKED_ASSETS
    signals = {asset: aggregate_signal(ranked, asset) for asset in TRACKED_ASSETS}
    return ranked, signals


def main():
    parser = argparse.ArgumentParser(description="MarketInfoGatherer — Backtesting Engine")
    parser.add_argument("--assets",     nargs="+", default=["gold"],
                        help=f"Assets to backtest. Choices: {', '.join(ASSET_TICKERS.keys())}")
    parser.add_argument("--timeframe",  choices=["daily", "medium", "long", "all"], default="all",
                        help="Timeframe to run")
    parser.add_argument("--capital",    type=float, default=INITIAL_CAPITAL,
                        help=f"Starting capital (default: {INITIAL_CAPITAL:,.0f})")
    parser.add_argument("--no-news",    action="store_true",
                        help="Skip live news fetch — use MA signals only")
    parser.add_argument("--show",       action="store_true",
                        help="Open charts interactively")
    args = parser.parse_args()

    capital = args.capital

    timeframes = (
        list(TIMEFRAME_CONFIGS.keys()) if args.timeframe == "all"
        else [args.timeframe]
    )

    # Validate assets
    valid_assets = []
    for a in args.assets:
        if a not in ASSET_TICKERS:
            console.print(f"[red]Unknown asset: {a!r}. Valid: {', '.join(ASSET_TICKERS.keys())}[/red]")
        else:
            valid_assets.append(a)
    if not valid_assets:
        sys.exit(1)

    # ── Live news pipeline ────────────────────────────────────────────────────
    ranked_items, news_signals = [], {}
    if not args.no_news:
        console.print(Rule("[cyan]Running Live News Pipeline[/cyan]", style="cyan"))
        try:
            ranked_items, news_signals = asyncio.run(_run_news_pipeline())
            console.print(
                f"  [green]OK[/green] {len(ranked_items)} articles processed"
            )
        except Exception as exc:
            logger.error("News pipeline failed: %s", exc)
            console.print(f"  [yellow]News pipeline failed ({exc}). Using MA signals only.[/yellow]")
    else:
        console.print("[yellow]Skipping live news fetch — MA signals only[/yellow]")

    # ── Deception analysis ────────────────────────────────────────────────────
    deception_score, deception_reason = compute_deception_score(ranked_items)
    if ranked_items:
        print_deception_report(ranked_items, deception_score, deception_reason)

    # ── Per-asset, per-timeframe backtests ────────────────────────────────────
    chart_paths = []
    for asset in valid_assets:
        _, _, asset_label, unit = ASSET_TICKERS[asset]
        console.print(Rule(f"[bold white]{asset_label}[/bold white]", style="white"))

        # Get news signal for this asset
        from src.models.news_item import Asset as AssetEnum
        asset_enum_map = {
            "gold": AssetEnum.GOLD, "silver": AssetEnum.SILVER,
            "platinum": AssetEnum.PLATINUM, "palladium": AssetEnum.PALLADIUM,
            "oil_wti": AssetEnum.OIL_WTI, "oil_brent": AssetEnum.OIL_BRENT,
            "natural_gas": AssetEnum.NATURAL_GAS,
        }
        asset_enum = asset_enum_map.get(asset)
        current_news_sig = news_signals.get(asset_enum, {}) if asset_enum else {}

        for tf_key in timeframes:
            tf_config = TIMEFRAME_CONFIGS[tf_key]
            console.print(f"\n  [dim]Timeframe:[/dim] [bold]{tf_config['label']}[/bold]")

            # Fetch price data
            price_df = fetch_price_data(asset, tf_config["history_days"])
            if price_df is None or len(price_df) < 10:
                console.print(f"  [red]Insufficient price data for {asset_label}[/red]")
                continue

            # Compute EMAs + MA signals
            all_ema_periods = list({
                tf_config["ema_fast"], tf_config["ema_slow"],
                *tf_config.get("ema_extra", [])
            })
            price_df = generate_ma_signals(price_df, tf_config["ema_fast"], tf_config["ema_slow"])
            price_df = compute_emas(price_df, all_ema_periods)

            # Inject current news signal if worthy
            if current_news_sig and ranked_items:
                price_df = inject_news_signal(price_df, current_news_sig, ranked_items, tf_config)

            # Flag deception on current bar if applicable
            if deception_score >= DECEPTION_THRESHOLD:
                price_df.at[price_df.index[-1], "deception_flag"] = True

            # Track deception dates (current bar only — we don't have historical news)
            deception_dates = [price_df.index[-1]] if deception_score >= DECEPTION_THRESHOLD else []

            # Run both strategies
            follower   = run_backtest(price_df, "follower",   tf_config, asset_label, tf_key)
            contrarian = run_backtest(price_df, "contrarian", tf_config, asset_label, tf_key)

            # Print summary
            print_summary_table(
                asset, tf_key, follower, contrarian,
                deception_score, deception_reason
            )

            # Generate chart
            chart_path = generate_chart(
                asset, tf_key,
                price_df, follower, contrarian,
                tf_config,
                deception_score, deception_reason, deception_dates,
                show=args.show,
            )
            chart_paths.append(chart_path)

    # ── Final summary ─────────────────────────────────────────────────────────
    console.print(Rule("[bold cyan]Backtest Complete[/bold cyan]", style="cyan"))
    console.print(f"\n  Charts saved to: [bold]{CHARTS_DIR.resolve()}[/bold]")
    for p in chart_paths:
        console.print(f"    [dim]{p}[/dim]")

    if deception_score >= DECEPTION_THRESHOLD:
        console.print(
            f"\n  [bold yellow][!] DECEPTION ALERT:[/bold yellow] "
            f"High source divergence detected ({deception_score:.3f}). "
            f"Treat all current signals with extra caution.\n"
        )

    console.print(
        f"\n  [dim]Note: Historical trades use EMA crossovers as signal proxy. "
        f"Current-period trades marked [cyan]NEWS[/cyan] use live pipeline signals. "
        f"Backtest assumes no slippage or transaction costs. Results are not financial advice.[/dim]\n"
    )


if __name__ == "__main__":
    main()
