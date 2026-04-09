"""
Chart diagnostic tool.

Generates a PNG chart showing:
  - Candlestick bars
  - Volume histogram (bottom panel)
  - Volume Profile (horizontal bars on the right)
  - HVN zones (green), LVN zones (red), POC line (orange), VA band (blue)
  - Detected signals overlaid on the chart

Usage:
    # With synthetic data (for testing the detector):
    python chart_diagnostic.py --demo

    # With JSON data from TradingView MCP CLI:
    tv data_get_ohlcv --count 120 --json | python chart_diagnostic.py

    # Load from file:
    python chart_diagnostic.py --input bars.json --output charts/my_chart.png

Requirements: matplotlib, numpy  (pip install matplotlib numpy)
"""

import argparse
import json
import math
import os
import sys
from datetime import datetime

try:
    import matplotlib
    matplotlib.use("Agg")          # non-interactive backend (safe for headless)
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.patches import FancyArrowPatch
    import numpy as np
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

from volume_profile import compute_volume_profile, VolumeProfile
from signal_detector import SignalParams, detect_signals


# ---------------------------------------------------------------------------
# Demo data generator
# ---------------------------------------------------------------------------

def _generate_demo_bars(n: int = 150, seed: int = 42) -> list:
    """Generate synthetic OHLCV bars for offline testing."""
    import random
    random.seed(seed)

    price = 4500.0
    bars = []
    base_vol = 5000

    for i in range(n):
        # Add some structure: a support zone around 4400 and resistance around 4600
        if price < 4380:
            bias = 0.003
        elif price > 4620:
            bias = -0.003
        else:
            bias = random.uniform(-0.002, 0.002)

        change = random.gauss(bias, 0.008)
        open_ = price
        close = round(price * (1 + change), 2)
        high = round(max(open_, close) * (1 + random.uniform(0.001, 0.006)), 2)
        low = round(min(open_, close) * (1 - random.uniform(0.001, 0.006)), 2)

        # Volume spikes near key levels (simulate HVN around 4500)
        dist_from_4500 = abs(price - 4500)
        vol_mult = max(0.3, 2.0 - dist_from_4500 / 200)
        volume = int(base_vol * vol_mult * random.uniform(0.6, 1.8))

        bars.append({
            "time": 1700000000 + i * 300,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        })
        price = close

    return bars


# ---------------------------------------------------------------------------
# Chart rendering
# ---------------------------------------------------------------------------

def render_chart(bars: list, output_path: str = None, params: SignalParams = None) -> str:
    """
    Render a diagnostic chart to a PNG file.

    Args:
        bars:        OHLCV list
        output_path: Path to write PNG (auto-generated if None)
        params:      SignalParams (defaults used if None)

    Returns:
        Path to the saved PNG file.
    """
    if not HAS_MATPLOTLIB:
        print("ERROR: matplotlib is not installed. Run: pip install matplotlib numpy")
        sys.exit(1)

    if params is None:
        params = SignalParams()

    if len(bars) < params.profile_bars + params.signal_bars + 5:
        print(f"WARNING: Only {len(bars)} bars — chart may be sparse.")

    # Run detector
    result = detect_signals(bars, params=params, debug=True)
    vp: VolumeProfile = result["profile"]
    signals = result["signals"]
    rejected = result.get("rejected", [])

    # Display window: last 80 bars for readability
    display_bars = bars[-80:]
    offset = len(bars) - len(display_bars)

    # ----------------------------------------------------------------
    # Layout: 3 rows — main chart (60%), volume (20%), profile (20%)
    # ----------------------------------------------------------------
    fig = plt.figure(figsize=(18, 10), facecolor="#1a1a2e")
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[4, 1],
        width_ratios=[5, 1],
        hspace=0.05,
        wspace=0.02,
    )

    ax_main = fig.add_subplot(gs[0, 0])
    ax_vol  = fig.add_subplot(gs[1, 0], sharex=ax_main)
    ax_vp   = fig.add_subplot(gs[0, 1])
    ax_vp2  = fig.add_subplot(gs[1, 1])

    bg   = "#1a1a2e"
    bull = "#26a69a"
    bear = "#ef5350"
    text_c = "#e0e0e0"
    grid_c = "#2d2d4e"

    for ax in [ax_main, ax_vol, ax_vp, ax_vp2]:
        ax.set_facecolor(bg)
        ax.tick_params(colors=text_c)
        ax.spines["bottom"].set_color(grid_c)
        ax.spines["top"].set_color(grid_c)
        ax.spines["left"].set_color(grid_c)
        ax.spines["right"].set_color(grid_c)

    # ----------------------------------------------------------------
    # Main chart — candlesticks
    # ----------------------------------------------------------------
    xs = list(range(len(display_bars)))

    for i, bar in enumerate(display_bars):
        color = bull if bar["close"] >= bar["open"] else bear
        # Wick
        ax_main.plot([i, i], [bar["low"], bar["high"]], color=color, linewidth=0.8)
        # Body
        body_low  = min(bar["open"], bar["close"])
        body_high = max(bar["open"], bar["close"])
        body_h = max(body_high - body_low, (bar["high"] - bar["low"]) * 0.003)
        rect = mpatches.Rectangle(
            (i - 0.35, body_low), 0.7, body_h,
            color=color, zorder=2
        )
        ax_main.add_patch(rect)

    # VP levels as horizontal spans
    price_range = vp.price_high - vp.price_low
    bin_size = price_range / len(vp.levels)

    for lvl in vp.levels:
        if lvl.is_hvn:
            ax_main.axhspan(lvl.price_low, lvl.price_high,
                            alpha=0.12, color="#26a69a", zorder=0)
        elif lvl.is_lvn:
            ax_main.axhspan(lvl.price_low, lvl.price_high,
                            alpha=0.10, color="#ef5350", zorder=0)

    # Value area band
    ax_main.axhspan(vp.val, vp.vah, alpha=0.06, color="#3f88c5", zorder=0)

    # POC line
    ax_main.axhline(vp.poc, color="#ff9800", linewidth=1.2, linestyle="--",
                    alpha=0.9, zorder=3, label=f"POC {vp.poc:.2f}")
    # VAH/VAL lines
    ax_main.axhline(vp.vah, color="#3f88c5", linewidth=0.8, linestyle=":",
                    alpha=0.7, label=f"VAH {vp.vah:.2f}")
    ax_main.axhline(vp.val, color="#3f88c5", linewidth=0.8, linestyle=":",
                    alpha=0.7, label=f"VAL {vp.val:.2f}")

    # LVN price lines
    for lvn in vp.lvns:
        ax_main.axhline(lvn, color="#ef5350", linewidth=0.6, linestyle=":",
                        alpha=0.5, zorder=1)

    # Signals
    sig_markers = {
        "LVN_REJECTION_LONG":  ("^", bull,  "LVN Long"),
        "LVN_REJECTION_SHORT": ("v", bear,  "LVN Short"),
        "POC_SUPPORT":         ("^", "#ff9800", "POC Sup"),
        "POC_RESISTANCE":      ("v", "#ff9800", "POC Res"),
        "HVN_BREAKOUT_LONG":   ("D", bull,  "HVN BO↑"),
        "HVN_BREAKOUT_SHORT":  ("D", bear,  "HVN BO↓"),
    }
    for sig in signals:
        plot_idx = sig.bar_index - offset
        if 0 <= plot_idx < len(display_bars):
            mk, col, lbl = sig_markers.get(sig.signal_type, ("o", "white", sig.signal_type))
            y_off = -0.003 if "LONG" in sig.signal_type or "SUPPORT" in sig.signal_type else 0.003
            y_pos = sig.price * (1 + y_off)
            ax_main.plot(plot_idx, y_pos, marker=mk, color=col, markersize=10,
                         zorder=10, markeredgecolor="white", markeredgewidth=0.5,
                         label=f"{lbl} conf={sig.confidence:.2f}")

    ax_main.set_ylabel("Price", color=text_c, fontsize=9)
    ax_main.yaxis.set_label_position("right")
    ax_main.yaxis.tick_right()
    ax_main.grid(True, color=grid_c, linewidth=0.4, alpha=0.6)

    # Deduplicate legend entries
    handles, labels = ax_main.get_legend_handles_labels()
    seen_lbl = {}
    for h, l in zip(handles, labels):
        if l not in seen_lbl:
            seen_lbl[l] = h
    ax_main.legend(
        list(seen_lbl.values()), list(seen_lbl.keys()),
        facecolor="#2d2d4e", labelcolor=text_c, fontsize=7,
        loc="upper left", ncol=2,
    )

    title = (
        f"Volume Profile Diagnostic  |  {len(bars)} bars  |  "
        f"{len(signals)} signals  |  {len(rejected)} rejected bars"
    )
    ax_main.set_title(title, color=text_c, fontsize=10, pad=6)

    # ----------------------------------------------------------------
    # Volume bars
    # ----------------------------------------------------------------
    vol_colors = [bull if b["close"] >= b["open"] else bear for b in display_bars]
    ax_vol.bar(xs, [b["volume"] for b in display_bars], color=vol_colors, width=0.7, alpha=0.8)
    ax_vol.axhline(vp.mean_volume, color="#ff9800", linewidth=0.8, linestyle="--", alpha=0.7)
    ax_vol.set_ylabel("Volume", color=text_c, fontsize=8)
    ax_vol.yaxis.set_label_position("right")
    ax_vol.yaxis.tick_right()
    ax_vol.grid(True, color=grid_c, linewidth=0.3, alpha=0.5)

    # ----------------------------------------------------------------
    # VP sidebar
    # ----------------------------------------------------------------
    vols = [lvl.volume for lvl in vp.levels]
    max_vol = max(vols) if vols else 1
    prices = [lvl.price for lvl in vp.levels]
    colors_vp = []
    for lvl in vp.levels:
        if lvl.is_poc:
            colors_vp.append("#ff9800")
        elif lvl.is_hvn:
            colors_vp.append(bull)
        elif lvl.is_lvn:
            colors_vp.append(bear)
        else:
            colors_vp.append("#5c6bc0")

    bar_heights = [bin_size * 0.9] * len(vp.levels)
    ax_vp.barh(prices, vols, height=bar_heights, color=colors_vp, alpha=0.8)
    ax_vp.set_ylim(ax_main.get_ylim())
    ax_vp.set_title("VP", color=text_c, fontsize=8, pad=4)
    ax_vp.tick_params(labelleft=False, labelright=True, labelsize=6)
    ax_vp.grid(True, color=grid_c, linewidth=0.3, alpha=0.4)

    # Legend for VP colors
    legend_patches = [
        mpatches.Patch(color="#ff9800", label="POC"),
        mpatches.Patch(color=bull,      label="HVN"),
        mpatches.Patch(color=bear,      label="LVN"),
        mpatches.Patch(color="#3f88c5", label="VA"),
    ]
    ax_vp2.legend(handles=legend_patches, facecolor=bg, labelcolor=text_c,
                  fontsize=7, loc="center", frameon=False)
    ax_vp2.axis("off")

    # ----------------------------------------------------------------
    # X-axis: show time labels
    # ----------------------------------------------------------------
    tick_step = max(1, len(display_bars) // 8)
    tick_positions = list(range(0, len(display_bars), tick_step))
    tick_labels = []
    for tp in tick_positions:
        t = display_bars[tp].get("time", 0)
        try:
            tick_labels.append(datetime.utcfromtimestamp(t).strftime("%m/%d %H:%M"))
        except Exception:
            tick_labels.append(str(tp))

    ax_vol.set_xticks(tick_positions)
    ax_vol.set_xticklabels(tick_labels, rotation=30, ha="right",
                           color=text_c, fontsize=7)
    plt.setp(ax_main.get_xticklabels(), visible=False)

    # ----------------------------------------------------------------
    # Save
    # ----------------------------------------------------------------
    if output_path is None:
        os.makedirs("charts", exist_ok=True)
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        output_path = f"charts/diagnostic_{ts}.png"

    fig.savefig(output_path, dpi=130, bbox_inches="tight", facecolor=bg)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Volume Profile diagnostic chart generator")
    parser.add_argument("--demo",   action="store_true", help="Use synthetic demo data")
    parser.add_argument("--input",  help="Path to JSON file with OHLCV bars")
    parser.add_argument("--output", help="Output PNG path (default: charts/diagnostic_<ts>.png)")
    parser.add_argument("--bars",   type=int, default=150, help="Number of demo bars (default 150)")
    parser.add_argument("--debug",  action="store_true", help="Print signal detector debug report")
    parser.add_argument("--lvn-prox",  type=float, default=0.020, help="LVN proximity % (default 0.020)")
    parser.add_argument("--poc-prox",  type=float, default=0.015, help="POC proximity % (default 0.015)")
    parser.add_argument("--vol-mult",  type=float, default=1.30,  help="Volume multiplier (default 1.30)")
    parser.add_argument("--body-min",  type=float, default=0.25,  help="Min body ratio (default 0.25)")
    args = parser.parse_args()

    params = SignalParams(
        lvn_proximity_pct=args.lvn_prox,
        poc_proximity_pct=args.poc_prox,
        volume_multiplier=args.vol_mult,
        body_ratio_min=args.body_min,
    )

    # Load bars
    if args.demo:
        bars = _generate_demo_bars(n=args.bars)
        print(f"Generated {len(bars)} synthetic bars.")
    elif args.input:
        with open(args.input) as f:
            raw = json.load(f)
        # Accept {"bars": [...]} or plain list
        bars = raw.get("bars", raw) if isinstance(raw, dict) else raw
        print(f"Loaded {len(bars)} bars from {args.input}")
    else:
        # Read stdin (piped from `tv data_get_ohlcv --json`)
        try:
            raw = json.load(sys.stdin)
            bars = raw.get("bars", raw) if isinstance(raw, dict) else raw
            print(f"Read {len(bars)} bars from stdin.")
        except json.JSONDecodeError:
            print("ERROR: No input. Use --demo, --input <file>, or pipe JSON from `tv data_get_ohlcv`.")
            sys.exit(1)

    if args.debug:
        from signal_detector import print_debug_report
        print_debug_report(bars, params=params)

    out = render_chart(bars, output_path=args.output, params=params)
    print(f"Chart saved → {out}")


if __name__ == "__main__":
    main()
