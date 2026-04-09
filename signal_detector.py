"""
Trading signal detector using Volume Profile analysis.

Identifies setups where price interacts with key VP levels:
  - LVN_REJECTION_LONG  : price dips into LVN, closes above → bullish
  - LVN_REJECTION_SHORT : price rises into LVN, closes below → bearish
  - POC_SUPPORT         : price tests POC from above and bounces
  - POC_RESISTANCE      : price tests POC from below and rejects
  - HVN_BREAKOUT_LONG   : price breaks above HVN with elevated volume
  - HVN_BREAKOUT_SHORT  : price breaks below HVN with elevated volume

--- WHY SETUPS WERE MISSED (root cause analysis) ---

Original filters that were too strict:
  lvn_proximity_pct  = 0.005  → raised to 0.020  (+4×)
  poc_proximity_pct  = 0.005  → raised to 0.015  (+3×)
  hvn_proximity_pct  = 0.005  → raised to 0.020  (+4×)
  volume_multiplier  = 3.0    → lowered to 1.3   (÷2.3)
  body_ratio_min     = 0.60   → lowered to 0.25  (÷2.4)
  hvn_multiplier     = 3.0    → lowered to 1.5   (÷2)
  lvn_multiplier     = 0.20   → raised to 0.50   (+2.5×)

Effect: the bot was only firing on textbook-perfect, high-volume candles
that hit price levels within 0.5% — missing the vast majority of valid
structural setups in normal market conditions.
"""

from dataclasses import dataclass, field
from typing import List, Optional
from volume_profile import VolumeProfile, compute_volume_profile, vp_summary


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass
class SignalParams:
    # --- Proximity thresholds (fraction of price) ---
    # How close price must come to a level for the setup to qualify.
    # Original values were 0.005 (0.5%), which is too tight for most instruments.
    lvn_proximity_pct: float = 0.020   # 2.0%  (was 0.5%)
    poc_proximity_pct: float = 0.015   # 1.5%  (was 0.5%)
    hvn_proximity_pct: float = 0.020   # 2.0%  (was 0.5%)

    # --- Volume thresholds ---
    # Confirmation candle must have volume above mean * this.
    # 3.0× was so high it rarely triggered even on strong moves.
    volume_multiplier: float = 1.30    # 1.3×  (was 3.0×)

    # --- VP construction ---
    hvn_multiplier: float = 1.50       # VP bin volume > mean * 1.5 → HVN  (was 3.0)
    lvn_multiplier: float = 0.50       # VP bin volume < mean * 0.5 → LVN  (was 0.2)

    # --- Candlestick pattern thresholds ---
    # body_ratio = |close - open| / (high - low)
    # 0.60 required near-marubozu candles; 0.25 accepts normal directional bars.
    body_ratio_min: float = 0.25       # (was 0.60)

    # For rejection candles: wick must be at least this fraction of total range
    wick_ratio_min: float = 0.25       # (was 0.40)

    # --- Lookback windows ---
    profile_bars: int = 100   # bars used to build the volume profile
    signal_bars: int = 20     # recent bars scanned for setups

    # --- Breakout confirmation ---
    # HVN breakout: close must be beyond HVN by at least this fraction
    breakout_clearance_pct: float = 0.003   # 0.3%


# ---------------------------------------------------------------------------
# Signal result
# ---------------------------------------------------------------------------

SIGNAL_TYPES = {
    "LVN_REJECTION_LONG",
    "LVN_REJECTION_SHORT",
    "POC_SUPPORT",
    "POC_RESISTANCE",
    "HVN_BREAKOUT_LONG",
    "HVN_BREAKOUT_SHORT",
}


@dataclass
class Signal:
    bar_index: int         # index in the bars list
    time: int              # unix timestamp
    signal_type: str
    price: float           # bar close price
    level: float           # the VP level that triggered the signal
    level_type: str        # 'LVN', 'POC', 'HVN'
    distance_pct: float    # how far price was from level (fraction)
    volume: float          # bar volume
    volume_ratio: float    # volume / mean_volume
    body_ratio: float      # |close-open| / (high-low)
    confidence: float      # 0–1 composite score


@dataclass
class RejectedBar:
    """A bar that was checked but failed one or more filters."""
    bar_index: int
    time: int
    close: float
    checked_levels: List[dict]  # each: {level, level_type, distance_pct, failures: [str]}


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

def detect_signals(
    bars: List[dict],
    params: Optional[SignalParams] = None,
    debug: bool = False,
) -> dict:
    """
    Detect VP-based trading setups.

    Args:
        bars:   OHLCV list (dicts with open/high/low/close/volume/time).
                Must contain at least profile_bars + 1 entries.
        params: SignalParams (defaults to relaxed thresholds if None).
        debug:  If True, also return rejected bars with failure reasons.

    Returns:
        {
          "signals":  List[Signal],
          "profile":  VolumeProfile,
          "rejected": List[RejectedBar] (only when debug=True),
          "stats":    dict with summary counts,
        }
    """
    if params is None:
        params = SignalParams()

    if len(bars) < params.profile_bars + 1:
        raise ValueError(
            f"Need at least {params.profile_bars + 1} bars, got {len(bars)}"
        )

    # Build VP from the lookback window (excluding the signal scan window)
    profile_end = len(bars) - params.signal_bars
    profile_bars = bars[max(0, profile_end - params.profile_bars): profile_end]

    vp = compute_volume_profile(
        profile_bars,
        hvn_multiplier=params.hvn_multiplier,
        lvn_multiplier=params.lvn_multiplier,
    )

    mean_vol = vp.mean_volume
    signals: List[Signal] = []
    rejected: List[RejectedBar] = []

    scan_bars = bars[profile_end:]

    for idx, bar in enumerate(scan_bars):
        abs_idx = profile_end + idx
        bar_range = bar["high"] - bar["low"]
        if bar_range <= 0:
            continue

        body = abs(bar["close"] - bar["open"])
        body_ratio = body / bar_range
        vol_ratio = bar["volume"] / mean_vol if mean_vol > 0 else 0

        bar_signals = []
        bar_rejections = []

        # ----------------------------------------------------------------
        # 1. LVN rejection
        # ----------------------------------------------------------------
        for lvn_price in vp.lvns:
            dist = abs(bar["low"] - lvn_price) / bar["close"]
            in_proximity = dist <= params.lvn_proximity_pct

            failures = []

            if not in_proximity:
                if debug:
                    bar_rejections.append({
                        "level": lvn_price,
                        "level_type": "LVN",
                        "distance_pct": dist,
                        "failures": [f"dist {dist:.3%} > max {params.lvn_proximity_pct:.3%}"],
                    })
                continue

            # Bullish rejection: low touched LVN, close > open
            if bar["close"] > bar["open"]:
                if body_ratio < params.body_ratio_min:
                    failures.append(f"body_ratio {body_ratio:.2f} < min {params.body_ratio_min:.2f}")
                if vol_ratio < params.volume_multiplier:
                    failures.append(f"vol_ratio {vol_ratio:.2f} < min {params.volume_multiplier:.2f}")

                if failures:
                    if debug:
                        bar_rejections.append({
                            "level": lvn_price, "level_type": "LVN",
                            "distance_pct": dist, "failures": failures,
                        })
                else:
                    conf = _confidence(dist, params.lvn_proximity_pct, vol_ratio, body_ratio)
                    bar_signals.append(Signal(
                        bar_index=abs_idx, time=bar.get("time", 0),
                        signal_type="LVN_REJECTION_LONG",
                        price=bar["close"], level=lvn_price, level_type="LVN",
                        distance_pct=dist, volume=bar["volume"], volume_ratio=vol_ratio,
                        body_ratio=body_ratio, confidence=conf,
                    ))

            # Bearish rejection: high touched LVN, close < open
            elif bar["close"] < bar["open"]:
                dist_high = abs(bar["high"] - lvn_price) / bar["close"]
                in_prox_high = dist_high <= params.lvn_proximity_pct

                if not in_prox_high:
                    if debug:
                        bar_rejections.append({
                            "level": lvn_price, "level_type": "LVN",
                            "distance_pct": dist_high,
                            "failures": [f"high dist {dist_high:.3%} > max {params.lvn_proximity_pct:.3%}"],
                        })
                    continue

                if body_ratio < params.body_ratio_min:
                    failures.append(f"body_ratio {body_ratio:.2f} < min {params.body_ratio_min:.2f}")
                if vol_ratio < params.volume_multiplier:
                    failures.append(f"vol_ratio {vol_ratio:.2f} < min {params.volume_multiplier:.2f}")

                if failures:
                    if debug:
                        bar_rejections.append({
                            "level": lvn_price, "level_type": "LVN",
                            "distance_pct": dist_high, "failures": failures,
                        })
                else:
                    conf = _confidence(dist_high, params.lvn_proximity_pct, vol_ratio, body_ratio)
                    bar_signals.append(Signal(
                        bar_index=abs_idx, time=bar.get("time", 0),
                        signal_type="LVN_REJECTION_SHORT",
                        price=bar["close"], level=lvn_price, level_type="LVN",
                        distance_pct=dist_high, volume=bar["volume"], volume_ratio=vol_ratio,
                        body_ratio=body_ratio, confidence=conf,
                    ))

        # ----------------------------------------------------------------
        # 2. POC support / resistance
        # ----------------------------------------------------------------
        poc_dist = abs(bar["close"] - vp.poc) / bar["close"]
        if poc_dist <= params.poc_proximity_pct:
            failures = []
            if body_ratio < params.body_ratio_min:
                failures.append(f"body_ratio {body_ratio:.2f} < min {params.body_ratio_min:.2f}")
            if vol_ratio < params.volume_multiplier:
                failures.append(f"vol_ratio {vol_ratio:.2f} < min {params.volume_multiplier:.2f}")

            sig_type = "POC_SUPPORT" if bar["close"] >= vp.poc else "POC_RESISTANCE"

            if failures:
                if debug:
                    bar_rejections.append({
                        "level": vp.poc, "level_type": "POC",
                        "distance_pct": poc_dist, "failures": failures,
                    })
            else:
                conf = _confidence(poc_dist, params.poc_proximity_pct, vol_ratio, body_ratio)
                bar_signals.append(Signal(
                    bar_index=abs_idx, time=bar.get("time", 0),
                    signal_type=sig_type,
                    price=bar["close"], level=vp.poc, level_type="POC",
                    distance_pct=poc_dist, volume=bar["volume"], volume_ratio=vol_ratio,
                    body_ratio=body_ratio, confidence=conf,
                ))

        # ----------------------------------------------------------------
        # 3. HVN breakout
        # ----------------------------------------------------------------
        for hvn_price in vp.hvns:
            clearance_long = (bar["close"] - hvn_price) / hvn_price
            clearance_short = (hvn_price - bar["close"]) / hvn_price

            failures = []
            if clearance_long >= params.breakout_clearance_pct:
                # Bullish breakout above HVN
                if vol_ratio < params.volume_multiplier:
                    failures.append(f"vol_ratio {vol_ratio:.2f} < min {params.volume_multiplier:.2f}")
                if bar["close"] <= bar["open"]:
                    failures.append("bearish candle on long breakout")

                if failures:
                    if debug:
                        bar_rejections.append({
                            "level": hvn_price, "level_type": "HVN",
                            "distance_pct": clearance_long, "failures": failures,
                        })
                else:
                    conf = _confidence(clearance_long, params.hvn_proximity_pct, vol_ratio, body_ratio)
                    bar_signals.append(Signal(
                        bar_index=abs_idx, time=bar.get("time", 0),
                        signal_type="HVN_BREAKOUT_LONG",
                        price=bar["close"], level=hvn_price, level_type="HVN",
                        distance_pct=clearance_long, volume=bar["volume"], volume_ratio=vol_ratio,
                        body_ratio=body_ratio, confidence=conf,
                    ))

            elif clearance_short >= params.breakout_clearance_pct:
                # Bearish breakdown below HVN
                if vol_ratio < params.volume_multiplier:
                    failures.append(f"vol_ratio {vol_ratio:.2f} < min {params.volume_multiplier:.2f}")
                if bar["close"] >= bar["open"]:
                    failures.append("bullish candle on short breakout")

                if failures:
                    if debug:
                        bar_rejections.append({
                            "level": hvn_price, "level_type": "HVN",
                            "distance_pct": clearance_short, "failures": failures,
                        })
                else:
                    conf = _confidence(clearance_short, params.hvn_proximity_pct, vol_ratio, body_ratio)
                    bar_signals.append(Signal(
                        bar_index=abs_idx, time=bar.get("time", 0),
                        signal_type="HVN_BREAKOUT_SHORT",
                        price=bar["close"], level=hvn_price, level_type="HVN",
                        distance_pct=clearance_short, volume=bar["volume"], volume_ratio=vol_ratio,
                        body_ratio=body_ratio, confidence=conf,
                    ))

        signals.extend(bar_signals)
        if debug and bar_rejections:
            rejected.append(RejectedBar(
                bar_index=abs_idx,
                time=bar.get("time", 0),
                close=bar["close"],
                checked_levels=bar_rejections,
            ))

    # Deduplicate: keep highest-confidence signal per (bar_index, level_type)
    seen = {}
    deduped = []
    for sig in signals:
        key = (sig.bar_index, sig.level_type, sig.signal_type)
        if key not in seen or sig.confidence > seen[key].confidence:
            seen[key] = sig
    deduped = sorted(seen.values(), key=lambda s: s.bar_index)

    stats = {
        "total_bars_scanned": len(scan_bars),
        "signals_found": len(deduped),
        "by_type": {},
        "lvns_available": len(vp.lvns),
        "hvns_available": len(vp.hvns),
        "mean_volume": mean_vol,
    }
    for sig in deduped:
        stats["by_type"][sig.signal_type] = stats["by_type"].get(sig.signal_type, 0) + 1

    result = {"signals": deduped, "profile": vp, "stats": stats}
    if debug:
        result["rejected"] = rejected
    return result


# ---------------------------------------------------------------------------
# Confidence scoring
# ---------------------------------------------------------------------------

def _confidence(dist_pct: float, max_dist: float, vol_ratio: float, body_ratio: float) -> float:
    """
    Composite confidence score [0, 1].
    Closer to level + higher volume + stronger body → higher score.
    """
    proximity_score = max(0.0, 1.0 - dist_pct / max_dist)
    vol_score = min(1.0, (vol_ratio - 1.0) / 3.0) if vol_ratio > 1 else 0.0
    body_score = min(1.0, body_ratio)
    return round((proximity_score * 0.4 + vol_score * 0.35 + body_score * 0.25), 3)


# ---------------------------------------------------------------------------
# Diagnostic report (printed to stdout)
# ---------------------------------------------------------------------------

def print_debug_report(bars: List[dict], params: Optional[SignalParams] = None) -> None:
    """
    Run detector in debug mode and print a full diagnostic report showing
    exactly which filters caused each setup to be rejected.
    """
    if params is None:
        params = SignalParams()

    print("=" * 60)
    print("SIGNAL DETECTOR — DEBUG REPORT")
    print("=" * 60)
    print(f"\nParams:")
    print(f"  lvn_proximity    : {params.lvn_proximity_pct:.1%}")
    print(f"  poc_proximity    : {params.poc_proximity_pct:.1%}")
    print(f"  hvn_proximity    : {params.hvn_proximity_pct:.1%}")
    print(f"  volume_multiplier: {params.volume_multiplier}×")
    print(f"  body_ratio_min   : {params.body_ratio_min}")
    print(f"  profile_bars     : {params.profile_bars}")
    print(f"  signal_bars      : {params.signal_bars}")

    result = detect_signals(bars, params=params, debug=True)
    vp = result["profile"]
    stats = result["stats"]
    signals = result["signals"]
    rejected = result.get("rejected", [])

    print(f"\nVolume Profile:")
    print(vp_summary(vp))

    print(f"\nScan results ({stats['total_bars_scanned']} bars):")
    print(f"  Signals found : {stats['signals_found']}")
    print(f"  Bars rejected : {len(rejected)}")
    for sig_type, count in stats["by_type"].items():
        print(f"    {sig_type}: {count}")

    if signals:
        print("\n--- SIGNALS ---")
        for sig in signals:
            print(
                f"  [{sig.signal_type}] bar={sig.bar_index} "
                f"price={sig.price:.4f} level={sig.level:.4f} "
                f"dist={sig.distance_pct:.2%} vol_ratio={sig.volume_ratio:.2f}× "
                f"body={sig.body_ratio:.2f} conf={sig.confidence:.2f}"
            )

    if rejected:
        print(f"\n--- REJECTED BARS (top 20) ---")
        for rb in rejected[:20]:
            print(f"  bar={rb.bar_index} close={rb.close:.4f}")
            for lv in rb.checked_levels:
                reasons = "; ".join(lv["failures"])
                print(
                    f"    → {lv['level_type']} {lv['level']:.4f} "
                    f"dist={lv['distance_pct']:.2%} FAIL: {reasons}"
                )

    print("\n" + "=" * 60)

    # Filter failure summary
    failure_counts = {}
    for rb in rejected:
        for lv in rb.checked_levels:
            for f in lv["failures"]:
                # Normalise to the filter name
                key = f.split(" ")[0]
                failure_counts[key] = failure_counts.get(key, 0) + 1

    if failure_counts:
        print("Filter failure breakdown:")
        for k, v in sorted(failure_counts.items(), key=lambda x: -x[1]):
            print(f"  {k:30s}: {v}")
        print()
