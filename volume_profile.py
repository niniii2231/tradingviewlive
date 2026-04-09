"""
Volume Profile calculation module.

Computes price/volume distribution across price bins for a set of OHLCV bars.
Identifies High Volume Nodes (HVN), Low Volume Nodes (LVN), Point of Control (POC),
and Value Area (VAH/VAL).

Thresholds are intentionally relaxed vs. the original to capture more valid setups:
  - HVN: volume > mean * 1.5  (was 3.0 — too strict, missed many HVNs)
  - LVN: volume < mean * 0.5  (was 0.2 — too strict, most areas qualified as LVN)
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class VPLevel:
    price: float        # mid-price of the bin
    price_low: float    # bin lower bound
    price_high: float   # bin upper bound
    volume: float       # total volume in this bin
    is_poc: bool = False
    is_hvn: bool = False
    is_lvn: bool = False


@dataclass
class VolumeProfile:
    levels: List[VPLevel]
    poc: float           # Point of Control price
    vah: float           # Value Area High
    val: float           # Value Area Low
    hvns: List[float]    # HVN mid-prices (sorted high→low)
    lvns: List[float]    # LVN mid-prices (sorted high→low)
    mean_volume: float
    total_volume: float
    price_high: float    # range high
    price_low: float     # range low

    def nearest_lvn(self, price: float) -> Tuple[float, float]:
        """Return (nearest_lvn_price, distance_pct) or (None, None)."""
        if not self.lvns:
            return None, None
        nearest = min(self.lvns, key=lambda lvn: abs(lvn - price))
        dist_pct = abs(nearest - price) / price
        return nearest, dist_pct

    def nearest_hvn(self, price: float) -> Tuple[float, float]:
        """Return (nearest_hvn_price, distance_pct) or (None, None)."""
        if not self.hvns:
            return None, None
        nearest = min(self.hvns, key=lambda hvn: abs(hvn - price))
        dist_pct = abs(nearest - price) / price
        return nearest, dist_pct

    def poc_distance(self, price: float) -> float:
        """Return distance from price to POC as a fraction."""
        return abs(self.poc - price) / price if self.poc else None

    def in_value_area(self, price: float) -> bool:
        return self.val <= price <= self.vah


def compute_volume_profile(
    bars: List[dict],
    num_bins: int = 50,
    hvn_multiplier: float = 1.5,
    lvn_multiplier: float = 0.5,
    value_area_pct: float = 0.70,
) -> VolumeProfile:
    """
    Build a volume profile from OHLCV bars.

    Each bar's volume is distributed across the price bins it spans,
    proportionally by the fraction of the bar's high-low range in each bin.

    Args:
        bars:            List of dicts with keys: open, high, low, close, volume, time
        num_bins:        Number of price buckets (more = finer granularity)
        hvn_multiplier:  Bins with volume > mean * this are HVN  [default: 1.5]
        lvn_multiplier:  Bins with volume < mean * this are LVN  [default: 0.5]
        value_area_pct:  Fraction of total volume defining the value area [default: 0.70]

    Returns:
        VolumeProfile with annotated levels, POC, VAH, VAL, HVNs, LVNs.
    """
    if not bars:
        raise ValueError("No bars provided")

    highs = [b["high"] for b in bars]
    lows = [b["low"] for b in bars]
    price_max = max(highs)
    price_min = min(lows)

    if price_max <= price_min:
        raise ValueError(f"Invalid price range: high={price_max}, low={price_min}")

    bin_size = (price_max - price_min) / num_bins
    volumes = [0.0] * num_bins

    for bar in bars:
        bar_range = bar["high"] - bar["low"]
        if bar_range <= 0:
            # Doji — assign full volume to single bin
            bin_idx = min(int((bar["close"] - price_min) / bin_size), num_bins - 1)
            volumes[bin_idx] += bar["volume"]
            continue

        # Distribute volume proportionally across bins
        for i in range(num_bins):
            bin_low = price_min + i * bin_size
            bin_high = bin_low + bin_size
            overlap_low = max(bar["low"], bin_low)
            overlap_high = min(bar["high"], bin_high)
            if overlap_high > overlap_low:
                fraction = (overlap_high - overlap_low) / bar_range
                volumes[i] += bar["volume"] * fraction

    total_vol = sum(volumes)
    mean_vol = total_vol / num_bins if num_bins > 0 else 0

    # Build levels
    levels = []
    poc_idx = volumes.index(max(volumes))
    for i in range(num_bins):
        bin_low = price_min + i * bin_size
        bin_high = bin_low + bin_size
        mid = (bin_low + bin_high) / 2
        lvl = VPLevel(
            price=round(mid, 4),
            price_low=round(bin_low, 4),
            price_high=round(bin_high, 4),
            volume=round(volumes[i], 2),
            is_poc=(i == poc_idx),
            is_hvn=(volumes[i] > mean_vol * hvn_multiplier),
            is_lvn=(volumes[i] < mean_vol * lvn_multiplier and volumes[i] > 0),
        )
        levels.append(lvl)

    poc_price = levels[poc_idx].price

    # Value area: expand from POC until we capture value_area_pct of total volume
    vah_idx = poc_idx
    val_idx = poc_idx
    va_vol = volumes[poc_idx]
    target = total_vol * value_area_pct

    while va_vol < target:
        above_vol = volumes[vah_idx + 1] if vah_idx + 1 < num_bins else 0
        below_vol = volumes[val_idx - 1] if val_idx - 1 >= 0 else 0

        if above_vol == 0 and below_vol == 0:
            break
        if above_vol >= below_vol and vah_idx + 1 < num_bins:
            vah_idx += 1
            va_vol += volumes[vah_idx]
        elif val_idx - 1 >= 0:
            val_idx -= 1
            va_vol += volumes[val_idx]
        else:
            vah_idx += 1
            va_vol += volumes[vah_idx]

    vah = levels[vah_idx].price_high
    val = levels[val_idx].price_low

    hvns = sorted(
        [lvl.price for lvl in levels if lvl.is_hvn],
        reverse=True,
    )
    lvns = sorted(
        [lvl.price for lvl in levels if lvl.is_lvn],
        reverse=True,
    )

    return VolumeProfile(
        levels=levels,
        poc=poc_price,
        vah=round(vah, 4),
        val=round(val, 4),
        hvns=hvns,
        lvns=lvns,
        mean_volume=round(mean_vol, 2),
        total_volume=round(total_vol, 2),
        price_high=price_max,
        price_low=price_min,
    )


def vp_summary(vp: VolumeProfile) -> str:
    """Human-readable summary of a VolumeProfile."""
    lines = [
        f"Range : {vp.price_low:.4f} – {vp.price_high:.4f}",
        f"POC   : {vp.poc:.4f}",
        f"VAH   : {vp.vah:.4f}  VAL: {vp.val:.4f}",
        f"HVNs  : {', '.join(f'{p:.4f}' for p in vp.hvns[:5])} ({len(vp.hvns)} total)",
        f"LVNs  : {', '.join(f'{p:.4f}' for p in vp.lvns[:5])} ({len(vp.lvns)} total)",
        f"Vol   : mean={vp.mean_volume:.0f}  total={vp.total_volume:.0f}",
    ]
    return "\n".join(lines)
