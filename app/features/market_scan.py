"""
Market strength + volatility scanner [ADDED].

An Ends Between (EXPIRYRANGE) contract wins when the exit tick lands inside
the barriers, so the two things that beat it are:

  * VOLATILITY -- a bigger spread of outcomes pushes more of them past the
    barriers. We want the market QUIET relative to its own recent history.
  * STRENGTH (trend) -- a directional push carries the price out of the
    range even at normal volatility. We want the market DIRECTIONLESS.

This module measures both, from the tick stream when enough ticks are
buffered and from 1-minute candles otherwise, and returns a single
MarketScan with a pass/fail verdict and the reasons for any failure.

Volatility tools
  vol_percentile        where the current short-window tick volatility ranks
                        among every rolling window in the buffer (0 = the
                        calmest seen, 1 = the wildest). Gate: <= MAX_VOL_PERCENTILE.
  vol_ratio             short-window vol / long-window vol. > 1 means
                        volatility is expanding right now. Gate: <= MAX_VOL_RATIO.
  range_vol_percentile  Parkinson (high-low) volatility of the last few
                        candles, ranked against the candle history. Catches
                        intrabar spikes that close-to-close vol misses.
                        Gate: <= MAX_VOL_PERCENTILE.

Strength tools
  adx                   Wilder's ADX(14) on 1-minute candles: 0-100, the
                        classic "is there a trend" gauge. Gate: <= MAX_ADX.
  trend_z_short/long    net tick move over the short / long window measured
                        in its own standard deviations (move / (sigma*sqrt(n))).
                        |z| ~ 1 is ordinary noise, |z| > 2 is a push that
                        noise rarely produces. Gate: |z| <= MAX_TREND_Z.
  efficiency_ratio      Kaufman's |net move| / sum(|tick moves|) over the
                        long window: ~0 = chop, 1 = straight line. Logged
                        for diagnosis (it carries the same information as
                        trend_z_long, so it is not gated twice).

calm_score (0..1, higher = calmer) folds every reading into one number for
logs and /stats. It is NOT a gate -- each tool has its own threshold so a
rejection always names the exact reason.

Pure numpy, no lookahead: only data up to the last supplied value is used.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Sequence

import numpy as np

ADX_PERIOD = 14
RANGE_VOL_WINDOW = 5      # candles averaged for the current Parkinson reading
CANDLE_VOL_WINDOW = 20    # candle fallback when the tick buffer is too short


@dataclass
class ScanThresholds:
    short_ticks: int = 60
    long_ticks: int = 300
    max_vol_percentile: float = 0.5
    max_vol_ratio: float = 1.15
    max_adx: float = 30.0
    max_trend_z: float = 2.0


@dataclass
class MarketScan:
    source: str                       # "ticks" | "candles" | "insufficient"
    vol_short: float = 0.0            # per-step log-return std, short window
    vol_long: float = 0.0             # per-step log-return std, long window
    vol_ratio: float = 1.0
    vol_percentile: float = 0.5
    range_vol_percentile: Optional[float] = None
    adx: Optional[float] = None
    trend_z_short: float = 0.0
    trend_z_long: float = 0.0
    efficiency_ratio: float = 0.0
    calm_score: float = 0.0
    passed: bool = False
    reasons: List[str] = field(default_factory=list)

    def summary(self) -> str:
        adx = f"{self.adx:.1f}" if self.adx is not None else "n/a"
        rv = f"{self.range_vol_percentile:.2f}" if self.range_vol_percentile is not None else "n/a"
        return (f"scan[{self.source}] vol_pctl={self.vol_percentile:.2f} range_vol_pctl={rv} "
                f"vol_ratio={self.vol_ratio:.2f} adx={adx} z_short={self.trend_z_short:+.2f} "
                f"z_long={self.trend_z_long:+.2f} er={self.efficiency_ratio:.2f} calm={self.calm_score:.2f}")

    def as_dict(self) -> dict:
        d = asdict(self)
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


# ---------------------------------------------------------------- helpers
def _log_returns(prices: Sequence[float]) -> np.ndarray:
    p = np.asarray(prices, dtype=float)
    p = p[np.isfinite(p) & (p > 0)]
    if len(p) < 2:
        return np.array([])
    return np.diff(np.log(p))


def rolling_std(x: np.ndarray, window: int) -> np.ndarray:
    """Sample std of every length-`window` slice, O(n) via cumulative sums."""
    x = np.asarray(x, dtype=float)
    if window < 2 or len(x) < window:
        return np.array([])
    c1 = np.concatenate([[0.0], np.cumsum(x)])
    c2 = np.concatenate([[0.0], np.cumsum(x * x)])
    s1 = c1[window:] - c1[:-window]
    s2 = c2[window:] - c2[:-window]
    var = (s2 - s1 * s1 / window) / (window - 1)
    return np.sqrt(np.maximum(var, 0.0))


def percentile_rank(history: np.ndarray, value: float) -> float:
    """Share of `history` at or below `value` (0..1). 0.5 if no history."""
    history = np.asarray(history, dtype=float)
    if len(history) == 0:
        return 0.5
    return float(np.mean(history <= value))


def trend_z(returns: np.ndarray, sigma: float) -> float:
    """Net move of `returns` in units of its own expected noise."""
    n = len(returns)
    if n == 0 or sigma <= 0:
        return 0.0
    return float(np.sum(returns) / (sigma * math.sqrt(n)))


def efficiency_ratio(returns: np.ndarray) -> float:
    total = float(np.sum(np.abs(returns)))
    return float(abs(np.sum(returns)) / total) if total > 0 else 0.0


def adx(highs: Sequence[float], lows: Sequence[float], closes: Sequence[float],
        period: int = ADX_PERIOD) -> Optional[float]:
    """Wilder's ADX. Needs at least 2*period + 1 candles, else None."""
    h, l, c = (np.asarray(a, dtype=float) for a in (highs, lows, closes))
    n = len(c)
    if n < 2 * period + 1 or len(h) != n or len(l) != n:
        return None
    up = h[1:] - h[:-1]
    down = l[:-1] - l[1:]
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = np.maximum.reduce([h[1:] - l[1:], np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])])

    def wilder(x: np.ndarray) -> np.ndarray:
        out = np.empty(len(x) - period + 1)
        out[0] = x[:period].sum()
        for i in range(1, len(out)):
            out[i] = out[i - 1] - out[i - 1] / period + x[period + i - 1]
        return out

    atr, pdm, mdm = wilder(tr), wilder(plus_dm), wilder(minus_dm)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi = np.where(atr > 0, 100.0 * pdm / atr, 0.0)
        mdi = np.where(atr > 0, 100.0 * mdm / atr, 0.0)
        dsum = pdi + mdi
        dx = np.where(dsum > 0, 100.0 * np.abs(pdi - mdi) / dsum, 0.0)
    if len(dx) < period:
        return None
    adx_val = dx[:period].mean()
    for v in dx[period:]:
        adx_val = (adx_val * (period - 1) + v) / period
    return float(adx_val)


def parkinson_variance(highs: np.ndarray, lows: np.ndarray) -> np.ndarray:
    h, l = np.asarray(highs, dtype=float), np.asarray(lows, dtype=float)
    ok = (h > 0) & (l > 0) & (h >= l)
    out = np.zeros(len(h))
    out[ok] = np.log(h[ok] / l[ok]) ** 2 / (4.0 * math.log(2.0))
    return out


def _range_vol_percentile(candles: Sequence[dict]) -> Optional[float]:
    """Parkinson vol of the last RANGE_VOL_WINDOW completed candles ranked
    against every such window in the history."""
    if len(candles) < RANGE_VOL_WINDOW * 4:
        return None
    hi = np.array([float(c["high"]) for c in candles])
    lo = np.array([float(c["low"]) for c in candles])
    pv = parkinson_variance(hi, lo)
    if not np.any(pv > 0):
        return None
    kernel = np.ones(RANGE_VOL_WINDOW) / RANGE_VOL_WINDOW
    rolling = np.convolve(pv, kernel, mode="valid")
    return percentile_rank(rolling[:-1], rolling[-1])


def _calm_score(scan: MarketScan, th: ScanThresholds) -> float:
    """1 = as calm as it gets, 0 = at or beyond every limit. Average of each
    reading's headroom under its own threshold."""
    parts = [
        1.0 - min(1.0, scan.vol_percentile / max(th.max_vol_percentile, 1e-9) * 0.5),
        1.0 - min(1.0, max(0.0, scan.vol_ratio - 0.5) / max(th.max_vol_ratio - 0.5, 1e-9) * 0.5),
        1.0 - min(1.0, max(abs(scan.trend_z_short), abs(scan.trend_z_long)) / max(th.max_trend_z, 1e-9) * 0.5),
    ]
    if scan.adx is not None:
        parts.append(1.0 - min(1.0, scan.adx / max(th.max_adx, 1e-9) * 0.5))
    if scan.range_vol_percentile is not None:
        parts.append(1.0 - min(1.0, scan.range_vol_percentile / max(th.max_vol_percentile, 1e-9) * 0.5))
    return float(np.clip(np.mean(parts), 0.0, 1.0))


# ------------------------------------------------------------------ scan
def scan_market(ticks: Optional[Sequence[float]], candles: Optional[Sequence[dict]],
                th: Optional[ScanThresholds] = None) -> MarketScan:
    th = th or ScanThresholds()
    candles = list(candles or [])
    tick_rets = _log_returns(ticks) if ticks is not None else np.array([])

    # Need the long window plus enough extra windows for a meaningful percentile.
    if len(tick_rets) >= th.long_ticks + th.short_ticks:
        source = "ticks"
        rets, short_n, long_n = tick_rets, th.short_ticks, th.long_ticks
    else:
        closes = [float(c["close"]) for c in candles]
        rets = _log_returns(closes)
        source = "candles"
        short_n, long_n = CANDLE_VOL_WINDOW, min(60, max(CANDLE_VOL_WINDOW + 1, len(rets) // 2))
        if len(rets) < long_n + short_n:
            return MarketScan(source="insufficient", passed=False,
                              reasons=[f"NOT ENOUGH DATA ({len(tick_rets)} tick / {len(rets)} candle returns)"])

    short = rets[-short_n:]
    long_ = rets[-long_n:]
    vol_short = float(np.std(short, ddof=1))
    vol_long = float(np.std(long_, ddof=1))
    rolling = rolling_std(rets, short_n)
    scan = MarketScan(
        source=source,
        vol_short=vol_short,
        vol_long=vol_long,
        vol_ratio=(vol_short / vol_long) if vol_long > 0 else 1.0,
        vol_percentile=percentile_rank(rolling[:-1], rolling[-1]) if len(rolling) > 1 else 0.5,
        range_vol_percentile=_range_vol_percentile(candles),
        trend_z_short=trend_z(short, vol_long),
        trend_z_long=trend_z(long_, vol_long),
        efficiency_ratio=efficiency_ratio(long_),
    )
    if len(candles) >= 2 * ADX_PERIOD + 1:
        scan.adx = adx([c["high"] for c in candles], [c["low"] for c in candles], [c["close"] for c in candles])

    reasons = []
    if scan.vol_percentile > th.max_vol_percentile:
        reasons.append(f"VOL PCTL {scan.vol_percentile:.2f}>{th.max_vol_percentile:.2f}")
    if scan.range_vol_percentile is not None and scan.range_vol_percentile > th.max_vol_percentile:
        reasons.append(f"RANGE VOL PCTL {scan.range_vol_percentile:.2f}>{th.max_vol_percentile:.2f}")
    if scan.vol_ratio > th.max_vol_ratio:
        reasons.append(f"VOL EXPANDING {scan.vol_ratio:.2f}>{th.max_vol_ratio:.2f}")
    if scan.adx is not None and scan.adx > th.max_adx:
        reasons.append(f"ADX {scan.adx:.1f}>{th.max_adx:.0f}")
    worst_z = max(abs(scan.trend_z_short), abs(scan.trend_z_long))
    if worst_z > th.max_trend_z:
        reasons.append(f"TREND |z| {worst_z:.2f}>{th.max_trend_z:.2f}")
    scan.reasons = reasons
    scan.passed = not reasons
    scan.calm_score = _calm_score(scan, th)
    return scan
