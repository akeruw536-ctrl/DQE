"""
Mean-reversion detector [ADDED]. INFORMATION ONLY -- nothing here blocks or
allows a trade. It is logged on every check and saved with every trade and
quoted rejection so its value can be measured on settled results before
anyone lets it gate.

Why the old MEAN_REVERTING regime label is weak: it is one lag-1
autocorrelation over 60 one-minute returns. On a pure random walk that
estimate has a standard error of ~1/sqrt(60) = 0.13, so it crosses its -0.15
threshold about 1 time in 8 by chance alone.

This detector asks the question three independent ways, on more data:

  1. Ornstein-Uhlenbeck fit (Dickey-Fuller regression) -- the lead test. Regress each
     1-minute change on how far price sat from its mean:
         dx_t = a + b * x_{t-1} + e,   b < 0 means pull back toward the mean.
     t(b) is the Dickey-Fuller statistic (5% critical value about -2.86 --
     NOT -1.96, because under a random walk t(b) is skewed negative).
     Half-life of a gap = ln 2 / -ln(1 + b) minutes, reported only when
     t(b) passes the 5% line (otherwise the "pull" is indistinguishable
     from noise and no half-life is claimed).
  2. Variance ratio, minutes (Lo-MacKinlay, heteroskedasticity-robust).
     VR(q) = Var(q-minute move) / (q * Var(1-minute move)) over ~5 hours of
     1-minute candles. A random walk gives VR = 1; reversal makes q-minute
     moves smaller than q one-minute moves add up to, so VR < 1. The robust
     z of VR(15) is the confirming test.
  3. Variance ratio, ticks (q = 5, 15, 30 ticks). Logged and folded into the
     score, NOT in the verdict: tick to tick, a market that reverts over
     minutes looks like a random walk, so this test can't see it (checked on
     simulated reverting markets: right about half the time, a coin flip).

Tested on simulated 5-hour markets (300 runs each):
                  random walk  trending  OU half-life 5m   10m   20m
    REVERTING          1%         0%          100%         54%   11%
    TRENDING           2%       100%            0%          0%    1%
So a REVERTING reading is rarely a false alarm, and it reliably catches
strong, fast reversion; weak or slow reversion mostly reads RANDOM.

Verdict
  REVERTING  Dickey-Fuller t <= -3.43 (1% line), or t <= -2.86 (5%)
             confirmed by VR(15) z <= -1.645 -- and in both cases the
             variance ratio must not show persistence (VR(15) z <= 0)
  TRENDING   VR(15) z >= +1.96 and VR(10) z >= +1.645 (moves persisting)
  RANDOM     anything else -- the honest default for these indices
  WARMING UP not enough data

mr_score (0..1, higher = more reverting) folds the three readings into one
number: 0.5 is a random walk.

Pure numpy, no lookahead: only data up to the last supplied value is used.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Optional, Sequence

import numpy as np

TICK_LAGS = (5, 15, 30)
MIN_MINUTE_RETURNS = 120          # 2 hours of 1-minute candles
MIN_TICK_RETURNS = 300
DF_5 = -2.86                      # Dickey-Fuller 5%, with constant
DF_1 = -3.43                      # Dickey-Fuller 1%


@dataclass
class MeanReversionReading:
    verdict: str = "WARMING UP"
    score: float = 0.5
    vr_minutes: Optional[float] = None     # VR(10) on 1-minute returns
    vr_z: Optional[float] = None           # robust z of VR(15) on 1-minute returns
    vr_ticks: Optional[float] = None       # average VR over TICK_LAGS
    adf_t: Optional[float] = None          # Dickey-Fuller t on the OU slope
    half_life_min: Optional[float] = None  # minutes for a gap to halve (None = no pull)
    minutes_used: int = 0
    ticks_used: int = 0

    def summary(self) -> str:
        def f(v, fmt):
            return "na" if v is None else format(v, fmt)
        hl = "none" if self.half_life_min is None else f"{self.half_life_min:.0f}m"
        return (f"mr={self.verdict}({self.score:.2f} vr10={f(self.vr_minutes, '.2f')} "
                f"z={f(self.vr_z, '+.2f')} vr_tick={f(self.vr_ticks, '.2f')} "
                f"df_t={f(self.adf_t, '+.2f')} hl={hl})")

    def as_row(self) -> dict:
        return {
            "mr_verdict": self.verdict, "mr_score": self.score,
            "mr_vr_z": self.vr_z, "mr_vr_ticks": self.vr_ticks,
            "mr_adf_t": self.adf_t, "mr_half_life": self.half_life_min,
        }


def variance_ratio(r: np.ndarray, q: int) -> tuple:
    """Lo-MacKinlay (1988) VR(q) with the heteroskedasticity-robust z.
    Returns (vr, z); (nan, nan) when it can't be computed."""
    r = np.asarray(r, dtype=float)
    n = len(r)
    if n < 2 * q + 2:
        return float("nan"), float("nan")
    mu = r.mean()
    d = r - mu
    var1 = float(np.dot(d, d)) / (n - 1)
    if var1 <= 0:
        return float("nan"), float("nan")
    # overlapping q-period sums, with the small-sample unbiasing factor
    csum = np.concatenate(([0.0], np.cumsum(r)))
    rq = csum[q:] - csum[:-q] - q * mu
    m = q * (n - q + 1) * (1 - q / n)
    varq = float(np.dot(rq, rq)) / m
    vr = varq / var1
    # robust asymptotic variance: sum over lags of weight^2 * delta_j
    d2 = d * d
    denom = float(np.sum(d2)) ** 2
    theta = 0.0
    for j in range(1, q):
        delta = float(np.dot(d2[j:], d2[:-j])) * n / denom
        theta += (2.0 * (q - j) / q) ** 2 * delta
    if theta <= 0:
        return vr, float("nan")
    z = (vr - 1.0) / math.sqrt(theta / n)
    return vr, z


def ou_fit(x: np.ndarray) -> tuple:
    """Dickey-Fuller regression dx = a + b*x_{t-1}. Returns (t_b, half_life
    in steps or None when there is no pull back)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 30:
        return float("nan"), None
    y = np.diff(x)
    xl = x[:-1] - x[:-1].mean()
    sxx = float(np.dot(xl, xl))
    if sxx <= 0:
        return float("nan"), None
    b = float(np.dot(xl, y - y.mean())) / sxx
    resid = (y - y.mean()) - b * xl
    s2 = float(np.dot(resid, resid)) / max(len(y) - 2, 1)
    se = math.sqrt(s2 / sxx) if s2 > 0 else float("nan")
    t = b / se if se and se > 0 else float("nan")
    hl = None
    if -1.0 < b < 0.0:
        hl = math.log(2.0) / -math.log(1.0 + b)
    return t, hl


def _clean(v: float) -> Optional[float]:
    return None if v is None or not math.isfinite(v) else float(v)


def detect_mean_reversion(closes: Sequence[float],
                          ticks: Optional[Sequence[float]] = None) -> MeanReversionReading:
    """`closes`: 1-minute closes, oldest first. `ticks`: recent tick quotes."""
    closes = np.asarray(closes if closes is not None else [], dtype=float)
    closes = closes[np.isfinite(closes) & (closes > 0)]
    out = MeanReversionReading(minutes_used=max(len(closes) - 1, 0))
    if len(closes) - 1 < MIN_MINUTE_RETURNS:
        return out

    logp = np.log(closes)
    r = np.diff(logp)
    vr10, z10 = variance_ratio(r, 10)
    _, vr_z = variance_ratio(r, 15)

    adf_t, hl = ou_fit(logp)
    if not (math.isfinite(adf_t) and adf_t <= DF_5):
        hl = None  # no statistically real pull back: claim no half-life

    vr_t = None
    if ticks is not None:
        t = np.asarray(ticks, dtype=float)
        t = t[np.isfinite(t) & (t > 0)]
        tr = np.diff(np.log(t)) if len(t) > 1 else np.array([])
        tr = tr[tr != 0] if len(tr) else tr  # repeated quotes carry no move
        out.ticks_used = len(tr)
        if len(tr) >= MIN_TICK_RETURNS:
            tv = [variance_ratio(tr, q)[0] for q in TICK_LAGS]
            tv = [v for v in tv if math.isfinite(v)]
            vr_t = float(np.mean(tv)) if tv else None

    out.vr_minutes, out.vr_z = _clean(vr10), _clean(vr_z)
    out.vr_ticks, out.adf_t = _clean(vr_t), _clean(adf_t)
    out.half_life_min = _clean(hl)

    # score: each reading mapped to 0..1 (0.5 = random walk), then averaged
    parts = []
    if out.vr_z is not None:
        parts.append(1.0 / (1.0 + math.exp(out.vr_z)))           # z<0 -> >0.5
    if out.vr_ticks is not None:
        parts.append(min(1.0, max(0.0, 0.5 + 2.0 * (1.0 - out.vr_ticks))))
    if out.adf_t is not None:
        # under a random walk t(b) centres near -1.5; -2.86 is the 5% line
        parts.append(1.0 / (1.0 + math.exp((out.adf_t + 1.5))))
    out.score = float(np.mean(parts)) if parts else 0.5

    t, z15 = out.adf_t, out.vr_z
    z10 = _clean(z10)
    # A price that rose for hours then fell back (a hump) also fits the OU
    # regression, so the variance ratio must not show persistence (z <= 0).
    not_persisting = z15 is not None and z15 <= 0.0 and (z10 is None or z10 <= 0.5)
    if t is not None and not_persisting and (t <= DF_1 or (t <= DF_5 and z15 <= -1.645)):
        out.verdict = "REVERTING"
    elif z15 is not None and z15 >= 1.96 and z10 is not None and z10 >= 1.645:
        out.verdict = "TRENDING"
    else:
        out.verdict = "RANDOM"
    return out
