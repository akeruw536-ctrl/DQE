"""
Directional companion [ADDED].

Whenever QE opens an Ends Between trade on a DIRECTIONAL_SYMBOLS index, the
companion takes a Rise/Fall view on the same index for the same duration:

    side = RISE if the price is above its 60-minute average, FALL if below
           (trend-following: "z60 follow")

measured on COMPLETED 1-minute candles only (the forming candle is ignored),
exactly as backtested on QE's 1,931 trades (Nov 12 - Dec 9):

    RDBEAR  530 trades  55.7% right  (57.2% first half, 53.9% second half)
    1HZ10V 1337 trades  49.4% right  (coin flip in that sample)

Break-even for Rise/Fall at ~1.95x payout is ~51.3%.

STANDALONE (DIRECTIONAL_STANDALONE_SYMBOLS): Rise/Fall ONLY on those indices,
no Ends Between. Once per completed minute, per index, with no trade already
open there, QE's OWN conditions are checked with QE's own code (engine.
evaluate_entry with gates_only=True): the market scan (volatility percentile,
range volatility, volatility ratio, ADX, trend z), the regime gate, and the
confluence check (calm score >= MIN_CALM_SCORE, |drift z| <= MAX_DRIFT_Z).
When QE would call the market calm enough to trade, and |z| >= DIRECTIONAL_MIN_Z,
a Rise/Fall following the 60-min trend opens for DIRECTIONAL_DURATION_MINUTES.

DIRECTIONAL_MODE (applies to both)
    shadow (default)  record and score every call at its real expiry; no money
    live              also buy the Rise/Fall contract at DIRECTIONAL_STAKE
    off               nothing

The companion is kept apart from QE's own book: its own table
(`directional`), its own fixed stake, and it never touches QE's martingale
streak, session P&L, concurrency slots or calibration.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

WINDOW = 60


@dataclass
class DirectionalCall:
    side: Optional[str]          # "RISE" | "FALL" | None (abstain)
    z: Optional[float]           # price vs 60-candle average, in that window's std devs
    reason: str


def trend_call(candles: List[dict], now: float, granularity: int = 60, min_abs_z: float = 0.0) -> DirectionalCall:
    """`candles`: Deriv candles (dicts with epoch = open time, close). Only
    candles that had closed by `now` are used."""
    closes = [float(c["close"]) for c in candles
              if c.get("close") is not None and int(c.get("epoch", 0)) + granularity <= now]
    if len(closes) < WINDOW:
        return DirectionalCall(None, None, f"only {len(closes)} completed candles (needs {WINDOW})")
    w = np.log(np.asarray(closes[-WINDOW:], dtype=float))
    sd = float(w.std())
    if not math.isfinite(sd) or sd <= 0:
        return DirectionalCall(None, None, "flat price window")
    z = float((w[-1] - w.mean()) / sd)
    if abs(z) < min_abs_z or z == 0:
        return DirectionalCall(None, z, f"|z|={abs(z):.2f} below DIRECTIONAL_MIN_Z {min_abs_z:g}")
    return DirectionalCall("RISE" if z > 0 else "FALL", z,
                           f"price {'above' if z > 0 else 'below'} its 60-min average (z={z:+.2f})")


def completed_closes(candles: List[dict], now: float, granularity: int = 60) -> List[float]:
    return [float(c["close"]) for c in candles
            if c.get("close") is not None and int(c.get("epoch", 0)) + granularity <= now]


def rise_fall_won(side: str, entry: float, exit_: float) -> bool:
    """Deriv Rise/Fall: strictly higher (Rise) / strictly lower (Fall); equal loses."""
    return exit_ > entry if side == "RISE" else exit_ < entry
