"""
Deep Monte Carlo for the Ends Between terminal price [ADDED].

The original engine (monte_carlo.py) simulated a 2-minute contract as TWO
1-minute steps resampled from candle closes. That throws away almost all
the information the tick stream carries. This engine:

  1. simulates at TICK resolution (120 steps for 2 minutes on a 1-second
     index, 60 on a 2-second one), from the buffered tick returns;
  2. runs FOUR structurally different models, so one model's blind spot is
     caught by another;
  3. simulates the terminal-price distribution ONCE per signal and scores
     every barrier candidate against the same paths -- the terminal price
     does not depend on where the barriers are, so pricing 9 widths costs
     the same as pricing one. That is what makes ~80k paths x 120 steps
     affordable on every signal.

The four models
  bootstrap_now   i.i.d. resampling of demeaned tick returns, rescaled to the
                  CURRENT short-window volatility.
  block_long      block bootstrap of demeaned tick returns at their own
                  (long-run) volatility. Keeps short-range autocorrelation
                  and volatility clustering inside each block.
  garch_t         GARCH(1,1) with Student-t shocks, fitted to the buffer by a
                  small vectorised grid search (variance targeting), started
                  from the latest conditional variance. Volatility evolves
                  along each path -- a calm market can wake up mid-contract.
  drift_stress    Gaussian paths whose drift is drawn per path around the
                  recent drift (shrunk by DEEP_MC_DRIFT_PERSISTENCE). If the
                  last few minutes trended, this model assumes some of that
                  push carries on; in a flat market it agrees with the rest.

What the engine uses
  probability        mean of the three CORE models (bootstrap_now, block_long,
                     garch_t), fed to calibration and the edge gate
  worst_probability  the most pessimistic of all FOUR, drift_stress included
                     (worst-case edge gate). drift_stress is deliberately kept
                     out of the mean: it is a stress test, and averaging it
                     in would bias every estimate low.
  disagreement       max - min across the core models: a large spread is the
                     models saying "we don't know", a reason to stand aside
  uncertainty        Monte Carlo standard error of the core estimate

Deriv settles Ends Between on the exit spot being STRICTLY between the
barriers, and that is what is counted here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

MODELS = ("bootstrap_now", "block_long", "garch_t", "drift_stress")
CORE_MODELS = ("bootstrap_now", "block_long", "garch_t")   # averaged into `probability`
MIN_POOL = 30            # fewer returns than this -> no simulation
GARCH_MAX_FIT = 3000     # fit on at most the last N returns
_ALPHAS = np.array([0.02, 0.04, 0.07, 0.10, 0.15, 0.20])
_PERSIST = np.array([0.70, 0.85, 0.93, 0.97, 0.99])


@dataclass
class GarchFit:
    omega: float
    alpha: float
    beta: float
    next_variance: float     # one-step-ahead conditional variance
    df: float                # Student-t degrees of freedom for the shocks


@dataclass
class DeepMCResult:
    probability: float
    worst_probability: float
    per_model: Dict[str, float]
    probability_uncertainty: float
    model_disagreement: float
    path_count: int
    steps: int
    resolution: str


@dataclass
class TerminalSample:
    """Simulated terminal prices, per model, for one entry spot."""
    price: float
    finals: Dict[str, np.ndarray]
    steps: int
    resolution: str                    # "ticks" | "candles"
    garch: Optional[GarchFit] = None
    info: Dict[str, float] = field(default_factory=dict)

    @property
    def path_count(self) -> int:
        return int(sum(len(v) for v in self.finals.values()))

    def probability(self, lower: float, upper: float) -> DeepMCResult:
        if not self.finals:
            return DeepMCResult(0.5, 0.0, {}, 0.5, 1.0, 0, self.steps, self.resolution)
        per = {m: float(np.mean((f > lower) & (f < upper))) for m, f in self.finals.items()}
        core = np.array([per[m] for m in CORE_MODELS if m in per])
        if core.size == 0:
            core = np.array(list(per.values()))
        p = float(core.mean())
        n_core = int(sum(len(self.finals[m]) for m in CORE_MODELS if m in self.finals)) or self.path_count
        se = math.sqrt(max(p * (1.0 - p), 0.0) / n_core) if n_core else 0.5
        return DeepMCResult(
            probability=p, worst_probability=float(min(per.values())), per_model=per,
            probability_uncertainty=se, model_disagreement=float(core.max() - core.min()),
            path_count=self.path_count, steps=self.steps, resolution=self.resolution,
        )


# ---------------------------------------------------------------- fitting
def student_t_df(returns: np.ndarray) -> float:
    """Method-of-moments df from excess kurtosis: k = 6 / (df - 4)."""
    r = np.asarray(returns, dtype=float)
    if len(r) < 20:
        return 30.0
    s = r.std()
    if s <= 0:
        return 30.0
    k = float(np.mean(((r - r.mean()) / s) ** 4) - 3.0)
    if k <= 0.05:
        return 30.0
    return float(np.clip(4.0 + 6.0 / k, 4.5, 30.0))


def fit_garch(returns: np.ndarray) -> Optional[GarchFit]:
    """GARCH(1,1) by Gaussian quasi-maximum likelihood over a grid of
    (alpha, persistence), with omega fixed by variance targeting so the
    long-run variance equals the sample variance. All grid points are
    filtered simultaneously (one pass over time), so this costs a few
    milliseconds even on thousands of returns."""
    r = np.asarray(returns, dtype=float)[-GARCH_MAX_FIT:]
    r = r - r.mean()
    if len(r) < MIN_POOL:
        return None
    var = float(np.var(r, ddof=1))
    if var <= 0:
        return None
    a, p = np.meshgrid(_ALPHAS, _PERSIST)
    a, p = a.ravel(), p.ravel()
    ok = p > a
    a, p = a[ok], p[ok]
    b = p - a
    w = (1.0 - p) * var
    h = np.full(len(a), var)
    ll = np.zeros(len(a))
    r2 = r * r
    for x2 in r2:
        ll -= 0.5 * (np.log(h) + x2 / h)
        h = w + a * x2 + b * h
    i = int(np.argmax(ll))
    # residuals under the winning fit, for the shock distribution
    hi = var
    z = np.empty(len(r))
    for t, x in enumerate(r):
        z[t] = x / math.sqrt(hi)
        hi = w[i] + a[i] * x * x + b[i] * hi
    return GarchFit(omega=float(w[i]), alpha=float(a[i]), beta=float(b[i]),
                    next_variance=float(h[i]), df=student_t_df(z))


# ------------------------------------------------------------- simulators
def _bootstrap(pool: np.ndarray, steps: int, n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Sum of `steps` resampled returns per path (block=1 -> i.i.d.)."""
    m = len(pool)
    block = max(1, min(block, m))
    n_blocks = int(math.ceil(steps / block))
    starts = rng.integers(0, m - block + 1, size=(n, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, n_blocks * block)[:, :steps]
    return pool[idx].sum(axis=1)


def _t_shocks(df: float, size, rng: np.random.Generator) -> np.ndarray:
    if df >= 30:
        return rng.standard_normal(size)
    return rng.standard_t(df, size=size) * math.sqrt((df - 2.0) / df)


def _garch_paths(g: GarchFit, steps: int, n: int, rng: np.random.Generator) -> np.ndarray:
    h = np.full(n, g.next_variance)
    total = np.zeros(n)
    for _ in range(steps):
        r = np.sqrt(h) * _t_shocks(g.df, n, rng)
        total += r
        h = g.omega + g.alpha * r * r + g.beta * h
    return total


def garch_horizon_sigma(g: GarchFit, steps: int) -> float:
    """sqrt of the expected summed variance over `steps` (closed form)."""
    p = g.alpha + g.beta
    long_var = g.omega / (1.0 - p) if p < 1 else g.next_variance
    total = 0.0
    h = g.next_variance
    for _ in range(steps):
        total += h
        h = long_var + p * (h - long_var)
    return math.sqrt(max(total, 0.0))


# ------------------------------------------------------------------- main
def simulate_terminal(
    price: float,
    returns: np.ndarray,
    steps: int,
    paths_per_model: int,
    short_window: int = 60,
    drift_window: int = 120,
    drift_persistence: float = 0.3,
    resolution: str = "ticks",
    seed: Optional[int] = None,
) -> TerminalSample:
    """Terminal-price sample for every model. `returns` are log returns at
    the simulation's step size (ticks, or candles as a fallback)."""
    rng = np.random.default_rng(seed)
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < MIN_POOL or steps <= 0 or price <= 0:
        return TerminalSample(price, {}, steps, resolution)

    pool = r - r.mean()
    pool_sigma = float(np.std(pool, ddof=1))
    short_n = min(short_window, len(r))
    short_sigma = float(np.std(r[-short_n:], ddof=1)) if short_n > 1 else pool_sigma
    n = max(1000, int(paths_per_model))
    block = max(2, int(round(math.sqrt(steps))))
    finals: Dict[str, np.ndarray] = {}

    scale = short_sigma / pool_sigma if pool_sigma > 0 else 1.0
    finals["bootstrap_now"] = price * np.exp(_bootstrap(pool * scale, steps, n, 1, rng))
    finals["block_long"] = price * np.exp(_bootstrap(pool, steps, n, block, rng))

    g = fit_garch(r)
    if g is not None:
        finals["garch_t"] = price * np.exp(_garch_paths(g, steps, n, rng))
        horizon_sigma = garch_horizon_sigma(g, steps)
    else:
        horizon_sigma = pool_sigma * math.sqrt(steps)

    dw = min(drift_window, len(r))
    recent = r[-dw:]
    mu_hat = float(recent.mean())
    mu_se = (float(recent.std(ddof=1)) / math.sqrt(dw)) if dw > 1 else 0.0
    mu = drift_persistence * rng.normal(mu_hat, mu_se, size=n)
    finals["drift_stress"] = price * np.exp(mu * steps + horizon_sigma * rng.standard_normal(n))

    info = {"pool_sigma": pool_sigma, "short_sigma": short_sigma, "horizon_sigma": horizon_sigma,
            "mu_hat_z": (mu_hat / mu_se) if mu_se > 0 else 0.0}
    return TerminalSample(price, finals, steps, resolution, garch=g, info=info)


def steps_for(duration_minutes: int, tick_seconds: float) -> int:
    return max(1, int(round(duration_minutes * 60.0 / max(tick_seconds, 0.1))))


def tick_seconds_for(symbol: str, configured: float = 0.0) -> float:
    """Deriv's 1HZ* indices tick every second, the classic R_* every two."""
    if configured and configured > 0:
        return float(configured)
    return 1.0 if symbol.upper().startswith("1HZ") else 2.0


def choose_resolution(ticks: Optional[np.ndarray], closes: np.ndarray, duration_minutes: int,
                      tick_seconds: float, min_tick_returns: int) -> Tuple[np.ndarray, int, str]:
    """(returns, steps, resolution): ticks when enough are buffered, else candles."""
    if ticks is not None and len(ticks) > min_tick_returns:
        t = np.asarray(ticks, dtype=float)
        t = t[t > 0]
        if len(t) > min_tick_returns:
            return np.diff(np.log(t)), steps_for(duration_minutes, tick_seconds), "ticks"
    c = np.asarray(closes, dtype=float)
    c = c[c > 0]
    rets = np.diff(np.log(c)) if len(c) > 1 else np.array([])
    return rets, max(1, int(duration_minutes)), "candles"
