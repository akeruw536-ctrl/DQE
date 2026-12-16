import numpy as np
import pytest

from app.features.mean_reversion import (
    MeanReversionReading, detect_mean_reversion, ou_fit, variance_ratio,
)

TPM = 30  # ticks per minute (2-second ticks)


def _market(kind, seed, hl_min=5.0, n_min=300):
    rng = np.random.default_rng(seed)
    n = n_min * TPM
    s = 0.0002
    e = rng.standard_normal(n) * s
    x = np.zeros(n)
    if kind == "rw":
        x = np.cumsum(e)
    elif kind == "ou":
        b = np.log(2) / (hl_min * TPM)
        for i in range(1, n):
            x[i] = x[i - 1] * (1 - b) + e[i]
    elif kind == "trend":
        m = 0.0
        for i in range(1, n):
            m = 0.9995 * m + 0.02 * e[i]
            x[i] = x[i - 1] + e[i] + m
    p = 100 * np.exp(x)
    return p[TPM - 1::TPM], p[-1800:]


def test_warming_up_with_short_history():
    r = detect_mean_reversion(np.linspace(100, 101, 50))
    assert r.verdict == "WARMING UP" and r.score == 0.5


def test_variance_ratio_near_one_on_random_walk():
    r = np.random.default_rng(0).standard_normal(5000)
    vr, z = variance_ratio(r, 10)
    assert abs(vr - 1) < 0.15 and abs(z) < 3


def test_variance_ratio_below_one_on_reversal():
    e = np.random.default_rng(0).standard_normal(5001)
    r = e[1:] - 0.6 * e[:-1]          # MA(1) with negative coefficient reverts
    vr, z = variance_ratio(r, 10)
    assert vr < 0.7 and z < -5


def test_ou_fit_recovers_half_life():
    rng = np.random.default_rng(3)
    b = np.log(2) / 10
    x = np.zeros(3000)
    for i in range(1, 3000):
        x[i] = x[i - 1] * (1 - b) + rng.standard_normal()
    t, hl = ou_fit(x)
    assert t < -5 and 7 < hl < 14


def test_random_walks_rarely_read_reverting():
    verdicts = [detect_mean_reversion(*_market("rw", s)).verdict for s in range(60)]
    assert verdicts.count("REVERTING") <= 3


def test_fast_reversion_is_caught():
    verdicts = [detect_mean_reversion(*_market("ou", s, hl_min=5)).verdict for s in range(30)]
    assert verdicts.count("REVERTING") >= 27


def test_trending_market_never_reads_reverting():
    rs = [detect_mean_reversion(*_market("trend", s)) for s in range(30)]
    assert sum(r.verdict == "REVERTING" for r in rs) == 0
    assert sum(r.verdict == "TRENDING" for r in rs) >= 25


def test_no_half_life_claimed_without_significant_pull():
    closes, ticks = _market("rw", 5)
    r = detect_mean_reversion(closes, ticks)
    if r.adf_t is not None and r.adf_t > -2.86:
        assert r.half_life_min is None


def test_reading_row_and_summary():
    closes, ticks = _market("ou", 1)
    r = detect_mean_reversion(closes, ticks)
    row = r.as_row()
    assert set(row) == {"mr_verdict", "mr_score", "mr_vr_z", "mr_vr_ticks", "mr_adf_t", "mr_half_life"}
    assert r.summary().startswith("mr=")
    assert 0.0 <= r.score <= 1.0
    assert MeanReversionReading().summary().startswith("mr=WARMING UP")


def test_handles_flat_and_bad_values():
    closes = np.full(300, 100.0)
    r = detect_mean_reversion(closes, np.full(1800, 100.0))
    assert r.verdict in ("RANDOM", "WARMING UP")
    closes = np.concatenate([np.full(10, np.nan), 100 + np.cumsum(np.random.default_rng(1).standard_normal(300)) * 0.01])
    assert detect_mean_reversion(closes).verdict in ("RANDOM", "REVERTING", "TRENDING")
