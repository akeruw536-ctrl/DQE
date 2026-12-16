# DQE -- Directional QE

A separate build of QE that trades **Rise/Fall only**, never Ends Between.
Deploy it as its own Railway service; your QE keeps running untouched.

**When** to trade is decided by QE's own code (`evaluate_entry` with
`gates_only=True`): the market scan (volatility percentile, range volatility,
volatility ratio, ADX, trend z), the regime gate, and the confluence check
(calm score >= `MIN_CALM_SCORE`, |drift z| <= `MAX_DRIFT_Z`). It stops there,
before any barrier pricing or quote.

**Which way**: the 60-minute trend. Price above its 60-minute average -> RISE,
below -> FALL; skipped when |z| < `DIRECTIONAL_MIN_Z`.

**How**: once per completed minute on each index in
`DIRECTIONAL_STANDALONE_SYMBOLS` (default 1HZ75V, 1HZ90V, 1HZ100V), one trade
at a time per index, for `DIRECTIONAL_DURATION_MINUTES`, at a fixed
`DIRECTIONAL_STAKE` (no martingale). Every trade is quoted by Deriv (real
payout) and saved in the `directional` table of schema `dqe`. Day P&L of these
trades drives `TARGET_PROFIT` / `STOP_LOSS` (pause until 00:00 UTC) and
`MAX_DAILY_EXPOSURE`.

| Variable | DQE default | Meaning |
|---|---|---|
| `DIRECTIONAL_MODE` | `shadow` | `live` buys; `shadow` quotes and scores only; `off` stops |
| `DIRECTIONAL_STANDALONE_SYMBOLS` | `1HZ75V,1HZ90V,1HZ100V` | indices to trade |
| `DIRECTIONAL_DURATION_MINUTES` | `3` | hold length |
| `DIRECTIONAL_STAKE` | `0.35` | fixed stake per trade |
| `DIRECTIONAL_MIN_Z` | `0` | skip calls this close to the 60-min average |
| `ENDS_BETWEEN_ENABLED` | `false` | `true` turns it back into QE (+ Ends Between) |
| `DB_SCHEMA` | `dqe` | its own tables, separate from QE |

Logs: `DIRECTIONAL STANDALONE: ...` at start; `... DIRECTIONAL (standalone,
live) FALL 3m (QE conditions met: ...)` per trade; `DIRECTIONAL WAITING: ...`
(at most every 10 min per index); `DIRECTIONAL SETTLED ... record x/y`; and
`DIRECTIONAL[...] settled= win_rate=` every 15 minutes.

---

(The rest of this README is QE's, which DQE is built from.)

# Quantum Ends (QE)

Python port of the **QUANTUM ENDS-IN-OUT** Deriv Bot, built on ER's
infrastructure (Deriv client, journal, settlement, restart safety, `/stats`).
Deploys exactly like ER: Dockerfile + `python run.py` on Railway.

## What was ported from the XML

| XML | QE |
|---|---|
| 1HZ90V, Ends Between (EXPIRYRANGE), 2 min | `SYMBOLS`, `DURATION_MINUTES` |
| ~~Buy when EMA(7) crosses below EMA(14), last tick a fall, last 60s candle black~~ | **Removed.** Ends Between has no direction, so entry is decided by the market scan + deep Monte Carlo only (see below) |
| Barriers +41.457 / -41.31 | `FIXED_BARRIERS` (rounded to 2dp: Deriv rejects more on some symbols) |
| Martingale: first stake 1, factor 1.5 (stake x2.5), level 5, start after loss 1, reset after level | `STAKING_MODE=xml_martingale`, ladder 1 / 2.5 / 6.25 / 15.62 / 39.06 / 97.65 / back to 1 |
| Target profit 62, stop loss 200 | `TARGET_PROFIT`, `STOP_LOSS` (day P&L from the journal) |
| One contract at a time | `MAX_CONCURRENT_CONTRACTS=1` |

## How entry works now

There is no directional trigger. While no contract is open, every
`ENTRY_CHECK_SECONDS` (default 5) the bot asks one question: *is the exit tick
likely to land between the barriers, by more than Deriv's price assumes?*

1. **Market scan** (`app/features/market_scan.py`, `USE_MARKET_SCAN`). Cheap, runs first, spends no proposals.
   - Volatility: current tick vol percentile vs the last 30 min (`MAX_VOL_PERCENTILE`, 0.5 = calmer half only), short/long vol ratio (`MAX_VOL_RATIO`, 1.15 = not expanding), Parkinson high-low vol percentile of the last 5 candles.
   - Strength: ADX(14) on 1-minute candles (`MAX_ADX`, 30), net tick move in standard deviations over 60 and 300 ticks (`MAX_TREND_Z`, 2.0).
2. **Regime gate** (unchanged).
3. **Deep Monte Carlo** (`app/models/deep_monte_carlo.py`, `USE_DEEP_MC`). Tick resolution (120 steps for 2 min on 1HZ90V), 4 models x `DEEP_MC_PATHS` (20,000) = 80,000 paths, simulated once and scored against every barrier width:
   - `bootstrap_now`: resampled ticks at the current (120-tick) volatility
   - `block_long`: block-resampled ticks at the 30-minute volatility
   - `garch_t`: GARCH(1,1) with Student-t shocks, fitted to the buffer, so volatility can wake up mid-contract
   - `drift_stress`: assumes part (`DEEP_MC_DRIFT_PERSISTENCE`, 0.3) of the recent drift carries on
   The probability is the mean of the first three; `drift_stress` is only used as the worst case.
4. **Live quote + gates**: edge/EV as before, plus `MIN_IN_RANGE_PROB` (0.60), the most pessimistic model must still beat Deriv's implied probability (`MIN_WORST_CASE_EDGE`, 0.0), and the three core models must agree within `DEEP_MC_MAX_DISAGREEMENT` (0.10).
   If quotes were spent and nothing passed, the next check waits `QUOTE_COOLDOWN_SECONDS` (15).

Scan/regime rejections are logged at most once a minute as `WAITING: ...` and are not written to the journal (they happen every few seconds). Quoted rejections are journaled as before. `/stats` shows the latest scan under `market`.

## Earlier additions (each can be switched off)

1. **Regime gate** (`USE_REGIME_GATE`): an Ends Between pays when price stays put. Trades only in range-like regimes (`RANGE_REGIMES`).
2. **Monte Carlo + calibration + live proposal + edge gate** (`USE_EDGE_GATE`, `MIN_EDGE`, `MIN_EV`; the original 2-step candle Monte Carlo is still used with `USE_DEEP_MC=false`): prices the probability of finishing inside the barriers, compares it with what Deriv charges, and learns from settled trades.
3. **Adaptive barriers** (`BARRIER_SCALES`, `BARRIER_SELECTION`): on every entry check that passes the scan, 9 widths (0.6x to 2.0x the XML width) are quoted live in parallel; every one that passes the gates is a candidate and the best is bought. `BARRIER_SELECTION=edge` (default) picks the highest edge, `ev` the highest expected profit per stake. `BARRIER_SCALES=1.0` = XML barriers only.
4. **Volatility-scaled barriers** (`BARRIER_MODE=auto|vol|fixed`): the XML's 41 points only make sense for 1HZ90V (it is ~1 sigma of a 2-minute move there). Other symbols get `BARRIER_VOL_MULTIPLE x sigma x sqrt(minutes)`.
5. **Safety rails**: `STAKING_MAXIMUM_STAKE` (the XML had none), session halt that lasts until 00:00 UTC instead of stopping forever, DB retry/fallback, restart-safe ladder.

With `USE_MARKET_SCAN=false USE_REGIME_GATE=false USE_EDGE_GATE=false BARRIER_SCALES=1.0 STAKING_MAXIMUM_STAKE=100` it is the XML's contract, barriers and staking, buying on every entry check (there is no longer an EMA trigger to fall back to).

## Railway
Variables: see `.env.example`. Start with `DERIV_ACCOUNT_MODE=DEMO`, `SHADOW_MODE=true`, `DB_SCHEMA=qe`.
Logs to look for: `STAKE LADDER`, `MARKET SCAN:`, `tick stream subscribed`, `WAITING:`, `deepMC ticks steps=120`, `TRADE EXECUTED` / `SHADOW TRADE`, `SETTLED`.
`/stats` shows session P&L, loss streak, next stake, win rate vs predicted probability.

## Known limits
- Tick streaming is new to this client (ER polls). It routes by subscription id with a symbol fallback, but verify `deepMC` lines appear on demo.
- **Volatility indices are generated at a constant volatility.** On 1HZ90V, a calm patch does not predict a calm next 2 minutes. In a simulation of 1,500 entries, scan-passed entries finished in range 70.1% of the time against 70.9% for the rest; with real volatility clustering it was 72.6% vs 72.8%. The deep Monte Carlo's own estimates matched the real rates (69.4% predicted vs 70.1% actual). It sees no edge unless Deriv's payout is generous, and then the bot doesn't trade. That is the intended behaviour. Judge it by `/stats` (win rate vs `avg_predicted` vs `avg_implied`) over a few hundred shadow trades.
