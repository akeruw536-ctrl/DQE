"""
Central configuration. Everything secret or environment-specific comes from
env vars so the same image runs unmodified on Railway.

Defaults reproduce the original Deriv Bot (Blockly) strategy exactly where
the XML specified a value; every deviation or addition is marked
"[XML]" (taken from the XML) or "[ADDED]" (an intelligence layer / safety
rail that the XML did not have) so it is obvious what you are changing.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _env_list(name: str, default: List[str]) -> List[str]:
    val = os.getenv(name)
    if not val:
        return default
    return [s.strip() for s in val.split(",") if s.strip()]


def _env_float_list(name: str, default: List[float]) -> List[float]:
    val = os.getenv(name)
    if not val:
        return default
    return [float(s) for s in val.split(",") if s.strip()]


def parse_fixed_barriers(raw: str) -> Dict[str, Tuple[float, float]]:
    """'1HZ90V:41.457:41.31,R_100:1.2:1.2' -> {'1HZ90V': (41.457, 41.31), ...}
    Each entry is SYMBOL:UPPER_OFFSET:LOWER_OFFSET, both positive point
    distances from the entry spot (the XML used +41.457 / -41.31)."""
    out: Dict[str, Tuple[float, float]] = {}
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        sym, up, lo = part.split(":")
        out[sym.strip()] = (abs(float(up)), abs(float(lo)))
    return out


@dataclass
class StakingConfig:
    # "xml_martingale" (the XML's ladder) or "fixed"
    mode: str = field(default_factory=lambda: (os.getenv("STAKING_MODE") or "xml_martingale").strip())
    # [XML] First Stake = 1
    first_stake: float = float(os.getenv("FIRST_STAKE", "1.0"))
    minimum_stake: float = float(os.getenv("STAKING_MINIMUM_STAKE", "0.35"))
    # [ADDED] hard ceiling applied AFTER the ladder. The XML had none: with
    # first stake 1 / factor 1.5 / level 5 its top rung is 97.66. Set this to
    # 100 to reproduce the XML exactly.
    maximum_stake: float = float(os.getenv("STAKING_MAXIMUM_STAKE", "25.0"))
    # [XML] Martingale Factor = 1.5: each loss does Stake += Stake * factor,
    # i.e. the stake is multiplied by (1 + factor) = 2.5.
    martingale_factor: float = float(os.getenv("MARTINGALE_FACTOR", "1.5"))
    # [XML] Martingale Level = 5: escalate through the first 5 losses, then
    # drop back to the first stake until a win resets the streak.
    martingale_level: int = int(os.getenv("MARTINGALE_LEVEL", "5"))
    # [XML] Do Martingale After = 1: start escalating from the 1st loss.
    martingale_start: int = int(os.getenv("MARTINGALE_START", "1"))


@dataclass
class MonteCarloConfig:
    minimum_paths: int = 10_000
    default_paths: int = int(os.getenv("MC_PATHS", "25000"))
    maximum_paths: int = 100_000
    near_threshold_band: float = 0.03


@dataclass
class Config:
    # --- Deriv connection ---
    deriv_api_token: str = field(default_factory=lambda: os.getenv("DERIV_API_TOKEN", ""))
    deriv_app_id: str = field(default_factory=lambda: os.getenv("DERIV_APP_ID", "1089"))
    deriv_endpoint: str = field(
        default_factory=lambda: os.getenv("DERIV_WS_URL", "wss://ws.derivws.com/websockets/v3")
    )
    # DEMO is the only default that is safe; LIVE must be requested explicitly.
    account_mode: str = field(default_factory=lambda: os.getenv("DERIV_ACCOUNT_MODE", "DEMO").upper())

    # --- persistence ---
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", ""))
    sqlite_path: str = field(default_factory=lambda: os.getenv("SQLITE_PATH", "data/dqe.db"))
    # [ADDED] own Postgres schema by default so QE never collides with ER's
    # tables when both share one Supabase project. DB_SCHEMA= (empty) -> public.
    db_schema: str = field(default_factory=lambda: os.getenv("DB_SCHEMA", "dqe").strip())

    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # --- market / contract ---
    # [XML] 1HZ90V, EXPIRYRANGE ("Ends Between"), 2 minute duration
    symbols: List[str] = field(default_factory=lambda: _env_list("SYMBOLS", ["1HZ90V"]))
    duration_minutes: int = int(os.getenv("DURATION_MINUTES", "2"))

    # --- entry ---
    # The XML bought on an EMA(7)/EMA(14) cross confirmed by tick direction
    # and candle colour. That trigger is REMOVED: an Ends Between contract has
    # no direction, so entry is decided only by the market scan, the regime
    # gate and the deep Monte Carlo. While no contract is open the market is
    # checked every ENTRY_CHECK_SECONDS (scan first -- cheap); a check that
    # reached live quotes and found nothing waits QUOTE_COOLDOWN_SECONDS.
    entry_check_seconds: float = float(os.getenv("ENTRY_CHECK_SECONDS", "5"))
    quote_cooldown_seconds: float = float(os.getenv("QUOTE_COOLDOWN_SECONDS", "15"))
    # 60s candles: ADX, range volatility and the regime detector use them
    candle_granularity_seconds: int = int(os.getenv("CANDLE_GRANULARITY_SECONDS", "60"))
    # ticks kept per symbol: feeds the market scan and the
    # deep Monte Carlo (1800 = 30 min on a 1-second index; Deriv max 5000)
    tick_buffer: int = int(os.getenv("TICK_BUFFER", "1800"))
    # seconds between ticks; 0 = auto (1 for 1HZ* symbols, 2 for R_*)
    tick_seconds: float = float(os.getenv("TICK_SECONDS", "0"))

    # --- barriers ---
    # "fixed": XML points offsets, "vol": volatility-scaled, "auto": fixed for
    # symbols listed in FIXED_BARRIERS, vol-scaled for everything else.
    barrier_mode: str = field(default_factory=lambda: os.getenv("BARRIER_MODE", "auto").lower())
    # [XML] +41.457 / -41.31 on 1HZ90V
    fixed_barriers: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: parse_fixed_barriers(os.getenv("FIXED_BARRIERS", "1HZ90V:41.457:41.31"))
    )
    # vol mode half-width = multiple * 1-minute sigma * sqrt(duration) * price.
    # At 1HZ90V's usual sigma, 1.0 reproduces the XML's ~41 points.
    barrier_vol_multiple: float = float(os.getenv("BARRIER_VOL_MULTIPLE", "1.0"))
    # [ADDED] intelligence layer: also price barrier widths scaled around the
    # base (XML) width and take the best live-priced EV. "1.0" = XML only.
    # Widths are multiples of the base (XML / vol) width, so the search is
    # adaptive: every signal prices all of them live and keeps the best.
    barrier_scales: List[float] = field(
        default_factory=lambda: _env_float_list("BARRIER_SCALES", [0.6, 0.75, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0])
    )
    # What "best" means among the ACCEPTED candidates: "edge" (model probability
    # minus Deriv's implied probability) or "ev" (edge x payout, i.e. expected
    # profit per stake). They can disagree: a tight barrier has a big payout
    # and a small edge, a wide one the reverse.
    barrier_selection: str = field(default_factory=lambda: os.getenv("BARRIER_SELECTION", "edge").lower())

    # --- intelligence gates ([ADDED], each can be switched off) ---
    use_regime_gate: bool = field(default_factory=lambda: _env_bool("USE_REGIME_GATE", True))
    range_regimes: List[str] = field(
        default_factory=lambda: _env_list(
            "RANGE_REGIMES",
            ["LOW_VOLATILITY_RANGE", "NORMAL_RANGE", "VOLATILITY_CONTRACTION", "MEAN_REVERTING"],
        )
    )
    min_regime_confidence: float = float(os.getenv("MIN_REGIME_CONFIDENCE", "0.55"))

    # [ADDED] market strength + volatility scan (app/features/market_scan.py).
    # Trades only when the market is quiet relative to its own recent history
    # and has no directional push.
    use_market_scan: bool = field(default_factory=lambda: _env_bool("USE_MARKET_SCAN", True))
    scan_short_ticks: int = int(os.getenv("SCAN_SHORT_TICKS", "60"))
    scan_long_ticks: int = int(os.getenv("SCAN_LONG_TICKS", "300"))
    # 0.5 = current volatility must be in the calmer half of the buffer
    max_vol_percentile: float = float(os.getenv("MAX_VOL_PERCENTILE", "0.5"))
    # short / long volatility; above this volatility is expanding
    max_vol_ratio: float = float(os.getenv("MAX_VOL_RATIO", "1.15"))
    # Wilder ADX(14) on 1-minute candles; above this there is a trend
    max_adx: float = float(os.getenv("MAX_ADX", "30"))
    # net tick move in its own standard deviations, short and long window
    max_trend_z: float = float(os.getenv("MAX_TREND_Z", "2.0"))

    # [ADDED] deep tick-level Monte Carlo (app/models/deep_monte_carlo.py).
    # false = the original 2-step candle Monte Carlo.
    use_deep_mc: bool = field(default_factory=lambda: _env_bool("USE_DEEP_MC", True))
    # paths PER MODEL (4 models; the terminal sample is shared by all widths)
    deep_mc_paths: int = int(os.getenv("DEEP_MC_PATHS", "20000"))
    # fewer buffered tick returns than this -> simulate on candles instead
    deep_mc_min_ticks: int = int(os.getenv("DEEP_MC_MIN_TICKS", "300"))
    # max spread between the three core models' probabilities. Wider than
    # MAX_MODEL_DISAGREEMENT (which was sized for the old 2-step model): a
    # 120-tick vol estimate alone moves a 1-sigma range by ~0.03.
    deep_mc_max_disagreement: float = float(os.getenv("DEEP_MC_MAX_DISAGREEMENT", "0.10"))
    # window (ticks) for the "volatility right now" bootstrap model
    deep_mc_now_window: int = int(os.getenv("DEEP_MC_NOW_WINDOW", "120"))
    # share of the recent drift the stress model assumes carries on (0..1)
    deep_mc_drift_persistence: float = float(os.getenv("DEEP_MC_DRIFT_PERSISTENCE", "0.3"))
    # probability that the exit tick lands between the barriers must reach
    # this (calibrated, core-model mean). 0 disables.
    min_in_range_probability: float = float(os.getenv("MIN_IN_RANGE_PROB", "0.60"))
    # the MOST pessimistic model (drift stress included) must still beat
    # Deriv's implied probability by this much. -1 disables.
    min_worst_case_edge: float = float(os.getenv("MIN_WORST_CASE_EDGE", "0.0"))

    use_edge_gate: bool = field(default_factory=lambda: _env_bool("USE_EDGE_GATE", True))
    min_payout_multiplier: float = float(os.getenv("MIN_PAYOUT_MULTIPLIER", "1.0"))
    min_edge: float = float(os.getenv("MIN_EDGE", "0.02"))
    min_ev: float = float(os.getenv("MIN_EV", "0.0"))
    max_probability_uncertainty: float = float(os.getenv("MAX_PROB_UNCERTAINTY", "0.06"))
    max_model_disagreement: float = float(os.getenv("MAX_MODEL_DISAGREEMENT", "0.05"))

    # --- session limits ---
    # [XML] Target Profit = 62, Stop Loss = 200. 0 disables either one.
    target_profit: float = float(os.getenv("TARGET_PROFIT", "62"))
    stop_loss: float = float(os.getenv("STOP_LOSS", "200"))
    # [ADDED] The XML simply stopped. A Railway service must not idle forever,
    # so by default the halt lasts until 00:00 UTC and trading resumes with a
    # fresh session. Set SESSION_HALT=false to ignore target/stop entirely.
    session_halt: bool = field(default_factory=lambda: _env_bool("SESSION_HALT", True))

    # --- risk ---
    # [XML] one contract at a time (trade_again only after the result)
    max_concurrent_contracts: int = int(os.getenv("MAX_CONCURRENT_CONTRACTS", "1"))
    max_concurrent_per_symbol: int = 1
    # 0 = disabled. Stake committed per UTC day.
    max_daily_exposure: float = float(os.getenv("MAX_DAILY_EXPOSURE", "0"))
    caution_cooldown_seconds: int = int(os.getenv("CAUTION_COOLDOWN_SECONDS", "120"))

    # --- runtime ---
    shadow_mode: bool = field(default_factory=lambda: _env_bool("SHADOW_MODE", True))
    # housekeeping cadence only -- signals are tick-driven, not polled
    scan_interval_seconds: float = float(os.getenv("SCAN_INTERVAL_SECONDS", "10"))
    health_port: int = int(os.getenv("PORT", "8080"))

    # [ADDED] directional companion (app/strategy/directional.py): a Rise/Fall
    # view alongside each Ends Between trade on these indices.
    #   shadow (default): scored at the real expiry, no money | live: also buys it | off
    directional_mode: str = field(default_factory=lambda: os.getenv("DIRECTIONAL_MODE", "shadow").strip().lower())
    directional_symbols: List[str] = field(default_factory=lambda: _env_list(
        "DIRECTIONAL_SYMBOLS", []))
    # fixed stake for live companion trades -- never on QE's martingale ladder
    directional_stake: float = field(default_factory=lambda: float(os.getenv("DIRECTIONAL_STAKE", "0.35")))
    # skip calls whose price is closer than this to its 60-min average (in std devs)
    directional_min_z: float = field(default_factory=lambda: float(os.getenv("DIRECTIONAL_MIN_Z", "0")))

    # [DQE] Ends Between trading is OFF in this build: it only trades the
    # standalone Rise/Fall below. Set ENDS_BETWEEN_ENABLED=true to run it like QE.
    ends_between_enabled: bool = field(default_factory=lambda: _env_bool("ENDS_BETWEEN_ENABLED", False))
    # standalone Rise/Fall (no Ends Between) on these indices, when QE's conditions are met
    directional_standalone_symbols: List[str] = field(default_factory=lambda: _env_list(
        "DIRECTIONAL_STANDALONE_SYMBOLS", ["1HZ75V", "1HZ90V", "1HZ100V"]))
    directional_duration_minutes: int = field(default_factory=lambda: int(os.getenv("DIRECTIONAL_DURATION_MINUTES", "3")))

    staking: StakingConfig = field(default_factory=StakingConfig)
    monte_carlo: MonteCarloConfig = field(default_factory=MonteCarloConfig)

    # [ADDED] TRADE_MODE
    #   confluence (default): a trade opens only when EVERY signal agrees at
    #     once -- scan passes, market strongly calm (MIN_CALM_SCORE), no recent
    #     push (MAX_DRIFT_Z), regime range-like, the Monte Carlo models agree
    #     with each other and even the most pessimistic one is close to Deriv's
    #     price, finishing-in-range probability >= 60%, and the contract costs
    #     at most MAX_HOUSE_EDGE below fair. After each trade the bot rests for
    #     TRADE_COOLDOWN_SECONDS, so trades never run back to back.
    #   strict: also demands a positive edge over Deriv (MIN_EDGE 0.02).
    #     Deriv prices these contracts at about fair, so it trades rarely or never.
    # Any preset variable you set explicitly in Railway wins over the preset.
    trade_mode: str = field(default_factory=lambda: os.getenv("TRADE_MODE", "confluence").strip().lower())
    max_house_edge: float = float(os.getenv("MAX_HOUSE_EDGE", "0.02"))
    # confluence signals (checked before any quote is requested)
    min_calm_score: float = float(os.getenv("MIN_CALM_SCORE", "0.75"))
    max_drift_z: float = float(os.getenv("MAX_DRIFT_Z", "1.0"))
    # rest after every settled trade (0 = none)
    trade_cooldown_seconds: float = float(os.getenv("TRADE_COOLDOWN_SECONDS", "300"))

    def __post_init__(self) -> None:
        if self.trade_mode != "confluence":
            return
        h = abs(self.max_house_edge)
        preset = {
            "MIN_EDGE": ("min_edge", -h),
            # EV = edge x payout; at a ~1.5x payout a 0.02 edge shortfall is ~0.03
            "MIN_EV": ("min_ev", -1.5 * h),
            # the most pessimistic model may sit at most 3x the house margin under Deriv's price
            "MIN_WORST_CASE_EDGE": ("min_worst_case_edge", -3.0 * h),
            "MIN_IN_RANGE_PROB": ("min_in_range_probability", 0.60),
            # cheapest contract among those that pass
            "BARRIER_SELECTION": ("barrier_selection", "ev"),
        }
        for env, (attr, value) in preset.items():
            if os.getenv(env) is None:
                setattr(self, attr, value)

    def is_live(self) -> bool:
        return self.account_mode == "LIVE"

    def validate(self) -> List[str]:
        problems = []
        if self.is_live() and not self.deriv_api_token:
            problems.append("LIVE mode requested but DERIV_API_TOKEN is not set.")
        if self.directional_mode not in ("off", "shadow", "live"):
            problems.append("DIRECTIONAL_MODE must be off, shadow or live.")
        if self.staking.mode not in ("xml_martingale", "fixed"):
            problems.append("STAKING_MODE must be 'xml_martingale' or 'fixed'.")
        if self.staking.first_stake < self.staking.minimum_stake:
            problems.append("FIRST_STAKE below STAKING_MINIMUM_STAKE.")
        if self.staking.maximum_stake < self.staking.first_stake:
            problems.append("STAKING_MAXIMUM_STAKE below FIRST_STAKE.")
        if self.staking.martingale_factor < 0:
            problems.append("MARTINGALE_FACTOR must be >= 0.")
        if self.min_payout_multiplier < 1.0:
            problems.append("MIN_PAYOUT_MULTIPLIER must be >= 1.0.")
        if self.entry_check_seconds <= 0 or self.quote_cooldown_seconds < 0:
            problems.append("ENTRY_CHECK_SECONDS must be > 0 and QUOTE_COOLDOWN_SECONDS >= 0.")
        if self.barrier_mode not in ("auto", "fixed", "vol"):
            problems.append("BARRIER_MODE must be auto, fixed or vol.")
        if self.barrier_selection not in ("edge", "ev"):
            problems.append("BARRIER_SELECTION must be edge or ev.")
        if not self.barrier_scales or any(s <= 0 for s in self.barrier_scales):
            problems.append("BARRIER_SCALES must be positive numbers.")
        if not 0.0 < self.max_vol_percentile <= 1.0:
            problems.append("MAX_VOL_PERCENTILE must be in (0, 1].")
        if self.scan_short_ticks < 10 or self.scan_long_ticks <= self.scan_short_ticks:
            problems.append("SCAN_SHORT_TICKS must be >= 10 and below SCAN_LONG_TICKS.")
        if self.use_market_scan and self.tick_buffer < self.scan_long_ticks + self.scan_short_ticks + 1:
            problems.append("TICK_BUFFER is too small for SCAN_LONG_TICKS + SCAN_SHORT_TICKS "
                            "(the scan will fall back to candles).")
        if not 0.0 <= self.deep_mc_drift_persistence <= 1.0:
            problems.append("DEEP_MC_DRIFT_PERSISTENCE must be between 0 and 1.")
        if not 0.0 <= self.min_in_range_probability < 1.0:
            problems.append("MIN_IN_RANGE_PROB must be in [0, 1).")
        if self.trade_mode not in ("confluence", "strict"):
            problems.append("TRADE_MODE must be confluence or strict.")
        if not 0.0 <= self.min_calm_score <= 1.0:
            problems.append("MIN_CALM_SCORE must be between 0 and 1.")
        if self.max_drift_z <= 0 or self.trade_cooldown_seconds < 0:
            problems.append("MAX_DRIFT_Z must be > 0 and TRADE_COOLDOWN_SECONDS >= 0.")
        if not 0.0 <= self.max_house_edge <= 0.10:
            problems.append("MAX_HOUSE_EDGE must be between 0 and 0.10.")
        if self.duration_minutes < 1:
            problems.append("DURATION_MINUTES must be >= 1.")
        if self.db_schema and not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", self.db_schema):
            problems.append("DB_SCHEMA must be lowercase letters, digits and _ (e.g. qe).")
        return problems


def load_config() -> Config:
    return Config()
