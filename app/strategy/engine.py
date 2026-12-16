"""
Decision pipeline for an Ends Between (EXPIRYRANGE) entry. There is no
directional trigger: the caller runs this every ENTRY_CHECK_SECONDS while no
contract is open, and the market itself decides.

    entry check
      -> market scan          [ADDED]  quiet volatility + no trend strength
      -> regime gate          [ADDED]  range contract needs a range-like market
      -> barrier candidates             XML offsets (+ scaled widths [ADDED])
      -> deep Monte Carlo + calibration [ADDED]  P(exit tick inside barriers),
                                        tick-level, 4-model ensemble, one shared
                                        terminal sample for every width
      -> live Deriv proposal            never trade on theoretical payout
      -> edge / EV / uncertainty gate [ADDED]
         + in-range probability floor + worst-case-model edge
      -> best accepted candidate (BARRIER_SELECTION: edge or ev) is returned for execution

Each [ADDED] layer can be switched off (USE_MARKET_SCAN / USE_REGIME_GATE /
USE_EDGE_GATE / USE_DEEP_MC), and with the gates off the bot is the plain XML
strategy minus its old EMA trigger: buy at the XML barriers whenever Deriv quotes a payout
above the stake.
"""
from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from app.deriv.client import DerivClient
from app.features.market_scan import MarketScan, ScanThresholds, scan_market
from app.features.stats import detect_regime, log_returns, realized_volatility
from app.features.mean_reversion import detect_mean_reversion
from app.models.calibration import CalibrationTracker
from app.models.deep_monte_carlo import (TerminalSample, choose_resolution, simulate_terminal,
                                         tick_seconds_for)
from app.models.monte_carlo import MCResult, estimate_probability_in_range
from app.strategy.barriers import BarrierChoice, candidate_barriers
from app.strategy.filters import evaluate

MODEL_VERSION = "qe-v2"
MIN_HISTORY_CANDLES = 70


@dataclass
class ScanOutcome:
    symbol: str
    traded: bool
    trade_row: Optional[dict]
    rejections: List[dict]
    scan: Optional[MarketScan] = None
    detail: Optional[dict] = None          # gates_only: what passed (calm, drift, regime)


def _rejection(symbol: str, duration: int, regime: str, reason: str, **extra) -> dict:
    # extra may carry mr_verdict / mr_score (information only)
    row = {
        "symbol": symbol, "duration_minutes": duration, "lower_barrier": None, "upper_barrier": None,
        "raw_probability": None, "calibrated_probability": None, "payout": None,
        "implied_probability": None, "edge": None, "expected_value": None,
        "regime": regime, "rejection_reason": reason,
    }
    row.update(extra)
    return row


def scan_thresholds(cfg) -> ScanThresholds:
    return ScanThresholds(short_ticks=cfg.scan_short_ticks, long_ticks=cfg.scan_long_ticks,
                          max_vol_percentile=cfg.max_vol_percentile, max_vol_ratio=cfg.max_vol_ratio,
                          max_adx=cfg.max_adx, max_trend_z=cfg.max_trend_z)


def _deep_sample(symbol: str, closes: np.ndarray, ticks, current_price: float, cfg,
                 measured_tick_seconds: Optional[float] = None) -> TerminalSample:
    """CPU-bound (~0.1s for 80k paths x 120 steps); run through to_thread.
    Tick spacing: TICK_SECONDS if set, else what was measured from Deriv's
    tick timestamps, else 1s for 1HZ* / 2s for anything else."""
    spacing = cfg.tick_seconds if cfg.tick_seconds > 0 else (measured_tick_seconds or 0.0)
    rets, steps, resolution = choose_resolution(
        ticks, closes, cfg.duration_minutes, tick_seconds_for(symbol, spacing), cfg.deep_mc_min_ticks)
    return simulate_terminal(
        current_price, rets, steps, cfg.deep_mc_paths,
        short_window=cfg.deep_mc_now_window if resolution == "ticks" else 20,
        drift_window=min(120, cfg.scan_long_ticks) if resolution == "ticks" else 20,
        drift_persistence=cfg.deep_mc_drift_persistence, resolution=resolution,
    )


def _price_candidates(current_price: float, rets: np.ndarray, duration: int, current_vol: float,
                      choices: List[BarrierChoice], n_paths: int) -> List[MCResult]:
    """CPU-bound; called through asyncio.to_thread so the WebSocket pump and
    tick stream keep being serviced while we simulate."""
    return [
        estimate_probability_in_range(
            current_price, rets, duration,
            current_price + ch.lower_offset, current_price + ch.upper_offset,
            current_vol, n_paths,
        )
        for ch in choices
    ]


async def evaluate_entry(
    symbol: str,
    closes: np.ndarray,
    current_price: float,
    client: DerivClient,
    calibration: CalibrationTracker,
    staking,
    cfg,
    logger,
    consecutive_losses: int = 0,
    stake_multiplier: float = 1.0,
    extra_edge_requirement: float = 0.0,
    candles: Optional[list] = None,
    ticks: Optional[np.ndarray] = None,
    tick_seconds: Optional[float] = None,
    gates_only: bool = False,
) -> ScanOutcome:
    """`candles` (OHLC dicts) and `ticks` (recent tick quotes) feed the market
    scan and the deep Monte Carlo. Without them both fall back to `closes`.

    gates_only=True [ADDED, directional standalone]: run QE's own market
    conditions -- market scan, regime gate, and the confluence check (calm
    score, drift) -- and stop there, before any barrier pricing or quote.
    traded=True then means "QE's conditions are met right now"."""
    duration = cfg.duration_minutes
    if len(closes) < MIN_HISTORY_CANDLES:
        logger.debug(f"{symbol}: warming up ({len(closes)} candles)")
        return ScanOutcome(symbol, False, None, [])

    rets = log_returns(closes)
    current_vol = realized_volatility(rets[-20:]) if len(rets) >= 20 else realized_volatility(rets)
    pool_sigma = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    regime = detect_regime(closes)
    regime_name = regime.regime.value
    # information only: logged and saved, never gates (see mean_reversion.py)
    mr = detect_mean_reversion(closes, ticks)

    # ---- market strength + volatility scan ----------------------------
    if candles is None:
        candles = [{"open": c, "high": c, "low": c, "close": c} for c in closes]
    scan = scan_market(ticks, candles, scan_thresholds(cfg))
    if cfg.use_market_scan and not scan.passed:
        reason = "MARKET SCAN: " + "; ".join(scan.reasons)
        logger.debug(f"{symbol} | {scan.summary()} -> {reason}")
        return ScanOutcome(symbol, False, None, [_rejection(
            symbol, duration, regime_name, reason, calm_score=scan.calm_score,
            mr_verdict=mr.verdict, mr_score=mr.score)], scan)

    # ---- regime gate -------------------------------------------------
    if cfg.use_regime_gate and (regime_name not in cfg.range_regimes
                                or regime.confidence < cfg.min_regime_confidence):
        reason = (f"REGIME {regime_name}({regime.confidence:.2f}) NOT RANGE-FRIENDLY"
                  if regime_name not in cfg.range_regimes else "REGIME CONFIDENCE TOO LOW")
        logger.debug(f"{symbol} | regime={regime_name}({regime.confidence:.2f}) "
                     f"vol={current_vol:.5f} -> {reason}")
        return ScanOutcome(symbol, False, None, [_rejection(
            symbol, duration, regime_name, reason, calm_score=scan.calm_score,
            mr_verdict=mr.verdict, mr_score=mr.score)], scan)

    if gates_only and not cfg.use_deep_mc:
        return ScanOutcome(symbol, True, None, [], scan, {
            "calm": scan.calm_score, "regime": regime_name, "drift_z": None})

    # ---- barrier candidates ------------------------------------------
    choices = candidate_barriers(
        symbol, cfg.barrier_mode, cfg.fixed_barriers, cfg.barrier_vol_multiple,
        pool_sigma, current_price, duration, cfg.barrier_scales,
    )
    if not choices:
        logger.warning(f"{symbol}: no usable barriers (mode={cfg.barrier_mode}) -- entry skipped")
        return ScanOutcome(symbol, False, None, [], scan)

    deep: Optional[TerminalSample] = None
    if cfg.use_deep_mc:
        deep = await asyncio.to_thread(_deep_sample, symbol, closes, ticks, current_price, cfg, tick_seconds)
        mcs = [None] * len(choices)
        if not deep.finals:
            logger.warning(f"{symbol}: deep Monte Carlo had too little data -- entry skipped")
            return ScanOutcome(symbol, False, None, [], scan)
        # ---- confluence: strongly calm and no recent push, before any quote
        drift_z = float(deep.info.get("mu_hat_z", 0.0))
        missing = []
        if cfg.use_market_scan and scan.calm_score < cfg.min_calm_score:
            missing.append(f"CALM {scan.calm_score:.2f}<{cfg.min_calm_score:.2f}")
        if abs(drift_z) > cfg.max_drift_z:
            missing.append(f"DRIFT |z| {abs(drift_z):.2f}>{cfg.max_drift_z:.2f}")
        if missing:
            reason = "SIGNALS DISAGREE: " + "; ".join(missing)
            logger.debug(f"{symbol} | {scan.summary()} -> {reason}")
            return ScanOutcome(symbol, False, None, [_rejection(
                symbol, duration, regime_name, reason, calm_score=scan.calm_score,
            mr_verdict=mr.verdict, mr_score=mr.score)], scan)
        g = deep.garch
        logger.info(
            f"{symbol} | {scan.summary()} | deepMC {deep.resolution} "
            f"steps={deep.steps} paths={deep.path_count} "
            f"garch(a={g.alpha if g else 0:.2f},b={g.beta if g else 0:.2f},df={g.df if g else 0:.1f}) "
            f"drift_z={deep.info.get('mu_hat_z', 0.0):+.2f} | {mr.summary()}"
        )
        if gates_only:
            return ScanOutcome(symbol, True, None, [], scan, {
                "calm": scan.calm_score, "regime": regime_name, "drift_z": drift_z})
    else:
        mcs = await asyncio.to_thread(
            _price_candidates, current_price, rets, duration, current_vol, choices,
            cfg.monte_carlo.default_paths,
        )

    stake = staking.stake_for(consecutive_losses=consecutive_losses)
    if stake_multiplier != 1.0:
        stake = max(round(stake * stake_multiplier, 2), cfg.staking.minimum_stake)
    calibration_buckets = calibration.snapshot()

    # Edge gate off => only "payout must exceed stake" (and MIN_PAYOUT_MULTIPLIER) remain.
    if cfg.use_edge_gate:
        gate = dict(min_edge=cfg.min_edge, min_ev=cfg.min_ev,
                    max_probability_uncertainty=cfg.max_probability_uncertainty,
                    max_model_disagreement=(cfg.deep_mc_max_disagreement if cfg.use_deep_mc
                                            else cfg.max_model_disagreement),
                    extra_edge_requirement=extra_edge_requirement)
    else:
        gate = dict(min_edge=-1.0, min_ev=-1.0, max_probability_uncertainty=1.0,
                    max_model_disagreement=1.0, extra_edge_requirement=0.0)

    rejections: List[dict] = []
    best_decision = None
    best_row = None

    # Quote every width at once (the client rate-limits internally): one
    # round-trip of latency instead of N, and the proposals are all equally
    # fresh when the winner is bought.
    valid = [(ch, mc) for ch, mc in zip(choices, mcs)
             if ch.upper_offset > ch.lower_offset and ch.lower_offset < 0 < ch.upper_offset]
    quotes = await asyncio.gather(*[
        client.request_proposal(symbol=symbol, duration_minutes=duration, stake=stake,
                                lower_barrier=ch.lower_offset, upper_barrier=ch.upper_offset)
        for ch, _ in valid
    ], return_exceptions=True)

    def _score(d) -> float:
        return d.edge if cfg.barrier_selection == "edge" else d.expected_value

    for (ch, mc), proposal in zip(valid, quotes):
        lower_offset, upper_offset = ch.lower_offset, ch.upper_offset
        if deep is not None:
            # Same terminal paths for every width. Barriers are placed around
            # the spot the simulation started from; the entry-spot shift
            # Deriv applies moves both barriers together, so it is ignored.
            mc = deep.probability(current_price + lower_offset, current_price + upper_offset)
        worst_p = getattr(mc, "worst_probability", mc.probability)
        calibrated = calibration.calibrate(mc.probability, buckets=calibration_buckets)
        if isinstance(proposal, Exception):
            logger.warning(f"{symbol}: proposal failed for x{ch.scale:g} ({proposal!r}) -- skipping candidate")
            continue

        payout = float(proposal.get("payout", 0.0) or 0.0)
        proposal_id = proposal.get("id")
        if payout <= 0 or not proposal_id:
            continue

        # Settle shadow trades against what Deriv actually quoted: the
        # rounded offsets applied to Deriv's own reference spot.
        try:
            entry_spot = float(proposal.get("spot") or current_price)
        except (TypeError, ValueError):
            entry_spot = current_price

        decision = evaluate(
            calibrated_probability=calibrated,
            probability_uncertainty=mc.probability_uncertainty,
            payout=payout, stake=stake,
            min_payout_multiplier=cfg.min_payout_multiplier,
            min_edge=gate["min_edge"], min_ev=gate["min_ev"],
            max_probability_uncertainty=gate["max_probability_uncertainty"],
            extra_edge_requirement=gate["extra_edge_requirement"],
            model_disagreement=mc.model_disagreement,
            max_model_disagreement=gate["max_model_disagreement"],
            regime_confidence=regime.confidence, min_regime_confidence=0.0,
            duration_minutes=duration, edge_duration_scaling=0.0,
        )
        # Deep-MC gates, part of the edge gate: the exit tick must be likely
        # to land between the barriers, and even the most pessimistic model
        # (trend-continuation stress included) must still see an edge.
        if decision.accept and cfg.use_edge_gate:
            if cfg.min_in_range_probability > 0 and calibrated < cfg.min_in_range_probability:
                decision.accept, decision.reason = False, f"IN-RANGE PROB {calibrated:.3f}<{cfg.min_in_range_probability:.2f}"
            elif (cfg.use_deep_mc and cfg.min_worst_case_edge > -1.0
                  and worst_p - decision.implied_probability < cfg.min_worst_case_edge):
                decision.accept, decision.reason = False, (
                    f"WORST-CASE MODEL EDGE {worst_p - decision.implied_probability:+.3f}")

        row = {
            "trade_id": str(uuid.uuid4()), "symbol": symbol, "entry_price": entry_spot,
            "duration_minutes": duration,
            "lower_barrier": entry_spot + lower_offset, "upper_barrier": entry_spot + upper_offset,
            "stake": stake, "proposal_id": proposal_id, "payout": payout,
            "payout_multiplier": decision.payout_multiplier,
            "raw_probability": mc.probability, "calibrated_probability": calibrated,
            "implied_probability": decision.implied_probability,
            "edge": decision.edge, "expected_value": decision.expected_value,
            "regime": regime_name, "regime_confidence": regime.confidence,
            "volatility": current_vol, "model_disagreement": mc.model_disagreement,
            "mc_path_count": mc.path_count, "decision_score": decision.expected_value,
            "model_version": MODEL_VERSION,
            "worst_case_probability": worst_p,
            "vol_percentile": scan.vol_percentile, "adx": scan.adx, "calm_score": scan.calm_score,
            "mc_resolution": deep.resolution if deep is not None else "candles-legacy",
            **mr.as_row(),
        }

        logger.debug(
            f"{symbol} | dur={duration}m | off=[{lower_offset:+.2f},{upper_offset:+.2f}] "
            f"({ch.source} x{ch.scale:g}) | regime={regime_name}({regime.confidence:.2f}) | vol={current_vol:.5f} | "
            f"raw_p={mc.probability:.3f} worst_p={worst_p:.3f} cal_p={calibrated:.3f} implied_p={decision.implied_probability:.3f} "
            f"edge={decision.edge:+.3f} payout_x={decision.payout_multiplier:.3f} ev={decision.expected_value:+.4f} "
            f"stake={stake:.2f} -> {decision.reason}"
        )

        if decision.accept:
            if best_decision is None or _score(decision) > _score(best_decision):
                best_decision, best_row = decision, row
        else:
            rejections.append({**row, "rejection_reason": decision.reason})

    if best_decision is not None and best_row is not None:
        r = best_row
        logger.info(
            f"{symbol} ALL SIGNALS AGREE: calm={scan.calm_score:.2f} vol_pctl={scan.vol_percentile:.2f} "
            f"adx={scan.adx if scan.adx is not None else float('nan'):.1f} "
            f"drift_z={deep.info.get('mu_hat_z', 0.0) if deep is not None else 0.0:+.2f} "
            f"regime={regime_name}({regime.confidence:.2f}) | {mr.summary()}")
        logger.info(
            f"{symbol} ACCEPTED off=[{r['lower_barrier'] - r['entry_price']:+.2f},{r['upper_barrier'] - r['entry_price']:+.2f}] "
            f"raw_p={r['raw_probability']:.3f} worst_p={r['worst_case_probability']:.3f} "
            f"cal_p={r['calibrated_probability']:.3f} implied_p={r['implied_probability']:.3f} "
            f"edge={r['edge']:+.3f} payout_x={r['payout_multiplier']:.3f}")
        return ScanOutcome(symbol, True, best_row, rejections, scan)
    if rejections:
        # One line per check instead of one per width: the closest call, and
        # how many widths failed for which reason. Full detail at LOG_LEVEL=DEBUG.
        b = max(rejections, key=lambda x: x["edge"] if x.get("edge") is not None else -9)
        counts: dict = {}
        for x in rejections:
            counts[x["rejection_reason"]] = counts.get(x["rejection_reason"], 0) + 1
        logger.info(
            f"{symbol} NO TRADE ({len(rejections)} widths: "
            + ", ".join(f"{v}x {k}" for k, v in counts.items())
            + f") | best: off=[{b['lower_barrier'] - b['entry_price']:+.2f},{b['upper_barrier'] - b['entry_price']:+.2f}] "
            f"raw_p={b['raw_probability']:.3f} worst_p={b['worst_case_probability']:.3f} "
            f"cal_p={b['calibrated_probability']:.3f} implied_p={b['implied_probability']:.3f} "
            f"edge={b['edge']:+.3f} -> {b['rejection_reason']}")
    return ScanOutcome(symbol, False, None, rejections, scan)
