"""
Production entrypoint. `python run.py`

Quantum Ends -- Python port of the "QUANTUM ENDS-IN-OUT" Deriv Bot, built on
the ER bot's infrastructure (Deriv client, journal, settlement, restart
safety). Unlike ER, which scans on a timer, this bot is SIGNAL-DRIVEN: every
tick is buffered, and whenever no contract is open the bot checks the market
every ENTRY_CHECK_SECONDS (app/strategy/engine.py): market strength /
volatility scan, regime gate, deep tick-level Monte Carlo of where the exit
tick will land, and live-priced edge gates. There is no directional trigger
(the old EMA cross / tick / candle-colour rules are gone): an Ends Between
(EXPIRYRANGE) contract only cares whether price finishes inside the
barriers, so entry is decided by that alone.

Startup: connect DB -> connect Deriv -> prime candles + tick EMA state ->
subscribe ticks -> reattach contracts still open from before a restart ->
run. Every step logs clearly; an ordinary Railway restart needs no manual
intervention.
"""
from __future__ import annotations

import asyncio
import json
import signal
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import numpy as np

from app.config import load_config
from app.data.storage import Storage
from app.deriv.client import BuyAmbiguousError, DerivClient
from app.models.calibration import CalibrationTracker
from app.monitoring.logging_utils import setup_logging
from app.state_machine import State, StateMachine
from app.features.market_scan import scan_market
from app.strategy.directional import rise_fall_won, trend_call
from app.strategy.engine import MODEL_VERSION, evaluate_entry, scan_thresholds
from app.strategy.risk import exposure_allows, session_status, utc_day_start
from app.strategy.staking import build_staking_engine

CANDLE_HISTORY_COUNT = 300
SESSION_CACHE_SECONDS = 3.0
SHADOW_RESOLVE_INTERVAL_SECONDS = 10
SHADOW_RESOLVE_GRACE_SECONDS = 3      # let the expiry tick land before asking for it
STATS_LOG_INTERVAL_SECONDS = 15 * 60
LIVE_WATCHDOG_INTERVAL_SECONDS = 20
LIVE_WATCHDOG_GRACE_SECONDS = 20     # let the stream settle it first
HEALTH_STALE_AFTER_SECONDS = 120
WAITING_LOG_INTERVAL_SECONDS = 60     # how often "why we're not trading" is logged


class Bot:
    def __init__(self):
        self.cfg = load_config()
        self.logger = setup_logging(self.cfg.log_level)
        self.sm = StateMachine(self.logger)
        self.storage = Storage(self.cfg.database_url, self.cfg.sqlite_path, self.logger, schema=self.cfg.db_schema)
        # deep-MC probabilities get their own calibration buckets; the old
        # 2-step model keeps the unprefixed ones it learned before v2
        self.calibration = CalibrationTracker(
            self.storage, namespace=MODEL_VERSION if self.cfg.use_deep_mc else "")
        self.tick_spacing: dict[str, float] = {}
        self.staking = build_staking_engine(self.cfg.staking)
        self.client: DerivClient | None = None
        self.closes_by_symbol: dict[str, deque] = {}
        self.candles_by_symbol: dict[str, list] = {}
        self.last_price: dict[str, float] = {}
        self._next_check: dict[str, float] = {}      # symbol -> earliest next entry check
        self._waiting_logged: dict[str, float] = {}
        self._cooldown_until = 0.0                    # no new entry before this (after a trade)
        # recent tick quotes per symbol: market scan + deep Monte Carlo input
        self.ticks_by_symbol: dict[str, deque] = {}
        self.last_scan: dict[str, dict] = {}
        self._evaluating: set[str] = set()
        self._session_cache: tuple | None = None   # (fetched_at, pnl)
        self._session_state_logged = "OK"
        # trade_id -> symbol for every position occupying a slot. Shadow
        # trades occupy slots too, until resolved, so shadow mode behaves like
        # live (one contract at a time) and its record predicts live results.
        self.open_positions: dict[str, str] = {}
        self._background: set[asyncio.Task] = set()
        self._stop = asyncio.Event()
        self.started_at = time.time()

    # ------------------------------------------------------------- helpers
    def _spawn(self, coro, name: str) -> asyncio.Task:
        task = asyncio.create_task(coro, name=name)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    def _open_count(self, symbol: str | None = None) -> int:
        if symbol is None:
            return len(self.open_positions)
        return sum(1 for s in self.open_positions.values() if s == symbol)

    # ------------------------------------------------------------- startup
    async def start(self):
        self.sm.transition(State.INITIALIZING)
        if not self.cfg.ends_between_enabled:
            # [DQE] directional-only: no Ends Between symbols, no Ends Between checks
            self.cfg.symbols = []
        problems = self.cfg.validate()
        for p in problems:
            self.logger.error(f"CONFIG PROBLEM: {p}")
        if self.cfg.is_live() and problems:
            self.logger.error("Refusing to start in LIVE mode with unresolved config problems. Falling back to DEMO behaviour (shadow-only).")
            self.cfg.shadow_mode = True

        self.logger.info(f"ACCOUNT MODE: {self.cfg.account_mode}  |  SHADOW MODE: {self.cfg.shadow_mode}")
        if not self.cfg.ends_between_enabled:
            self.logger.info("DQE: directional-only build -- no Ends Between trades (ENDS_BETWEEN_ENABLED=false). "
                             "QE's market conditions decide WHEN; the 60-min trend decides RISE or FALL.")
            if self.cfg.directional_mode == "off" or not self.cfg.directional_standalone_symbols:
                self.logger.warning("DQE: DIRECTIONAL_MODE is off or DIRECTIONAL_STANDALONE_SYMBOLS is empty -- "
                                    "this bot will not trade anything")
        self.logger.info(
            f"STRATEGY: {self.cfg.symbols} | {self.cfg.duration_minutes}m Ends Between (no directional trigger, "
            f"entry check every {self.cfg.entry_check_seconds:g}s) | barriers={self.cfg.barrier_mode} scales={self.cfg.barrier_scales} | "
            f"regime_gate={self.cfg.use_regime_gate} edge_gate={self.cfg.use_edge_gate}"
        )
        self.logger.info(
            f"MARKET SCAN: {'on' if self.cfg.use_market_scan else 'off'} | vol_pctl<={self.cfg.max_vol_percentile} "
            f"vol_ratio<={self.cfg.max_vol_ratio} adx<={self.cfg.max_adx} |trend_z|<={self.cfg.max_trend_z} "
            f"windows={self.cfg.scan_short_ticks}/{self.cfg.scan_long_ticks} ticks | "
            f"DEEP MC: {'on' if self.cfg.use_deep_mc else 'off'} paths/model={self.cfg.deep_mc_paths} "
            f"min_in_range_p={self.cfg.min_in_range_probability} worst_case_edge>={self.cfg.min_worst_case_edge}"
        )
        self.logger.info(
            f"TRADE MODE: {self.cfg.trade_mode} | min_edge={self.cfg.min_edge:+.3f} min_ev={self.cfg.min_ev:+.3f} "
            f"min_in_range_p={self.cfg.min_in_range_probability:.2f} worst_case_edge>={self.cfg.min_worst_case_edge:+.2f} "
            f"selection={self.cfg.barrier_selection}"
            + (f" | needs calm>={self.cfg.min_calm_score:.2f} |drift_z|<={self.cfg.max_drift_z:.2f}, "
               f"rest {self.cfg.trade_cooldown_seconds:g}s after each trade" if self.cfg.trade_mode == "confluence" else "")
        )
        if hasattr(self.staking, "ladder"):
            self.logger.info(f"STAKE LADDER (after 0,1,2.. losses): {self.staking.ladder()} "
                             f"| target={self.cfg.target_profit} stop_loss={self.cfg.stop_loss} halt={self.cfg.session_halt}")

        self.storage.init_schema()
        retired = self.storage.retire_legacy_shadow_rows()
        if retired:
            self.logger.info(f"Marked {retired} pre-upgrade shadow rows as UNRESOLVED (no expiry recorded, cannot be settled)")
        self.sm.transition(State.SYNCING_DATA)

        self.sm.transition(State.CONNECTING)
        self.client = DerivClient(
            endpoint=self.cfg.deriv_endpoint,
            app_id=self.cfg.deriv_app_id,
            api_token=self.cfg.deriv_api_token,
            logger=self.logger,
            on_reconnect=self._on_reconnect,
        )
        await self.client.connect()

        self.sm.transition(State.WARMING_UP)
        await self._prime_candles()
        await self._prime_ticks()
        await self._restore_open_positions()

        self._spawn(self._shadow_resolver_loop(), "shadow-resolver")
        self._spawn(self._live_settlement_watchdog(), "live-settlement-watchdog")
        self._spawn(self._stats_loop(), "stats-logger")
        if self.cfg.directional_mode != "off" and self.cfg.directional_standalone_symbols:
            self._spawn(self._standalone_loop(), "directional-standalone")
            self.logger.info(f"DIRECTIONAL STANDALONE: {self.cfg.directional_mode} on "
                             f"{self.cfg.directional_standalone_symbols} -- Rise/Fall only (no Ends Between), checked "
                             f"each minute with QE's own conditions (market scan, regime, calm score, drift) + "
                             f"60-min trend |z| >= {self.cfg.directional_min_z:g}, "
                             f"{self.cfg.directional_duration_minutes}m holds, one at a time per index"
                             + ("" if not self.cfg.ends_between_enabled else
                                (f", stake {self.cfg.directional_stake}" if self.cfg.directional_mode == "live" else ""))
                             + (f" | stakes follow the ladder {self.staking.ladder()}"
                                if not self.cfg.ends_between_enabled and hasattr(self.staking, "ladder") else ""))
        if self.cfg.directional_mode != "off":
            self._spawn(self._directional_loop(), "directional-resolver")
            self.logger.info(f"DIRECTIONAL COMPANION: {self.cfg.directional_mode} on {self.cfg.directional_symbols} "
                             f"-- with each Ends Between trade there, a Rise/Fall following the 60-min trend "
                             f"(price above its 60-min average -> RISE, below -> FALL), same duration"
                             + (f", stake {self.cfg.directional_stake}" if self.cfg.directional_mode == "live"
                                else ", scored at expiry, no money"))

        self.sm.transition(State.READY)
        self.logger.info("BOT READY -- checking for calm, range-bound conditions")

    def _feed_symbols(self) -> list:
        """QE's symbols plus standalone-directional ones (fed, never Ends Between)."""
        extra = [s for s in self.cfg.directional_standalone_symbols if s not in self.cfg.symbols] \
            if self.cfg.directional_mode != "off" else []
        return list(self.cfg.symbols) + extra

    async def _prime_candles(self):
        for symbol in self._feed_symbols():
            await self._refresh_candles(symbol)
            self.logger.info(f"{symbol}: primed with {len(self.closes_by_symbol.get(symbol, ()))} candles")

    async def _prime_ticks(self):
        """Fill each symbol's tick buffer from history (the scan and the deep
        Monte Carlo need it), then subscribe to live ticks."""
        for symbol in self._feed_symbols():
            try:
                history = await self.client.get_tick_history(symbol, self.cfg.tick_buffer)
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(f"{symbol}: tick history failed ({exc!r}) -- will warm up from live ticks")
                history = []
            buf = self.ticks_by_symbol.setdefault(symbol, deque(maxlen=self.cfg.tick_buffer))
            buf.extend(float(p) for p in history)
            spacing = None
            if hasattr(self.client, "get_tick_spacing"):
                try:
                    spacing = await self.client.get_tick_spacing(symbol)
                except Exception as exc:  # noqa: BLE001
                    self.logger.warning(f"{symbol}: could not measure tick spacing ({exc!r})")
            if spacing:
                self.tick_spacing[symbol] = spacing
            steps = max(1, round(self.cfg.duration_minutes * 60 / (self.cfg.tick_seconds or spacing
                                                                     or (1.0 if symbol.upper().startswith("1HZ") else 2.0))))
            self.logger.info(f"{symbol}: tick spacing {spacing if spacing else 'unmeasured'}s "
                             f"-> {steps} Monte Carlo steps per {self.cfg.duration_minutes}m contract")
            if history:
                self.last_price[symbol] = float(history[-1])
            await self.client.subscribe_ticks(symbol, lambda msg, s=symbol: self._on_tick(s, msg))
            self.logger.info(f"{symbol}: tick stream subscribed ({len(buf)} ticks buffered)")

    async def _refresh_candles(self, symbol: str) -> None:
        """Fresh fetch of candle history (OHLC). Deliberately NOT built on the
        candle subscription: that stream pushes an update on every tick of the
        still-forming candle, which corrupts a close series."""
        try:
            candles = await self.client.get_candle_history(
                symbol, self.cfg.candle_granularity_seconds, CANDLE_HISTORY_COUNT)
        except Exception as exc:  # noqa: BLE001
            self.logger.warning(f"{symbol}: candle refresh failed (non-fatal, using previous history): {exc!r}")
            return
        if not candles:
            return
        self.candles_by_symbol[symbol] = candles
        buf = self.closes_by_symbol.setdefault(symbol, deque(maxlen=CANDLE_HISTORY_COUNT))
        buf.clear()
        for c in candles:
            buf.append(float(c["close"]))

    async def _restore_open_positions(self):
        """Previously, open-contract tracking lived only in memory: after a
        restart, contracts bought before it were never settled in the DB,
        never fed calibration, didn't count toward concurrency limits, and
        were invisible to the consecutive-loss logic. Reattach them."""
        for t in self.storage.open_trades(shadow=True):
            if t.get("expires_at"):
                self.open_positions[t["trade_id"]] = t["symbol"]
        live = [t for t in self.storage.open_trades(shadow=False) if t.get("contract_id")]
        for t in live:
            self.open_positions[t["trade_id"]] = t["symbol"]
            await self._track_contract(t["trade_id"], t["symbol"], t.get("raw_probability"), t["contract_id"])
        if self.open_positions:
            self.logger.info(f"Restored {len(self.open_positions)} open position(s) from the journal "
                             f"({len(live)} live contract(s) re-subscribed)")

    async def _on_reconnect(self):
        self.logger.info("Reconnect handler: subscriptions re-established, resuming normal operation")

    # --------------------------------------------------------------- loop
    async def run_forever(self):
        """Housekeeping only: entry checks are tick-driven (see _on_tick)."""
        while not self._stop.is_set():
            self.sm.reassess_cautions()
            self._refresh_market_view()
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.cfg.scan_interval_seconds)
            except asyncio.TimeoutError:
                pass

    def _refresh_market_view(self) -> None:
        """Cheap scan of every symbol for /stats (no Monte Carlo, no proposals).
        Gating itself is re-done fresh on each entry check."""
        th = scan_thresholds(self.cfg)
        for symbol in self.cfg.symbols:
            try:
                sc = scan_market(list(self.ticks_by_symbol.get(symbol, ())),
                                 self.candles_by_symbol.get(symbol, []), th)
                self.last_scan[symbol] = {"at": int(time.time()), **sc.as_dict()}
            except Exception as exc:  # noqa: BLE001
                self.logger.debug(f"{symbol}: market view refresh failed: {exc!r}")

    def _on_tick(self, symbol: str, msg: dict) -> None:
        """Called by the Deriv client for every tick (inside the event loop,
        so it must stay cheap -- all real work is spawned as a task)."""
        quote = (msg.get("tick") or {}).get("quote")
        if quote is None or self._stop.is_set():
            return
        try:
            price = float(quote)
        except (TypeError, ValueError):
            return
        buf = self.ticks_by_symbol.get(symbol)
        if buf is None:
            buf = self.ticks_by_symbol.setdefault(symbol, deque(maxlen=self.cfg.tick_buffer))
        buf.append(price)
        self.last_price[symbol] = price
        if symbol not in self.cfg.symbols:
            return          # a standalone-directional feed: never an Ends Between check
        if symbol in self._evaluating:
            return
        if (self._open_count(symbol) >= self.cfg.max_concurrent_per_symbol
                or self._open_count() >= self.cfg.max_concurrent_contracts):
            return  # a contract is running; wait for its result like the XML
        now = time.time()
        if now < self._cooldown_until:
            return  # resting after the last trade (TRADE_COOLDOWN_SECONDS)
        if now < self._next_check.get(symbol, 0.0):
            return
        self._next_check[symbol] = now + self.cfg.entry_check_seconds
        self._spawn(self._handle_entry(symbol), f"entry-{symbol}")

    def _session(self) -> tuple[str, float]:
        """(status, pnl): the XML's Target Profit / Stop Loss check, over the
        current UTC day, read from the journal (restart-safe, cached briefly)."""
        now = time.time()
        if self._session_cache is None or now - self._session_cache[0] > SESSION_CACHE_SECONDS:
            if self.cfg.ends_between_enabled:
                pnl = self.storage.pnl_since(utc_day_start(), shadow=self.cfg.shadow_mode)
            else:   # [DQE] the day's directional P&L drives TARGET_PROFIT / STOP_LOSS
                pnl = self.storage.directional_pnl_since(utc_day_start(), self.cfg.directional_mode)
            self._session_cache = (now, pnl)
        pnl = self._session_cache[1]
        status = session_status(pnl, self.cfg.target_profit, self.cfg.stop_loss) if self.cfg.session_halt else "OK"
        if status != self._session_state_logged:
            if status == "TARGET":
                self.logger.warning(f"SESSION TARGET REACHED: day P&L {pnl:+.2f} >= {self.cfg.target_profit} -- trading paused until 00:00 UTC")
            elif status == "STOP":
                self.logger.warning(f"SESSION STOP-LOSS HIT: day P&L {pnl:+.2f} <= -{abs(self.cfg.stop_loss)} -- trading paused until 00:00 UTC")
            else:
                self.logger.info(f"Session limits clear again (day P&L {pnl:+.2f}) -- trading resumed")
            self._session_state_logged = status
        return status, pnl

    async def _handle_entry(self, symbol: str) -> None:
        if symbol in self._evaluating:
            return
        self._evaluating.add(symbol)
        try:
            await self._process_entry(symbol)
        except Exception as exc:  # noqa: BLE001
            self.logger.error(f"{symbol}: entry check failed (non-fatal): {exc!r}")
            self.sm.enter_caution(symbol, f"entry error: {exc!r}", self.cfg.caution_cooldown_seconds)
        finally:
            self._evaluating.discard(symbol)
            if self._open_count() == 0 and self.sm.state not in (State.READY, State.CAUTION):
                self.sm.transition(State.READY)

    def _log_waiting(self, symbol: str, reason: str) -> None:
        """Scan/regime rejections happen every few seconds while the market is
        busy; log them at most once a minute so the log stays readable."""
        now = time.time()
        if now - self._waiting_logged.get(symbol, 0.0) >= WAITING_LOG_INTERVAL_SECONDS:
            self._waiting_logged[symbol] = now
            self.logger.info(f"{symbol} WAITING: {reason}")

    async def _process_entry(self, symbol: str) -> None:
        if self.sm.is_symbol_cautioned(symbol):
            return  # cooling down after an error; clears automatically
        if self._open_count(symbol) >= self.cfg.max_concurrent_per_symbol:
            return
        if self._open_count() >= self.cfg.max_concurrent_contracts:
            return
        status, pnl = self._session()
        if status != "OK":
            return

        # Candles (ADX, range volatility, regime) only change when a minute
        # closes, so they are re-fetched once per new candle, not per check.
        g = self.cfg.candle_granularity_seconds
        candles = self.candles_by_symbol.get(symbol) or []
        if not candles or int(candles[-1].get("epoch", 0)) < int(time.time() // g) * g:
            await self._refresh_candles(symbol)

        closes = np.array(self.closes_by_symbol.get(symbol, ()), dtype=float)
        current_price = self.last_price.get(symbol)
        if len(closes) == 0 or current_price is None:
            return

        shadow = self.cfg.shadow_mode
        # one bot, one ladder: the XML has a single global Loss Count
        consecutive_losses = self.storage.consecutive_losses(None, shadow=shadow)

        self.sm.transition(State.SIMULATING, symbol)
        try:
            outcome = await evaluate_entry(
                symbol=symbol, closes=closes, current_price=current_price,
                client=self.client, calibration=self.calibration, staking=self.staking, cfg=self.cfg,
                logger=self.logger, consecutive_losses=consecutive_losses,
                stake_multiplier=self.sm.stake_multiplier(),
                extra_edge_requirement=self.sm.extra_edge_requirement(),
                candles=self.candles_by_symbol.get(symbol),
                ticks=np.array(self.ticks_by_symbol.get(symbol, ()), dtype=float),
                tick_seconds=self.tick_spacing.get(symbol),
            )
        except Exception as exc:  # noqa: BLE001
            self.logger.error(f"{symbol}: decision cycle failed (non-fatal): {exc!r}")
            self.sm.enter_caution(symbol, f"decision error: {exc!r}", self.cfg.caution_cooldown_seconds)
            self.sm.transition(State.READY)
            return

        if outcome.scan is not None:
            self.last_scan[symbol] = {"at": int(time.time()), **outcome.scan.as_dict()}
        # Only candidates that reached a live quote are journaled, and only the
        # closest call of each check (the one with the best edge) -- journaling
        # every width every check wrote ~70k rows a day for two symbols.
        # Scan/regime rejections are logged (rate-limited) instead.
        quoted = [r for r in outcome.rejections if r.get("payout") is not None]
        best_quoted = sorted(quoted, key=lambda r: r["edge"] if r.get("edge") is not None else -9)[-1:]
        for rej in best_quoted:
            self.storage.record_rejection({
                k: rej.get(k) for k in (
                    "symbol", "duration_minutes", "lower_barrier", "upper_barrier", "raw_probability",
                    "calibrated_probability", "payout", "implied_probability", "edge", "expected_value",
                    "regime", "rejection_reason", "calm_score", "mr_verdict", "mr_score")
            })
        if outcome.rejections and not quoted:
            self._log_waiting(symbol, outcome.rejections[0]["rejection_reason"])

        if not outcome.traded or outcome.trade_row is None:
            if quoted:
                # proposals were spent and nothing passed: give the market time to change
                self._next_check[symbol] = time.time() + self.cfg.quote_cooldown_seconds
            self.sm.transition(State.READY)
            return

        row = outcome.trade_row

        # MAX_DAILY_EXPOSURE existed in config but was never enforced.
        # Resets at 00:00 UTC -- temporary by design, like every other
        # restriction in this bot. Applied in shadow too, so shadow mirrors live.
        staked_today = self.storage.stake_since(utc_day_start(), shadow=shadow)
        if not exposure_allows(staked_today, row["stake"], self.cfg.max_daily_exposure):
            self.logger.warning(
                f"{symbol}: DAILY EXPOSURE CAP -- {staked_today:.2f} staked today + {row['stake']:.2f} "
                f"would exceed {self.cfg.max_daily_exposure:.2f}; skipping until 00:00 UTC"
            )
            return

        now = time.time()
        row = {**row, "opened_at": now, "expires_at": now + row["duration_minutes"] * 60}

        # SHADOW_MODE alone controls execution vs logging-only. ACCOUNT_MODE
        # (DEMO/LIVE) only controls which Deriv account the token authorizes.
        if shadow:
            self.storage.record_trade({**row, "shadow": 1, "contract_id": None, "balance_before": None})
            self.open_positions[row["trade_id"]] = symbol
            self.logger.info(f"{symbol} SHADOW TRADE (not executed): ev={row['expected_value']:+.4f} "
                             f"stake={row['stake']} resolves in {row['duration_minutes']}m")
            self._spawn(self._open_directional(symbol, row), f"directional-{symbol}")
            return

        self.sm.transition(State.EXECUTING, symbol)
        # No balance() round-trip before buying any more: every extra request
        # here ages the proposal we're about to buy. Deriv's buy response
        # carries balance_after, from which balance_before follows.
        buy_started = time.time()
        try:
            buy_resp = await self.client.buy_contract(row["proposal_id"], row["stake"])
        except BuyAmbiguousError as exc:
            self.logger.error(f"{symbol}: {exc} -- reconciling against portfolio")
            buy_resp = await self._reconcile_ambiguous_buy(symbol, since=buy_started - 5,
                                                         stake=row["stake"], payout=row["payout"])
            if buy_resp is None:
                self.sm.enter_caution(symbol, "ambiguous buy, no contract found", self.cfg.caution_cooldown_seconds)
                return
        except Exception as exc:  # noqa: BLE001
            self.logger.error(f"{symbol}: buy failed (non-fatal): {exc!r}")
            self.sm.enter_caution(symbol, f"buy error: {exc!r}", self.cfg.caution_cooldown_seconds)
            return

        contract_id = str(buy_resp.get("contract_id"))
        buy_price = _float_or_none(buy_resp.get("buy_price"))
        balance_after = _float_or_none(buy_resp.get("balance_after"))
        balance_before = balance_after + buy_price if (balance_after is not None and buy_price is not None) else None
        if buy_price is not None:
            row["stake"] = buy_price

        self.storage.record_trade({**row, "shadow": 0, "contract_id": contract_id, "balance_before": balance_before})
        self.open_positions[row["trade_id"]] = symbol
        self.sm.transition(State.POSITION_OPEN, symbol)
        self.logger.info(f"{symbol} TRADE EXECUTED: contract_id={contract_id} stake={row['stake']} ev={row['expected_value']:+.4f}")
        self._spawn(self._open_directional(symbol, row), f"directional-{symbol}")
        await self._track_contract(row["trade_id"], symbol, row["raw_probability"], contract_id)

    # --------------------------------------------------------- settlement
    def _apply_contract_update(self, trade_id, symbol, raw_probability, poc, key=None) -> bool:
        """Settles a trade from a proposal_open_contract payload if it is sold.
        Shared by the live stream callback and the settlement watchdog;
        _settle is idempotent so a duplicate is harmless."""
        if not poc or not poc.get("is_sold"):
            return False
        profit = float(poc.get("profit", 0.0) or 0.0)
        status = str(poc.get("status") or "").lower()
        won = status == "won" if status in ("won", "lost") else profit > 0
        self._settle(trade_id, symbol, raw_probability, won, profit,
                     exit_spot=_float_or_none(poc.get("exit_tick") or poc.get("exit_spot")),
                     source="live")
        if key:
            self._spawn(self.client.forget_subscription(key), f"forget-{key}")
        return True

    async def _track_contract(self, trade_id: str, symbol: str, raw_probability, contract_id: str):
        key = f"contract:{contract_id}"

        def _on_update(msg):
            self._apply_contract_update(trade_id, symbol, raw_probability,
                                        msg.get("proposal_open_contract") or {}, key)

        try:
            await self.client.subscribe_contract(contract_id, _on_update)
        except Exception as exc:  # noqa: BLE001
            self.logger.error(f"{symbol}: contract subscription failed for {contract_id} (non-fatal, "
                              f"the settlement watchdog will pick it up): {exc!r}")

    async def _live_settlement_watchdog(self):
        """Safety net for live trades whose settlement never arrived on the
        stream (e.g. the socket dropped at the moment of expiry). Any live
        trade past expiry is queried once per pass and settled if sold.
        Without this a missed settlement leaves the position slot occupied
        forever and the bot stops trading."""
        warned: dict[str, float] = {}
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=LIVE_WATCHDOG_INTERVAL_SECONDS)
                return
            except asyncio.TimeoutError:
                pass
            try:
                now = time.time()
                for t in self.storage.open_trades(shadow=False):
                    cid, exp = t.get("contract_id"), t.get("expires_at")
                    if not cid or not exp or now < float(exp) + LIVE_WATCHDOG_GRACE_SECONDS:
                        continue
                    try:
                        poc = await self.client.get_contract(cid)
                    except Exception as exc:  # noqa: BLE001
                        if now - warned.get(cid, 0) > 300:
                            warned[cid] = now
                            self.logger.warning(f"watchdog: could not query contract {cid}: {exc!r}")
                        continue
                    if self._apply_contract_update(t["trade_id"], t["symbol"], t.get("raw_probability"),
                                                   poc, f"contract:{cid}"):
                        self.logger.warning(f"{t['symbol']} watchdog settled contract {cid} that the stream missed")
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(f"settlement watchdog pass failed (non-fatal): {exc!r}")

    def _settle(self, trade_id, symbol, raw_probability, won: bool, profit: float, *, exit_spot=None, source=""):
        """Single settlement path for live and shadow. The DB update is
        conditional on the trade still being OPEN, so a duplicate is_sold
        message (initial snapshot + stream, or a resubscribe after reconnect)
        cannot double-count an outcome into calibration."""
        result = "WIN" if won else "LOSS"
        first_time = self.storage.settle_trade(trade_id, result, profit, exit_spot=exit_spot)
        self.open_positions.pop(trade_id, None)
        self._session_cache = None  # P&L changed -- re-read on next check
        if not self.open_positions and self.sm.state != State.READY:
            self.sm.transition(State.READY)
        if not first_time:
            return
        if self.cfg.trade_cooldown_seconds > 0:
            self._cooldown_until = time.time() + self.cfg.trade_cooldown_seconds
            self.logger.info(f"Resting {self.cfg.trade_cooldown_seconds:g}s before the next entry")
        if raw_probability is not None:
            self.calibration.record_outcome(float(raw_probability), won)
        self.logger.info(f"{symbol} SETTLED ({source}): {result} pnl={profit:+.4f}"
                         + (f" exit={exit_spot}" if exit_spot is not None else ""))

    async def _reconcile_ambiguous_buy(self, symbol: str, since: float,
                                       stake: float | None = None, payout: float | None = None) -> dict | None:
        """A timed-out buy may still have gone through. Never retry (that can
        open a second contract); look for it in the portfolio instead.

        When stake/payout are given, a contract must also match them (to the
        cent / within 1%). That stops this bot adopting a contract opened at
        the same moment by ANOTHER bot sharing the same Deriv account."""
        known = {t.get("contract_id") for t in self.storage.open_trades(shadow=False)}
        for attempt in range(3):
            try:
                contracts = await self.client.portfolio()
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(f"{symbol}: portfolio check failed ({exc!r}), attempt {attempt + 1}/3")
                await asyncio.sleep(2)
                continue
            for c in contracts:
                cid = str(c.get("contract_id"))
                sym = c.get("symbol") or c.get("underlying_symbol")
                if (cid not in known and sym == symbol
                        and str(c.get("contract_type", "")).upper() == "EXPIRYRANGE"
                        and float(c.get("purchase_time") or 0) >= since
                        and _matches_order(c, stake, payout)):
                    self.logger.warning(f"{symbol}: ambiguous buy DID go through -> contract {cid}")
                    return {"contract_id": cid, "buy_price": c.get("buy_price")}
            return None
        return None

    async def _shadow_resolver_loop(self):
        """Shadow trades used to be logged and then left OPEN forever, so
        shadow mode -- the recommended way to validate the model -- never
        actually produced a win rate or P&L to validate against. This settles
        each one against the real tick at expiry, the same way Deriv decides
        an Ends Between contract: exit spot strictly inside the barriers."""
        while not self._stop.is_set():
            try:
                now = time.time()
                for t in self.storage.open_trades(shadow=True):
                    expires_at = t.get("expires_at")
                    if not expires_at or now < expires_at + SHADOW_RESOLVE_GRACE_SECONDS:
                        continue
                    spot = await self.client.get_spot_at(t["symbol"], int(expires_at))
                    if spot is None:
                        continue  # retry next pass
                    exit_price, _ = spot
                    won = float(t["lower_barrier"]) < exit_price < float(t["upper_barrier"])
                    stake = float(t["stake"] or 0)
                    profit = (float(t["payout"] or 0) - stake) if won else -stake
                    self._settle(t["trade_id"], t["symbol"], t.get("raw_probability"), won, profit,
                                 exit_spot=exit_price, source="shadow")
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(f"shadow resolver pass failed (non-fatal): {exc!r}")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=SHADOW_RESOLVE_INTERVAL_SECONDS)
            except asyncio.TimeoutError:
                pass

    # ------------------------------------------------ directional companion
    async def _open_directional(self, symbol: str, qe_row: dict) -> None:
        """Companion: a Rise/Fall view alongside the Ends Between trade just
        opened. Never blocks or changes QE's own trade; failures are non-fatal."""
        c = self.cfg
        if c.directional_mode == "off" or symbol not in c.directional_symbols:
            return
        try:
            call = trend_call(self.candles_by_symbol.get(symbol) or [], time.time(),
                              c.candle_granularity_seconds, c.directional_min_z)
            if call.side is None:
                self.logger.info(f"{symbol} DIRECTIONAL skipped: {call.reason}")
                return
            await self._place_directional(symbol, call, int(qe_row["duration_minutes"]),
                                          qe_row.get("trade_id"), "companion",
                                          "alongside the Ends Between trade")
        except Exception as exc:  # noqa: BLE001
            self.logger.warning(f"{symbol} DIRECTIONAL companion failed (non-fatal, QE trade unaffected): {exc!r}")

    async def _place_directional(self, symbol: str, call, d: int, qe_trade_id, trigger: str, note: str) -> None:
        """Quote (always, so the payout is real) and, in live mode, buy one
        Rise/Fall; record it in the `directional` table either way."""
        c = self.cfg
        streak = None
        if c.ends_between_enabled:
            # companion next to QE's Ends Between trades: fixed stake, never QE's ladder
            stake = round(max(c.directional_stake, c.staking.minimum_stake), 2)
        else:
            # [DQE] QE's staking engine (FIRST_STAKE, MARTINGALE_FACTOR/LEVEL, STAKING_MAXIMUM_STAKE,
            # STAKING_MODE) on DQE's own losing streak: up after a loss, back to the first stake after a win
            streak = self.storage.directional_consecutive_losses(c.directional_mode)
            stake = round(max(self.staking.stake_for(consecutive_losses=streak), c.staking.minimum_stake), 2)
        if c.max_daily_exposure > 0:
            staked = self.storage.directional_stake_since(utc_day_start(), c.directional_mode)
            if staked + stake > c.max_daily_exposure:
                self.logger.warning(f"{symbol} DIRECTIONAL: daily exposure cap ({staked:.2f} staked today) -- skipped")
                return
        prop = await self.client.request_rise_fall_proposal(symbol, call.side, d, stake)
        payout = float(prop.get("payout") or 0.0)
        ask = float(prop.get("ask_price") or stake)
        mult = payout / ask if ask > 0 else None
        now = time.time()
        row = {"qe_trade_id": qe_trade_id, "trigger": trigger, "symbol": symbol, "side": call.side, "z": call.z,
               "duration_minutes": d, "mode": c.directional_mode, "stake": stake, "payout": payout or None,
               "payout_multiplier": mult, "opened_at": now, "expires_at": now + d * 60}
        if c.directional_mode == "live":
            if not prop.get("id"):
                self.logger.warning(f"{symbol} DIRECTIONAL: no quote ({prop!r}) -- skipped")
                return
            try:
                buy = await self.client.buy_contract(prop["id"], stake)
            except BuyAmbiguousError as exc:
                self.logger.error(f"{symbol} DIRECTIONAL buy outcome unknown ({exc}) -- recorded UNRESOLVED; "
                                  f"check the Deriv statement")
                self.storage.record_directional({**row, "result": "UNRESOLVED"})
                return
            row["contract_id"] = str(buy.get("contract_id"))
            row["opened_at"] = float(buy.get("start_time") or now)
            row["expires_at"] = row["opened_at"] + d * 60
        self.storage.record_directional(row)
        self.logger.info(f"{symbol} DIRECTIONAL ({trigger}, {c.directional_mode}) {call.side} {d}m {note}: "
                         f"{call.reason}" + (f" | payout {mult:.3f}x" if mult else "")
                         + f" | stake {stake}" + (f" (loss streak {streak})" if streak is not None else ""))

    async def _standalone_loop(self):
        """Standalone Rise/Fall on DIRECTIONAL_STANDALONE_SYMBOLS: once per
        completed minute per index, with nothing open there, QE's own market
        conditions are checked with QE's own code; when they pass and the
        60-min trend is clear (|z| >= DIRECTIONAL_MIN_Z), a Rise/Fall opens."""
        c = self.cfg
        done_minute: dict[str, int] = {}
        last_wait_log: dict[str, float] = {}
        while not self._stop.is_set():
            now = time.time()
            minute = int(now // 60)
            for symbol in c.directional_standalone_symbols:
                if done_minute.get(symbol) == minute or now - minute * 60 < 2:
                    continue                      # once per minute, after the candle has closed
                done_minute[symbol] = minute
                try:
                    if self.sm.is_symbol_cautioned(symbol) or self._session()[0] != "OK":
                        continue                  # QE's caution / session target & stop-loss apply too
                    if any(r["symbol"] == symbol and r.get("trigger") == "standalone"
                           for r in self.storage.open_directional()):
                        continue                  # one at a time per index
                    await self._refresh_candles(symbol)
                    closes = np.array(self.closes_by_symbol.get(symbol, ()), dtype=float)
                    price = self.last_price.get(symbol)
                    if len(closes) == 0 or price is None:
                        continue
                    ticks = np.array(self.ticks_by_symbol.get(symbol, ()), dtype=float)
                    outcome = await evaluate_entry(
                        symbol, closes, price, self.client, self.calibration, self.staking, c, self.logger,
                        candles=self.candles_by_symbol.get(symbol), ticks=ticks if len(ticks) else None,
                        tick_seconds=c.tick_seconds or self.tick_spacing.get(symbol), gates_only=True)
                    call = trend_call(self.candles_by_symbol.get(symbol) or [], time.time(),
                                      c.candle_granularity_seconds, c.directional_min_z)
                    if not outcome.traded or call.side is None:
                        if time.time() - last_wait_log.get(symbol, 0) >= 600:
                            last_wait_log[symbol] = time.time()
                            why = (outcome.rejections[0]["rejection_reason"] if outcome.rejections
                                   else ("warming up" if not outcome.traded else call.reason))
                            self.logger.info(f"{symbol} DIRECTIONAL WAITING: {why}")
                        continue
                    d = outcome.detail or {}
                    note = (f"(QE conditions met: calm {d.get('calm', 0):.2f}, regime {d.get('regime')}"
                            + (f", drift z {d['drift_z']:+.2f}" if d.get("drift_z") is not None else "") + ")")
                    await self._place_directional(symbol, call, c.directional_duration_minutes, None,
                                                  "standalone", note)
                except Exception as exc:  # noqa: BLE001
                    self.logger.warning(f"{symbol} DIRECTIONAL standalone check failed (non-fatal): {exc!r}")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=5)
            except asyncio.TimeoutError:
                pass

    async def _directional_loop(self):
        """Settles companion calls: shadow ones from the real ticks (entry = first
        tick after opening, exit = last tick at or before expiry, as Deriv
        settles Rise/Fall), live ones from Deriv's own contract result."""
        while not self._stop.is_set():
            try:
                now = time.time()
                for r in self.storage.open_directional():
                    exp = r.get("expires_at")
                    if not exp:
                        continue
                    if r["mode"] == "live":
                        if not r.get("contract_id") or now < exp + 20:
                            continue
                        poc = await self.client.get_contract(r["contract_id"])
                        if not poc.get("is_sold"):
                            continue
                        profit = float(poc.get("profit") or 0.0)
                        status = str(poc.get("status") or "").lower()
                        won = status == "won" if status in ("won", "lost") else profit > 0
                        entry = next((_float_or_none(poc.get(k)) for k in
                                      ("entry_spot", "entry_tick", "entry_spot_display_value", "entry_tick_display_value")
                                      if _float_or_none(poc.get(k)) is not None), None)
                        exit_ = next((_float_or_none(poc.get(k)) for k in
                                      ("exit_spot", "exit_tick", "exit_spot_display_value", "exit_tick_display_value",
                                       "sell_spot", "current_spot")
                                      if _float_or_none(poc.get(k)) is not None), None)
                        self._directional_settle(r, won, profit, entry, exit_)
                        continue
                    if now < exp + SHADOW_RESOLVE_GRACE_SECONDS:
                        continue
                    if now > exp + 6 * 3600:
                        self.storage.settle_directional(r["id"], "UNRESOLVED", None)
                        continue
                    entry = await self.client.get_tick_after(r["symbol"], float(r["opened_at"]))
                    exit_ = await self.client.get_spot_at(r["symbol"], int(exp))
                    if entry is None or exit_ is None:
                        continue
                    won = rise_fall_won(r["side"], entry[0], exit_[0])
                    stake, mult = float(r["stake"] or 0), float(r["payout_multiplier"] or 0)
                    profit = stake * (mult - 1) if won else -stake
                    self._directional_settle(r, won, profit, entry[0], exit_[0])
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(f"directional resolver pass failed (non-fatal): {exc!r}")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=SHADOW_RESOLVE_INTERVAL_SECONDS)
            except asyncio.TimeoutError:
                pass

    def _directional_settle(self, r: dict, won: bool, profit: float, entry, exit_) -> None:
        if not self.storage.settle_directional(r["id"], "WIN" if won else "LOSS", profit, entry, exit_):
            return
        self._session_cache = None
        rec = self.storage.directional_summary().get(
            f"{r['symbol']}|{r.get('trigger') or 'companion'}|{r['mode']}", {})
        self.logger.info(
            f"{r['symbol']} DIRECTIONAL SETTLED ({r['mode']}): {r['side']} {'WIN' if won else 'LOSS'} "
            f"pnl={profit:+.4f} entry={entry} exit={exit_} | record {rec.get('won', 0)}/{rec.get('settled', 0)}"
            f" = {rec.get('win_rate') if rec.get('win_rate') is not None else '-'} "
            f"(break-even {1 / float(r['payout_multiplier']):.3f} at this payout)" if r.get("payout_multiplier") else "")

    # -------------------------------------------------------------- stats
    def stats(self) -> dict:
        shadow = self.cfg.shadow_mode
        streak = self.storage.consecutive_losses(None, shadow=shadow)
        status, pnl = self._session()
        return {
            "account_mode": self.cfg.account_mode,
            "shadow_mode": shadow,
            "state": self.sm.state.value,
            "uptime_seconds": int(time.time() - self.started_at),
            "open_positions": self._open_count(),
            "deriv": {
                "reconnects": getattr(self.client, "reconnect_count", None),
                "keepalive_pings": getattr(self.client, "ping_count", None),
                "last_ping_age_seconds": (round(time.time() - self.client.last_ping_ok, 1)
                                          if getattr(self.client, "last_ping_ok", 0) else None),
            },
            "active_cautions": {k: c.reason for k, c in self.sm.active_cautions().items()},
            "session": {"status": status, "day_pnl": round(pnl, 2),
                        "target_profit": self.cfg.target_profit, "stop_loss": self.cfg.stop_loss},
            "loss_streak": streak,
            "next_stake": self.staking.stake_for(consecutive_losses=streak),
            "ticks_buffered": {s: len(b) for s, b in self.ticks_by_symbol.items()},
            "staked_today": round(self.storage.stake_since(utc_day_start(), shadow=shadow), 2),
            "max_daily_exposure": self.cfg.max_daily_exposure,
            "shadow": self.storage.performance_summary(shadow=True),
            "executed": self.storage.performance_summary(shadow=False),
            "market": self.last_scan,
            "directional": {"mode": self.cfg.directional_mode, "symbols": self.cfg.directional_symbols,
                            "record": self.storage.directional_summary()},
        }

    async def _stats_loop(self):
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=STATS_LOG_INTERVAL_SECONDS)
                return
            except asyncio.TimeoutError:
                pass
            try:
                s = self.stats()
                for mode in ("shadow", "executed"):
                    p = s[mode]
                    if p["settled"]:
                        self.logger.info(
                            f"PERFORMANCE[{mode}] settled={p['settled']} win_rate={p['win_rate']} "
                            f"avg_predicted={p['avg_predicted']} avg_implied={p['avg_implied']} "
                            f"pnl={p['pnl']:+.2f} roi={p['roi']}"
                        )
                for key, d in s["directional"]["record"].items():
                    self.logger.info(f"DIRECTIONAL[{key}] settled={d['settled']} won={d['won']} "
                                     f"win_rate={d['win_rate']} (break-even ~0.52-0.54 at RDBEAR payouts) "
                                     f"flat-stake pnl per $1={d['flat_pnl_per_1']:+.2f}")
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(f"stats logging failed (non-fatal): {exc!r}")

    def is_healthy(self) -> tuple[bool, str]:
        if self.client is None:
            return False, "not connected"
        age = time.time() - (self.client.last_message_at or 0)
        if age > HEALTH_STALE_AFTER_SECONDS:
            return False, f"no Deriv traffic for {int(age)}s"
        return True, "ok"

    async def shutdown(self):
        self.logger.info("Shutdown requested -- closing cleanly")
        self._stop.set()
        for task in list(self._background):
            task.cancel()
        if self.client:
            await self.client.close()


def _matches_order(contract: dict, stake, payout) -> bool:
    """Same stake (to the cent) and same payout (within 1%) as the order we
    placed. Missing values on either side are not used to reject."""
    bp, po = _float_or_none(contract.get("buy_price")), _float_or_none(contract.get("payout"))
    if stake is not None and bp is not None and abs(bp - float(stake)) > 0.005:
        return False
    if payout is not None and po is not None and po > 0 and abs(po - float(payout)) / po > 0.01:
        return False
    return True


def _float_or_none(v):
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _start_health_server(port: int, bot: Bot):
    """`/` -> 200 while Deriv traffic is flowing, 503 once it goes stale
    (previously always 200, even with a dead connection). `/stats` -> JSON
    scorecard: shadow vs executed win rate, predicted vs realized, P&L."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path.rstrip("/") == "/stats":
                try:
                    body = json.dumps(bot.stats(), indent=2, default=str).encode()
                    code = 200
                except Exception as exc:  # noqa: BLE001
                    body, code = json.dumps({"error": repr(exc)}).encode(), 500
                self._reply(code, "application/json", body)
                return
            ok, reason = bot.is_healthy()
            self._reply(200 if ok else 503, "text/plain", reason.encode())

        def _reply(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # silence default access logs
            pass

    server = HTTPServer(("0.0.0.0", port), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    bot.logger.info(f"Health endpoint listening on :{port} (/ and /stats)")
    return server


async def main():
    bot = Bot()
    await bot.start()
    _start_health_server(bot.cfg.health_port, bot)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, lambda: asyncio.create_task(bot.shutdown()))
        except NotImplementedError:
            pass  # Windows dev fallback; Railway runs Linux

    await bot.run_forever()


if __name__ == "__main__":
    asyncio.run(main())

