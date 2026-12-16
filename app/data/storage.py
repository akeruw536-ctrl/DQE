"""
Persistence layer.

Uses SQLAlchemy Core so the same schema/queries work against SQLite
(local dev, or Railway fallback if DATABASE_URL isn't set) and Postgres
(Railway production, via DATABASE_URL). Tables are created automatically
on startup if missing -- no separate migration step required to get a
working deployment.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

from sqlalchemy import (
    JSON, Column, DateTime, Float, Integer, MetaData, String, Table, create_engine, func as sa_func,
    inspect, insert, select, text, update
)
from sqlalchemy.exc import OperationalError
from sqlalchemy.sql import func

metadata = MetaData()

trades = Table(
    "trades", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("trade_id", String, unique=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
    Column("symbol", String),
    Column("entry_price", Float),
    Column("duration_minutes", Integer),
    Column("lower_barrier", Float),
    Column("upper_barrier", Float),
    Column("stake", Float),
    Column("proposal_id", String),
    Column("contract_id", String),
    Column("payout", Float),
    Column("payout_multiplier", Float),
    Column("raw_probability", Float),
    Column("calibrated_probability", Float),
    Column("implied_probability", Float),
    Column("edge", Float),
    Column("expected_value", Float),
    Column("regime", String),
    Column("regime_confidence", Float),
    Column("volatility", Float),
    Column("model_disagreement", Float),
    Column("mc_path_count", Integer),
    Column("decision_score", Float),
    Column("shadow", Integer, default=0),
    Column("result", String, default="OPEN"),
    Column("profit_loss", Float, default=0.0),
    Column("balance_before", Float),
    Column("balance_after", Float),
    Column("model_version", String),
    # epoch seconds -- portable across SQLite/Postgres (unlike the tz-aware
    # created_at, which SQLite returns naive). Used for daily exposure and
    # for knowing when a shadow trade has expired and can be resolved.
    Column("opened_at", Float),
    Column("expires_at", Float),
    Column("exit_spot", Float),
    # [ADDED] market scan / deep MC readings at entry
    Column("worst_case_probability", Float),
    Column("vol_percentile", Float),
    Column("adx", Float),
    Column("calm_score", Float),
    Column("mc_resolution", String),
    # [ADDED] mean-reversion detector at entry -- information only, never gates
    Column("mr_verdict", String),
    Column("mr_score", Float),
    Column("mr_vr_z", Float),
    Column("mr_vr_ticks", Float),
    Column("mr_adf_t", Float),
    Column("mr_half_life", Float),
)

rejected_signals = Table(
    "rejected_signals", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
    Column("symbol", String),
    Column("duration_minutes", Integer),
    Column("lower_barrier", Float),
    Column("upper_barrier", Float),
    Column("raw_probability", Float),
    Column("calibrated_probability", Float),
    Column("payout", Float),
    Column("implied_probability", Float),
    Column("edge", Float),
    Column("expected_value", Float),
    Column("regime", String),
    Column("rejection_reason", String),
    Column("calm_score", Float),
    Column("mr_verdict", String),
    Column("mr_score", Float),
)

# [ADDED] directional companion: a Rise/Fall view alongside each Ends Between trade
directional = Table(
    "directional", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
    Column("qe_trade_id", String),          # the Ends Between trade it accompanies (companion)
    Column("trigger", String),              # companion | standalone
    Column("symbol", String),
    Column("side", String),                 # RISE | FALL
    Column("z", Float),                     # price vs 60-min average (the signal)
    Column("duration_minutes", Integer),
    Column("mode", String),                 # shadow | live
    Column("stake", Float),
    Column("payout", Float),                # from a real Deriv quote
    Column("payout_multiplier", Float),
    Column("contract_id", String),
    Column("opened_at", Float),
    Column("expires_at", Float),
    Column("entry_spot", Float),
    Column("exit_spot", Float),
    Column("result", String, default="OPEN"),   # OPEN | WIN | LOSS | UNRESOLVED
    Column("profit_loss", Float),
)

calibration_buckets = Table(
    "calibration_buckets", metadata,
    Column("bucket", String, primary_key=True),  # e.g. "0.70-0.75"
    Column("n_predictions", Integer, default=0),
    Column("n_wins", Integer, default=0),
    Column("updated_at", DateTime(timezone=True), onupdate=func.now(), server_default=func.now()),
)

system_events = Table(
    "system_events", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
    Column("level", String),
    Column("message", String),
    Column("context", JSON),
)


def _plain(v: Any) -> Any:
    """numpy scalars -> plain Python values, recursively through dicts/lists.

    psycopg2 renders a numpy float64 as the literal text np.float64(1.23),
    which Postgres parses as a function in a schema called "np":
    'schema "np" does not exist'. SQLite accepted them, so this only
    surfaced when ER moved to Supabase. Every write goes through this."""
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(_plain(x) for x in v)
    return v


def normalize_db_url(url: str) -> str:
    """Any Postgres URL form -> the driver this bot ships with (psycopg2).

    A connection string copied from another service may name a different
    driver -- Reversal-System's uses postgresql+psycopg:// (psycopg 3), which
    is not installed here and crashed startup with "No module named
    'psycopg'". Heroku/Supabase-style postgres:// is also accepted."""
    url = url.strip()
    scheme, sep, rest = url.partition("://")
    if sep and scheme.split("+")[0] in ("postgres", "postgresql"):
        return "postgresql+psycopg2://" + rest
    return url


class Storage:
    def __init__(self, database_url: str, sqlite_path: str, logger, schema: str = ""):
        self.logger = logger
        self.schema = None
        self.sqlite_path = sqlite_path
        if database_url:
            try:
                self._connect_postgres(normalize_db_url(database_url), schema)
            except OperationalError as exc:
                # A database that is down, paused (Supabase free tier pauses
                # idle projects) or briefly unreachable through the pooler used
                # to raise straight out of Bot.__init__ and crash-loop the
                # container until Railway gave up. Retry first (done above),
                # then degrade to local SQLite so the bot keeps running.
                # Set DB_FALLBACK_TO_SQLITE=false to fail hard instead.
                first_line = str(exc.orig if getattr(exc, "orig", None) else exc).strip().splitlines()[0]
                if os.getenv("DB_FALLBACK_TO_SQLITE", "true").strip().lower() not in ("1", "true", "yes", "on"):
                    raise
                self.logger.error(
                    f"Storage: DATABASE_URL unreachable after retries ({first_line}). "
                    f"FALLING BACK to local SQLite at {sqlite_path} -- data is EPHEMERAL on "
                    f"Railway and will be lost on redeploy. Fix the database and redeploy."
                )
                self._use_sqlite()
        else:
            self._use_sqlite()

    def _use_sqlite(self) -> None:
        self.schema = None
        directory = os.path.dirname(self.sqlite_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{self.sqlite_path}", connect_args={"check_same_thread": False})
        self.logger.info(f"Storage: using local SQLite at {self.sqlite_path}")

    def _connect_postgres(self, url: str, schema: str) -> None:
        """Connect with bounded retry/backoff. Raises the last OperationalError
        if every attempt fails (caller decides whether to fall back).

        Tunables (env): DB_CONNECT_RETRIES (default 4), DB_CONNECT_TIMEOUT
        seconds per attempt (default 10)."""
        attempts = max(1, int(os.getenv("DB_CONNECT_RETRIES", "4")))
        timeout = int(os.getenv("DB_CONNECT_TIMEOUT", "10"))
        backoff = 2.0
        last: Optional[OperationalError] = None
        for attempt in range(1, attempts + 1):
            engine = create_engine(
                url,
                pool_pre_ping=True,
                pool_recycle=300,  # poolers drop idle server connections
                connect_args={"connect_timeout": timeout},
            )
            try:
                with engine.begin() as conn:
                    if schema:
                        # every table this bot touches lives in its own schema, so it can
                        # share a database with other bots that use the same table names
                        conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
                    else:
                        conn.execute(text("SELECT 1"))
            except OperationalError as exc:
                engine.dispose()
                last = exc
                reason = str(exc.orig if getattr(exc, "orig", None) else exc).strip().splitlines()[0]
                self.logger.warning(f"Storage: database connect attempt {attempt}/{attempts} failed: {reason}")
                if attempt < attempts:
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 30.0)
                continue
            if schema:
                engine = engine.execution_options(schema_translate_map={None: schema})
                self.schema = schema
            self.engine = engine
            self.logger.info("Storage: connected to external database via DATABASE_URL"
                             + (f" (schema {schema})" if schema else ""))
            return
        assert last is not None
        raise last

    def init_schema(self) -> None:
        metadata.create_all(self.engine)
        self._add_missing_columns()

    def _add_missing_columns(self) -> None:
        """create_all() never alters an existing table, so a column added to
        the schema in code would make every insert fail against a database
        created by an older version (e.g. your existing Railway Postgres).
        Adds any missing nullable columns in place. Additive only -- never
        drops or changes existing columns."""
        insp = inspect(self.engine)
        existing_tables = set(insp.get_table_names(schema=self.schema))
        for table in metadata.sorted_tables:
            if table.name not in existing_tables:
                continue
            have = {c["name"] for c in insp.get_columns(table.name, schema=self.schema)}
            for col in table.columns:
                if col.name in have or col.primary_key:
                    continue
                col_type = col.type.compile(dialect=self.engine.dialect)
                with self.engine.begin() as conn:
                    target = f'"{self.schema}".{table.name}' if self.schema else table.name
                    conn.execute(text(f'ALTER TABLE {target} ADD COLUMN {col.name} {col_type}'))
                self.logger.info(f"Storage: migrated {table.name}.{col.name} ({col_type})")

    # ------------------------------------------------------------- trades
    def record_trade(self, row: Dict[str, Any]) -> None:
        with self.engine.begin() as conn:
            conn.execute(insert(trades).values(**_plain(row)))

    def settle_trade(self, trade_id: str, result: str, profit_loss: float,
                     balance_after: Optional[float] = None, exit_spot: Optional[float] = None) -> bool:
        """Idempotent: only transitions a trade out of OPEN once. Returns True
        if this call did the settling, False if it was already settled.

        Deriv can deliver the final is_sold proposal_open_contract update more
        than once (initial snapshot + stream, or again after a reconnect
        resubscribe). Callers use the return value to make sure the outcome
        is fed to calibration exactly once."""
        with self.engine.begin() as conn:
            res = conn.execute(
                update(trades)
                .where(trades.c.trade_id == trade_id)
                .where(trades.c.result == "OPEN")
                .values(**_plain(dict(result=result, profit_loss=profit_loss, balance_after=balance_after,
                                     exit_spot=exit_spot)))
            )
        return (res.rowcount or 0) > 0

    def open_trades(self, shadow: bool) -> List[dict]:
        """Trades still marked OPEN. Used on startup to re-attach settlement
        tracking to live contracts opened before a restart, and by the shadow
        resolver to find hypothetical trades that have expired."""
        with self.engine.begin() as conn:
            rows = conn.execute(
                select(trades).where(trades.c.result == "OPEN").where(trades.c.shadow == (1 if shadow else 0))
            ).mappings().all()
        return [dict(r) for r in rows]

    def retire_legacy_shadow_rows(self) -> int:
        """Shadow rows written before expires_at existed can never be
        resolved; left OPEN they would inflate the open count forever. Marks
        them UNRESOLVED (kept for the record, excluded from win-rate stats)."""
        with self.engine.begin() as conn:
            res = conn.execute(
                update(trades)
                .where(trades.c.shadow == 1).where(trades.c.result == "OPEN")
                .where(trades.c.expires_at.is_(None))
                .values(result="UNRESOLVED")
            )
        return res.rowcount or 0

    def stake_since(self, since_epoch: float, shadow: bool) -> float:
        """Total stake committed since `since_epoch` -- the basis for
        MAX_DAILY_EXPOSURE."""
        with self.engine.begin() as conn:
            total = conn.execute(
                select(sa_func.coalesce(sa_func.sum(trades.c.stake), 0.0))
                .where(trades.c.opened_at >= since_epoch)
                .where(trades.c.shadow == (1 if shadow else 0))
            ).scalar()
        return float(total or 0.0)

    def pnl_since(self, since_epoch: float, shadow: bool) -> float:
        """Net profit/loss of trades OPENED since `since_epoch` that have
        settled (WIN/LOSS). Basis for the session target-profit / stop-loss
        -- derived from the journal, so it survives a Railway restart."""
        with self.engine.begin() as conn:
            total = conn.execute(
                select(sa_func.coalesce(sa_func.sum(trades.c.profit_loss), 0.0))
                .where(trades.c.opened_at >= since_epoch)
                .where(trades.c.shadow == (1 if shadow else 0))
                .where(trades.c.result.in_(["WIN", "LOSS"]))
            ).scalar()
        return float(total or 0.0)

    def performance_summary(self, shadow: bool) -> Dict[str, Any]:
        """Settled-trade scorecard for one mode. The key calibration check is
        win_rate vs avg_predicted: if the model is honest these track each
        other; a persistent gap is the model overstating its own edge."""
        with self.engine.begin() as conn:
            rows = conn.execute(
                select(trades.c.result, trades.c.profit_loss, trades.c.stake,
                       trades.c.calibrated_probability, trades.c.implied_probability)
                .where(trades.c.shadow == (1 if shadow else 0))
                .where(trades.c.result.in_(["WIN", "LOSS"]))
            ).all()
            open_count = conn.execute(
                select(sa_func.count()).select_from(trades)
                .where(trades.c.shadow == (1 if shadow else 0)).where(trades.c.result == "OPEN")
            ).scalar() or 0
        n = len(rows)
        wins = sum(1 for r in rows if r[0] == "WIN")
        staked = sum(float(r[2] or 0) for r in rows)
        pnl = sum(float(r[1] or 0) for r in rows)
        def avg(i):
            vals = [float(r[i]) for r in rows if r[i] is not None]
            return round(sum(vals) / len(vals), 4) if vals else None
        return {
            "mode": "shadow" if shadow else "executed",
            "settled": n, "open": int(open_count), "wins": wins,
            "win_rate": round(wins / n, 4) if n else None,
            "avg_predicted": avg(3), "avg_implied": avg(4),
            "total_staked": round(staked, 2), "pnl": round(pnl, 2),
            "roi": round(pnl / staked, 4) if staked else None,
        }

    def recent_trades(self, limit: int = 50) -> List[dict]:
        with self.engine.begin() as conn:
            rows = conn.execute(select(trades).order_by(trades.c.id.desc()).limit(limit)).mappings().all()
        return [dict(r) for r in rows]

    def consecutive_losses(self, symbol: Optional[str] = None, shadow: Optional[bool] = None) -> int:
        """shadow filters to one mode so a shadow losing streak doesn't size
        the first real stakes after switching SHADOW_MODE off (and vice
        versa)."""
        with self.engine.begin() as conn:
            q = select(trades.c.result).where(trades.c.result.in_(["WIN", "LOSS"]))
            if symbol:
                q = q.where(trades.c.symbol == symbol)
            if shadow is not None:
                q = q.where(trades.c.shadow == (1 if shadow else 0))
            q = q.order_by(trades.c.id.desc()).limit(20)
            rows = [r[0] for r in conn.execute(q).all()]
        count = 0
        for r in rows:
            if r == "LOSS":
                count += 1
            else:
                break
        return count

    # -------------------------------------------------------- rejections
    # ------------------------------------------------- directional companion
    def record_directional(self, row: Dict[str, Any]) -> None:
        with self.engine.begin() as conn:
            conn.execute(insert(directional).values(**_plain({"result": "OPEN", **row})))

    def open_directional(self) -> List[dict]:
        with self.engine.begin() as conn:
            rows = conn.execute(select(directional).where(directional.c.result == "OPEN")).mappings().all()
        return [dict(r) for r in rows]

    def settle_directional(self, row_id: int, result: str, profit_loss: Optional[float],
                           entry_spot: Optional[float] = None, exit_spot: Optional[float] = None) -> bool:
        with self.engine.begin() as conn:
            res = conn.execute(
                update(directional).where(directional.c.id == row_id).where(directional.c.result == "OPEN")
                .values(**_plain(dict(result=result, profit_loss=profit_loss, entry_spot=entry_spot,
                                      exit_spot=exit_spot)))
            )
        return (res.rowcount or 0) > 0

    def directional_pnl_since(self, since_epoch: float, mode: str) -> float:
        """[DQE] Day P&L of settled directional trades (drives target / stop-loss)."""
        with self.engine.begin() as conn:
            v = conn.execute(
                select(sa_func.coalesce(sa_func.sum(directional.c.profit_loss), 0.0))
                .where(directional.c.result.in_(["WIN", "LOSS"]))
                .where(directional.c.mode == mode)
                .where(directional.c.opened_at >= since_epoch)
            ).scalar()
        return float(v or 0.0)

    def directional_stake_since(self, since_epoch: float, mode: str) -> float:
        with self.engine.begin() as conn:
            v = conn.execute(
                select(sa_func.coalesce(sa_func.sum(directional.c.stake), 0.0))
                .where(directional.c.mode == mode).where(directional.c.opened_at >= since_epoch)
            ).scalar()
        return float(v or 0.0)

    def directional_consecutive_losses(self, mode: str) -> int:
        """[DQE] Current losing streak of settled directional trades (newest first)."""
        with self.engine.begin() as conn:
            rows = conn.execute(
                select(directional.c.result).where(directional.c.mode == mode)
                .where(directional.c.result.in_(["WIN", "LOSS"])).order_by(directional.c.id.desc()).limit(200)
            ).all()
        n = 0
        for (r,) in rows:
            if r != "LOSS":
                break
            n += 1
        return n

    def directional_summary(self) -> Dict[str, Any]:
        """Per index and mode: settled calls, win rate, flat-stake P&L."""
        with self.engine.begin() as conn:
            rows = conn.execute(
                select(directional.c.symbol, directional.c.mode, directional.c.result,
                       directional.c.payout_multiplier, directional.c.profit_loss, directional.c.trigger)
                .where(directional.c.result.in_(["WIN", "LOSS"]))
            ).all()
        out: Dict[str, Any] = {}
        for sym, mode, result, mult, pl, trig in rows:
            d = out.setdefault(f"{sym}|{trig or 'companion'}|{mode}",
                               {"settled": 0, "won": 0, "flat_pnl_per_1": 0.0, "pnl": 0.0})
            d["settled"] += 1
            won = result == "WIN"
            d["won"] += int(won)
            d["flat_pnl_per_1"] += ((float(mult) - 1.0) if (won and mult) else (0.0 if won else -1.0))
            d["pnl"] += float(pl or 0.0)
        for d in out.values():
            d["win_rate"] = round(d["won"] / d["settled"], 4) if d["settled"] else None
            d["flat_pnl_per_1"] = round(d["flat_pnl_per_1"], 2)
            d["pnl"] = round(d["pnl"], 2)
        return out

    def record_rejection(self, row: Dict[str, Any]) -> None:
        with self.engine.begin() as conn:
            conn.execute(insert(rejected_signals).values(**_plain(row)))

    # -------------------------------------------------------- calibration
    def update_calibration(self, bucket: str, won: bool) -> None:
        with self.engine.begin() as conn:
            existing = conn.execute(
                select(calibration_buckets).where(calibration_buckets.c.bucket == bucket)
            ).mappings().first()
            if existing:
                conn.execute(
                    update(calibration_buckets)
                    .where(calibration_buckets.c.bucket == bucket)
                    .values(
                        n_predictions=existing["n_predictions"] + 1,
                        n_wins=existing["n_wins"] + (1 if won else 0),
                    )
                )
            else:
                conn.execute(
                    insert(calibration_buckets).values(
                        bucket=bucket, n_predictions=1, n_wins=1 if won else 0
                    )
                )

    def get_calibration(self) -> Dict[str, tuple]:
        with self.engine.begin() as conn:
            rows = conn.execute(select(calibration_buckets)).mappings().all()
        return {r["bucket"]: (r["n_predictions"], r["n_wins"]) for r in rows}

    # ------------------------------------------------------------- events
    def log_event(self, level: str, message: str, context: Optional[dict] = None) -> None:
        with self.engine.begin() as conn:
            conn.execute(insert(system_events).values(level=level, message=message, context=_plain(context or {})))
