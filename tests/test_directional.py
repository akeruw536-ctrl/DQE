"""Directional companion: the 60-min trend call, its storage, and opening +
settling it next to an Ends Between trade (shadow and live)."""
import asyncio
import os
import tempfile
import time

import numpy as np
import pytest

from app.strategy.directional import rise_fall_won, trend_call


def _candles(closes, end_epoch, g=60):
    n = len(closes)
    return [{"epoch": end_epoch - (n - i) * g, "close": c} for i, c in enumerate(closes)]


def test_trend_call_follows_price_vs_its_60_minute_average():
    now = 1_800_000_000
    up = _candles(list(np.linspace(100, 101, 80)), now)
    assert trend_call(up, now).side == "RISE"
    down = _candles(list(np.linspace(101, 100, 80)), now)
    assert trend_call(down, now).side == "FALL"


def test_trend_call_ignores_the_forming_candle_and_needs_60():
    now = 1_800_000_000
    c = _candles(list(np.linspace(100, 101, 80)), now)
    c.append({"epoch": now - 10, "close": 50.0})          # still forming: must not flip the call
    assert trend_call(c, now).side == "RISE"
    assert trend_call(c[-30:], now).side is None


def test_min_z_abstains_near_the_average():
    now = 1_800_000_000
    flat = _candles([100.0 + 0.001 * ((-1) ** i) for i in range(80)], now)
    assert trend_call(flat, now, min_abs_z=5.0).side is None


def test_rise_fall_rule():
    assert rise_fall_won("RISE", 1.0, 1.1) and not rise_fall_won("RISE", 1.0, 1.0)
    assert rise_fall_won("FALL", 1.0, 0.9) and not rise_fall_won("FALL", 1.0, 1.0)


class FakeClient:
    def __init__(self):
        self.proposals, self.bought = [], []
        self.last_message_at = time.time()
        self.poc = {}

    async def request_rise_fall_proposal(self, symbol, direction, d, stake, currency="USD"):
        self.proposals.append((symbol, direction, d, stake))
        return {"id": "P1", "ask_price": stake, "payout": round(stake * 1.95, 2)}

    async def buy_contract(self, pid, price):
        self.bought.append(pid)
        return {"contract_id": "777", "buy_price": price, "start_time": time.time() - 200}

    async def get_tick_after(self, symbol, epoch):
        return 100.0, int(epoch) + 1

    async def get_spot_at(self, symbol, epoch):
        return 100.5, int(epoch)

    async def get_contract(self, cid):
        return self.poc


@pytest.fixture
def make_bot(monkeypatch):
    def _make(mode):
        fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd)
        monkeypatch.setenv("SQLITE_PATH", path)
        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.setenv("DIRECTIONAL_MODE", mode)
        monkeypatch.setenv("DIRECTIONAL_SYMBOLS", "1HZ10V,RDBEAR")
        import run
        b = run.Bot()
        b.storage.init_schema()
        b.client = FakeClient()
        now = time.time()
        b.candles_by_symbol["RDBEAR"] = _candles(list(np.linspace(100, 101, 80)), int(now // 60) * 60)
        return b
    return _make


def _run_loop_once(bot):
    async def go():
        task = asyncio.create_task(bot._directional_loop())
        await asyncio.sleep(0.2)
        bot._stop.set()
        await task
    asyncio.run(go())


def test_shadow_companion_opens_with_the_qe_trade_and_settles_from_ticks(make_bot):
    bot = make_bot("shadow")
    asyncio.run(bot._open_directional("RDBEAR", {"trade_id": "qe1", "duration_minutes": 2}))
    rows = bot.storage.open_directional()
    assert len(rows) == 1 and rows[0]["side"] == "RISE" and rows[0]["mode"] == "shadow"
    assert rows[0]["payout_multiplier"] == pytest.approx(1.95, abs=0.03)
    assert bot.client.bought == []                                     # shadow never buys
    bot.storage.engine.dispose()
    from sqlalchemy import update
    from app.data.storage import directional
    with bot.storage.engine.begin() as conn:                           # pretend it expired
        conn.execute(update(directional).values(expires_at=time.time() - 30, opened_at=time.time() - 150))
    _run_loop_once(bot)
    rec = bot.storage.directional_summary()["RDBEAR|companion|shadow"]
    assert rec["settled"] == 1 and rec["won"] == 1                     # 100.0 -> 100.5 on a RISE


def test_only_listed_symbols_get_a_companion(make_bot):
    bot = make_bot("shadow")
    bot.candles_by_symbol["R_10"] = bot.candles_by_symbol["RDBEAR"]
    asyncio.run(bot._open_directional("R_10", {"trade_id": "qe2", "duration_minutes": 2}))
    assert bot.storage.open_directional() == []


def test_live_companion_buys_and_settles_from_deriv(make_bot):
    bot = make_bot("live")
    asyncio.run(bot._open_directional("RDBEAR", {"trade_id": "qe3", "duration_minutes": 2}))
    rows = bot.storage.open_directional()
    assert bot.client.bought == ["P1"] and rows[0]["contract_id"] == "777"
    bot.client.poc = {"is_sold": 1, "status": "lost", "profit": -0.35, "entry_spot": "100.0", "exit_spot": 99.0}
    from sqlalchemy import update
    from app.data.storage import directional
    with bot.storage.engine.begin() as conn:
        conn.execute(update(directional).values(expires_at=time.time() - 60))
    _run_loop_once(bot)
    rec = bot.storage.directional_summary()["RDBEAR|companion|live"]
    assert rec["settled"] == 1 and rec["won"] == 0 and rec["pnl"] == -0.35
    from sqlalchemy import select
    from app.data.storage import directional as tbl
    with bot.storage.engine.begin() as conn:
        row = conn.execute(select(tbl)).mappings().first()
    assert row["entry_spot"] == 100.0 and row["exit_spot"] == 99.0


def test_off_does_nothing(make_bot):
    bot = make_bot("off")
    asyncio.run(bot._open_directional("RDBEAR", {"trade_id": "qe4", "duration_minutes": 2}))
    assert bot.storage.open_directional() == []


# ------------------------------------------------------------- standalone
from app.strategy.engine import ScanOutcome


class StandaloneClient(FakeClient):
    def __init__(self, closes):
        super().__init__()
        self.closes = closes

    async def get_candle_history(self, symbol, g, count):
        end = int(time.time() // 60) * 60                              # the last candle has closed
        return _candles(self.closes, end)


def _run_standalone(bot, seconds=0.3):
    into = time.time() % 60
    if into < 2.2:                     # the loop waits 2s into each minute for the candle to close
        time.sleep(2.2 - into)
    async def go():
        bot._stop = asyncio.Event()
        task = asyncio.create_task(bot._standalone_loop())
        await asyncio.sleep(seconds)
        bot._stop.set()
        await task
    asyncio.run(go())


def _qe_says(monkeypatch, ok: bool):
    import run
    seen = []

    async def fake_eval(symbol, *a, gates_only=False, **k):
        seen.append((symbol, gates_only))
        if ok:
            return ScanOutcome(symbol, True, None, [], None, {"calm": 0.8, "regime": "NORMAL_RANGE", "drift_z": 0.3})
        return ScanOutcome(symbol, False, None, [{"rejection_reason": "MARKET SCAN: VOL PCTL 0.90>0.50"}], None)
    monkeypatch.setattr(run, "evaluate_entry", fake_eval)
    return seen


def _standalone_bot(make_bot, symbols, trend_down=True):
    bot = make_bot("live")
    bot.cfg.directional_standalone_symbols = symbols
    closes = list(np.linspace(101, 100, 120)) if trend_down else list(np.linspace(100, 101, 120))
    bot.client = StandaloneClient(closes)
    for sym in symbols:
        bot.last_price[sym] = closes[-1]
    return bot


def test_standalone_trades_when_qe_conditions_pass(make_bot, monkeypatch):
    seen = _qe_says(monkeypatch, True)
    bot = _standalone_bot(make_bot, ["1HZ75V", "1HZ90V"])
    _run_standalone(bot)
    rows = bot.storage.open_directional()
    assert {r["symbol"] for r in rows} == {"1HZ75V", "1HZ90V"}
    assert all(r["trigger"] == "standalone" and r["side"] == "FALL" and r["duration_minutes"] == 3 for r in rows)
    assert all(r["qe_trade_id"] is None for r in rows)
    assert seen and all(g for _, g in seen)                            # QE's own gates, gates-only
    _run_standalone(bot)                                               # one at a time per index
    assert len(bot.storage.open_directional()) == 2


def test_standalone_waits_when_qe_conditions_fail(make_bot, monkeypatch):
    _qe_says(monkeypatch, False)
    bot = _standalone_bot(make_bot, ["1HZ100V"])
    _run_standalone(bot)
    assert bot.storage.open_directional() == [] and bot.client.bought == []


def test_standalone_indices_get_feeds_but_never_an_ends_between_check(make_bot):
    bot = make_bot("live")
    bot.cfg.symbols = ["RDBEAR"]
    bot.cfg.directional_standalone_symbols = ["1HZ75V"]
    assert bot._feed_symbols() == ["RDBEAR", "1HZ75V"]
    spawned = []
    bot._spawn = lambda coro, name: (spawned.append(name), coro.close())
    bot._on_tick("1HZ75V", {"tick": {"quote": 100.0}})
    assert spawned == [] and list(bot.ticks_by_symbol["1HZ75V"]) == [100.0]


def test_gates_only_stops_before_any_quote():
    import logging
    from app.config import load_config
    from app.strategy.engine import evaluate_entry

    class NoQuotes:
        async def request_proposal(self, *a, **k):
            raise AssertionError("gates_only must never ask for a quote")

    cfg = load_config()
    cfg.use_market_scan = False
    cfg.use_regime_gate = False
    cfg.use_deep_mc = False
    closes = np.array(100 + np.cumsum(np.random.default_rng(1).standard_normal(300) * 0.01))
    out = asyncio.run(evaluate_entry("1HZ75V", closes, float(closes[-1]), NoQuotes(), None, None, cfg,
                                     logging.getLogger("t"), gates_only=True))
    assert out.traded and out.trade_row is None and out.detail["regime"]


# ------------------------------------------------------------------- DQE
def test_dqe_runs_directional_only_and_its_session_counts_directional_pnl(make_bot):
    bot = make_bot("live")
    assert bot.cfg.ends_between_enabled is False
    assert bot.cfg.directional_standalone_symbols == ["1HZ75V", "1HZ90V", "1HZ100V"]
    bot.cfg.symbols = []                                               # what start() does in DQE
    assert bot._feed_symbols() == ["1HZ75V", "1HZ90V", "1HZ100V"]
    now = time.time()
    bot.storage.record_directional({"symbol": "1HZ75V", "side": "RISE", "mode": "live", "stake": 1.0,
                                    "opened_at": now, "expires_at": now, "trigger": "standalone"})
    row = bot.storage.open_directional()[0]
    bot.storage.settle_directional(row["id"], "LOSS", -1.0)
    bot.cfg.stop_loss = 0.5
    bot._session_cache = None
    status, pnl = bot._session()
    assert pnl == -1.0 and status == "STOP"                            # stop-loss halts directional trading


def test_dqe_stake_follows_the_martingale_on_directional_losses(make_bot, monkeypatch):
    _qe_says(monkeypatch, True)
    bot = _standalone_bot(make_bot, ["1HZ75V"])
    first = bot.staking.stake_for(consecutive_losses=0)
    now = time.time()
    for i in range(2):                                                 # two settled losses
        bot.storage.record_directional({"symbol": "1HZ90V", "side": "RISE", "mode": "live", "stake": 1.0,
                                        "opened_at": now, "expires_at": now, "trigger": "standalone"})
        bot.storage.settle_directional(bot.storage.open_directional()[0]["id"], "LOSS", -1.0)
    _run_standalone(bot)
    row = bot.storage.open_directional()[0]
    assert row["stake"] == round(max(bot.staking.stake_for(consecutive_losses=2),
                                     bot.cfg.staking.minimum_stake), 2)
    assert row["stake"] > first
    bot.storage.settle_directional(row["id"], "WIN", 0.9)              # a win resets the ladder
    assert bot.storage.directional_consecutive_losses("live") == 0
