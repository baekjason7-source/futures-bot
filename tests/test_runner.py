"""거래 사이클 실행기 테스트 — 네트워크 불필요(데이터 주입)"""

from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

import config.settings as cs
from trading.backtest.costs import CostModel
from trading.execution import PaperBroker, TradingSession
from trading.journal import Journal
from trading.types import Side

NOW = datetime(2026, 11, 28, 15, 0, tzinfo=timezone.utc)


def breakout_frame(n=300, breakout=True, seed=0):
    """마지막 봉에서 상단 돌파가 발생하는 OHLCV."""
    idx = pd.bdate_range(end=NOW, periods=n, tz="UTC")
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0.05, 0.8, n))
    close = np.maximum(close, 10.0)
    if breakout:
        close[-1] = close[:-1].max() * 1.08        # 직전 고가 돌파
    df = pd.DataFrame({
        "open": close, "high": close * 1.01, "low": close * 0.99,
        "close": close, "volume": 1_000_000.0,
    }, index=idx)
    return df


@pytest.fixture
def session(tmp_path, monkeypatch):
    """load_ohlcv 를 합성 데이터로 대체한 세션."""
    st = cs.load()
    st.risk = replace(st.risk, kill_switch_file=str(tmp_path / "KILL_SWITCH"))

    # 유니버스가 바뀌어도 테스트가 깨지지 않도록 요청된 심볼을 즉석 생성한다.
    # 돌파는 GLD 에만 발생시켜 '신호 있음/없음' 두 경로를 모두 검증한다.
    frames = {}

    def fake_load(symbol, timeframe, **kw):
        from trading.data.quality import QualityReport
        if symbol not in frames:
            frames[symbol] = breakout_frame(
                seed=abs(hash(symbol)) % 1000, breakout=(symbol == "GLD")
            )
        df = frames[symbol]
        return df, QualityReport(symbol=symbol, timeframe=timeframe, rows=len(df))

    monkeypatch.setattr("trading.execution.runner.load_ohlcv", fake_load)

    broker = PaperBroker(
        st.equity, cost=CostModel(), state_path=tmp_path / "paper.json",
        multipliers={i.symbol: i.multiplier for i in st.universe},
        margin_rates={i.symbol: i.margin_rate for i in st.universe},
    )
    journal = Journal(tmp_path / "journal", tmp_path / "reports")
    s = TradingSession(st, broker=broker, journal=journal)
    s._frames = frames
    s._tmp = tmp_path
    return s


# ── 정상 사이클 ──────────────────────────────────

def test_돌파발생시_주문제출(session):
    rep = session.cycle(now=NOW)
    assert not rep.halted
    assert rep.orders, rep.summary()
    symbols = [o["symbol"] for o in rep.orders]
    assert "GLD" in symbols, symbols      # 강도 순위에 따라 순서는 달라질 수 있다
    assert all(o["risk_pct"] <= 0.5 for o in rep.orders)
    assert "GLD" in session.broker.positions()


def test_주문은_거래일지에_기록(session):
    session.cycle(now=NOW)
    rows = session.journal.read_trades()
    assert rows and all(r["event"] == "진입" for r in rows)
    assert "GLD" in [r["symbol"] for r in rows]


def test_사이클_기록_저장(session):
    session.cycle(now=NOW)
    cycles = session.journal.read_cycles()
    assert len(cycles) == 1
    assert "equity" in cycles[0]


def test_중복진입_없음(session):
    session.cycle(now=NOW)
    qty = session.broker.positions()["GLD"].quantity
    session.cycle(now=NOW)
    assert session.broker.positions()["GLD"].quantity == qty


def test_돌파없는_종목은_주문없음(session):
    rep = session.cycle(now=NOW)
    assert "USO" not in [o["symbol"] for o in rep.orders]


# ── 헬스체크 연동 ────────────────────────────────

def test_킬스위치시_거래중단및_청산(session):
    session.cycle(now=NOW)
    assert session.broker.positions()

    (session._tmp / "KILL_SWITCH").write_text("stop")
    rep = session.cycle(now=NOW)
    assert rep.halted
    assert not session.broker.positions(), "전 포지션 청산"
    assert not rep.orders
    assert (session._tmp / "journal" / "alerts.log").exists()


def test_손실한도_도달시_중단(session):
    session.cycle(now=NOW)
    session.broker.realized_today = -session.broker.initial_equity * 0.05
    rep = session.cycle(now=NOW)
    assert rep.halted
    assert any(i.code == "DAILY_LOSS" for i in rep.health.critical)


def test_데이터오류시_해당종목_제외(session, monkeypatch):
    from trading.data.base import DataQualityError

    def fail_load(symbol, timeframe, **kw):
        if symbol == "USO":
            raise DataQualityError("수집 실패")
        from trading.data.quality import QualityReport
        if symbol not in session._frames:
            session._frames[symbol] = breakout_frame(
                seed=abs(hash(symbol)) % 1000, breakout=(symbol == "GLD")
            )
        df = session._frames[symbol]
        return df, QualityReport(symbol=symbol, timeframe=timeframe, rows=len(df))

    monkeypatch.setattr("trading.execution.runner.load_ohlcv", fail_load)
    rep = session.cycle(now=NOW)
    assert "USO" in rep.data_errors
    assert rep.orders, "정상 종목은 계속 처리"


# ── 청산·트레일링 ────────────────────────────────

def test_손절도달시_청산기록(session):
    session.cycle(now=NOW)
    pos = session.broker.positions()["GLD"]
    # 다음 사이클에서 가격이 손절가 아래로 내려간 상황을 만든다
    df = session._frames["GLD"].copy()
    df.iloc[-1, df.columns.get_loc("close")] = pos.stop_price * 0.9
    session._frames["GLD"] = df

    rep = session.cycle(now=NOW)
    assert rep.closed and rep.closed[0]["reason"] == "손절"
    assert "GLD" not in session.broker.positions()
    events = [r["event"] for r in session.journal.read_trades()]
    assert "청산" in events


def test_트레일링_갱신(session):
    session.cycle(now=NOW)
    before = session.broker.positions()["GLD"].stop_price
    df = session._frames["GLD"].copy()
    loc = df.columns.get_loc("high")
    df.iloc[-1, loc] = df["high"].iloc[-1] * 1.3        # 고가 급등
    session._frames["GLD"] = df
    rep = session.cycle(now=NOW)
    after = session.broker.positions()["GLD"].stop_price
    assert after > before
    assert rep.trailing_updates


# ── 리포트 ───────────────────────────────────────

def test_일간리포트_생성(session):
    session.cycle(now=NOW)
    p = session.journal.daily_report(session.broker.account(), now=NOW)
    text = p.read_text(encoding="utf-8")
    assert "일간 리포트" in text and "계좌 현황" in text
    assert "GLD" in text


def test_주간리포트_생성(session):
    session.cycle(now=NOW)
    p = session.journal.weekly_report(session.broker.account(), now=NOW)
    assert "주간 리포트" in p.read_text(encoding="utf-8")


def test_차단사유_리포트에_집계(session):
    session.cycle(now=NOW)
    session.journal.record_cycle({"blocked": {"테스트차단": 3}, "orders": [],
                                  "closed": [], "health": []})
    p = session.journal.daily_report(session.broker.account(), now=NOW)
    text = p.read_text(encoding="utf-8")
    assert "차단된 신호" in text and "테스트차단" in text


# ── 실거래 차단 ──────────────────────────────────

def test_실거래모드는_브로커없이_기동불가(tmp_path):
    st = cs.load()
    st.mode = "live"
    with pytest.raises(RuntimeError, match="실거래 브로커"):
        TradingSession(st, journal=Journal(tmp_path / "j", tmp_path / "r"))


def test_거래없어도_상태가_저장된다(session):
    """자동화 환경에서 상태 파일이 없으면 커밋할 대상이 없어 기록이 쌓이지 않는다.

    과거 CI 에서 거래가 없는 날 상태가 저장되지 않아 매일 초기 상태로
    되돌아가는 결함이 있었다.
    """
    state = session._tmp / "paper.json"
    assert not state.exists()

    # 가격이 일정하면 돌파가 성립하지 않고 ATR 이 0 이므로 신호가 나오지 않는다
    # (무작위 보행은 우연히 돌파를 만들 수 있어 전제를 보장하지 못한다)
    def flat_load(symbol, timeframe, **kw):
        from trading.data.quality import QualityReport
        df = breakout_frame(breakout=False)
        for c in ("open", "high", "low", "close"):
            df[c] = 100.0
        return df, QualityReport(symbol=symbol, timeframe=timeframe, rows=len(df))

    import trading.execution.runner as runner_mod
    original = runner_mod.load_ohlcv
    runner_mod.load_ohlcv = flat_load
    try:
        rep = session.cycle(now=NOW)
    finally:
        runner_mod.load_ohlcv = original

    assert not rep.orders, f"거래가 없어야 한다: {rep.orders}"
    assert state.exists(), "거래가 없어도 상태 파일이 생성되어야 한다"


def test_일주손익_경계가_상태에_보존된다(session):
    session.cycle(now=NOW)
    session.broker.save()
    from trading.execution import PaperBroker
    reloaded = PaperBroker(10_000, state_path=session._tmp / "paper.json")
    assert reloaded._day is not None, "일자 경계가 저장되어야 한다"
    assert reloaded._week is not None, "주차 경계가 저장되어야 한다"
