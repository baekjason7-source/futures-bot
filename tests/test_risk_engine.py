"""리스크 엔진 통합 테스트"""

from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

import config.settings as cs
from trading.risk import RiskEngine
from trading.types import (
    AccountState, BlockReason, Context, OrderStatus, Position, Side, Signal,
)

NOW = datetime(2026, 11, 28, tzinfo=timezone.utc)


def settings(tmp_path, **risk_over):
    """킬스위치 경로를 테스트 디렉터리로 돌린 설정."""
    st = cs.load()
    st.risk = replace(st.risk,
                      kill_switch_file=str(tmp_path / "KILL_SWITCH"),
                      **risk_over)
    return st


def engine(tmp_path, **risk_over):
    return RiskEngine(settings(tmp_path, **risk_over))


def acct(**kw):
    base = dict(equity=10000, cash=10000)
    base.update(kw)
    return AccountState(**base)


def ctx(account=None):
    return Context(now=NOW, account=account or acct())


def sig(symbol="GLD", side=Side.LONG, entry=334.0, stop=326.0,
        strength=0.9, strategy="trend_breakout", **meta):
    if side is Side.SHORT and stop < entry:
        stop = entry + (entry - stop)
    return Signal(symbol=symbol, side=side, strength=strength,
                  entry=entry, stop=stop, strategy=strategy,
                  meta={"regime": "LOW", **meta})


def history(symbols, corr_high=True, n=200):
    idx = pd.bdate_range("2025-01-01", periods=n, tz="UTC")
    rng = np.random.default_rng(0)
    base = 100 + np.cumsum(rng.normal(0, 1, n))
    out = {}
    for i, s in enumerate(symbols):
        if i == 0 or corr_high:
            noise = np.cumsum(rng.normal(0, 0.05, n))
            out[s] = pd.Series(base + noise, index=idx)
        else:
            out[s] = pd.Series(100 + np.cumsum(rng.normal(0, 1, n)), index=idx)
    return out


# ── 승인 ─────────────────────────────────────────

def test_정상신호_주문생성(tmp_path):
    d = engine(tmp_path).evaluate(sig(), acct(), ctx())
    assert d.approved
    o = d.order
    assert o.symbol == "GLD" and o.side is Side.LONG
    assert o.quantity == 6                      # 50 ÷ 8.0 = 6.25 → 6
    assert o.stop_price == 326.0
    assert o.status is OrderStatus.PENDING
    assert len(o.idempotency_key) == 24
    assert d.sizing.risk_pct <= 0.5


def test_지정가_방향별_오프셋(tmp_path):
    eng = engine(tmp_path)
    long_o = eng.evaluate(sig(), acct(), ctx()).order
    short_o = eng.evaluate(sig(symbol="USO", side=Side.SHORT, entry=137.0,
                               stop=142.0), acct(), ctx()).order
    assert long_o.limit_price > 334.0, "롱은 진입가보다 높게"
    assert short_o.limit_price < 137.0, "숏은 진입가보다 낮게"


def test_주문메타에_리스크정보(tmp_path):
    o = engine(tmp_path).evaluate(sig(), acct(), ctx()).order
    assert o.meta["risk_pct"] <= 0.5
    assert o.meta["notional"] > 0
    assert "signal_reason" in o.meta


def test_멱등키는_동일봉_동일신호에_같다(tmp_path):
    eng = engine(tmp_path)
    a = eng.evaluate(sig(), acct(), ctx()).order
    b = eng.evaluate(sig(), acct(), ctx()).order
    assert a.idempotency_key == b.idempotency_key


def test_멱등키는_다른봉에_다르다(tmp_path):
    eng = engine(tmp_path)
    a = eng.evaluate(sig(), acct(), ctx()).order
    later = Context(now=NOW.replace(day=27), account=acct())
    b = eng.evaluate(sig(), acct(), later).order
    assert a.idempotency_key != b.idempotency_key


# ── 차단 ─────────────────────────────────────────

def test_킬스위치_차단(tmp_path):
    (tmp_path / "KILL_SWITCH").write_text("stop")
    d = engine(tmp_path).evaluate(sig(), acct(), ctx())
    assert not d.approved
    assert d.blocked.reason is BlockReason.KILL_SWITCH


def test_손절없는신호_차단(tmp_path):
    s = Signal(symbol="GLD", side=Side.LONG, strength=1.0, entry=334.0, stop=None)
    d = engine(tmp_path).evaluate(s, acct(), ctx())
    assert d.blocked.reason is BlockReason.NO_STOP_LOSS


def test_일일손실한도_차단(tmp_path):
    a = acct(equity=9800, realized_pnl_today=-200)
    d = engine(tmp_path).evaluate(sig(), a, ctx(a))
    assert d.blocked.reason is BlockReason.DAILY_LOSS_LIMIT


def test_주간손실한도_차단(tmp_path):
    a = acct(equity=9500, realized_pnl_week=-500)
    d = engine(tmp_path).evaluate(sig(), a, ctx(a))
    assert d.blocked.reason is BlockReason.WEEKLY_LOSS_LIMIT


def test_동일종목_보유중_차단(tmp_path):
    a = acct(positions={"GLD": Position(symbol="GLD", side=Side.LONG,
                                        quantity=6, avg_price=330,
                                        sector="PRECIOUS")})
    d = engine(tmp_path).evaluate(sig(), a, ctx(a))
    assert d.blocked.reason is BlockReason.MAX_POSITIONS


def test_섹터한도_차단(tmp_path):
    a = acct(positions={
        "SLV": Position(symbol="SLV", side=Side.LONG, quantity=1,
                        avg_price=30, sector="PRECIOUS"),
        "PPLT": Position(symbol="PPLT", side=Side.LONG, quantity=1,
                         avg_price=90, sector="PRECIOUS"),
    })
    d = engine(tmp_path).evaluate(sig(), a, ctx(a))
    assert d.blocked.reason is BlockReason.SECTOR_LIMIT


def test_총포지션수_차단(tmp_path):
    eng = engine(tmp_path)
    n = eng.risk.max_positions_total
    a = acct(positions={
        f"S{i}": Position(symbol=f"S{i}", side=Side.LONG, quantity=1,
                          avg_price=10, sector=f"SEC{i}")
        for i in range(n)
    })
    d = eng.evaluate(sig(), a, ctx(a))
    assert d.blocked.reason is BlockReason.MAX_POSITIONS


def test_증거금버퍼_부족_차단(tmp_path):
    a = acct(margin_used=9000)
    d = engine(tmp_path).evaluate(sig(), a, ctx(a))
    assert d.blocked.reason is BlockReason.MARGIN_BUFFER


def test_수량0_차단(tmp_path):
    # 손절폭이 과도하게 넓어 1주도 불가
    s = sig(entry=334.0, stop=1.0)
    d = engine(tmp_path, risk_per_trade_pct=0.01).evaluate(s, acct(), ctx())
    assert d.blocked.reason is BlockReason.SIZE_TOO_SMALL


def test_설정없는_자산_차단(tmp_path):
    d = engine(tmp_path).evaluate(sig(symbol="TSLA"), acct(), ctx())
    assert d.blocked.reason is BlockReason.STALE_DATA


def test_레짐_미확정_차단(tmp_path):
    d = engine(tmp_path).evaluate(sig(regime="UNKNOWN"), acct(), ctx())
    assert d.blocked.reason is BlockReason.SIZE_TOO_SMALL


# ── 상관관계 ─────────────────────────────────────

def test_고상관_동방향_차단(tmp_path):
    a = acct(positions={"USO": Position(symbol="USO", side=Side.LONG,
                                        quantity=6, avg_price=137,
                                        sector="ENERGY")})
    hist = history(["GLD", "USO"], corr_high=True)
    d = engine(tmp_path).evaluate(sig(), a, ctx(a), price_history=hist)
    assert d.blocked.reason is BlockReason.CORRELATION
    assert "유효상관" in d.blocked.detail


def test_고상관_역방향은_헤지로_허용(tmp_path):
    a = acct(positions={"USO": Position(symbol="USO", side=Side.SHORT,
                                        quantity=6, avg_price=137,
                                        sector="ENERGY")})
    hist = history(["GLD", "USO"], corr_high=True)
    d = engine(tmp_path).evaluate(sig(), a, ctx(a), price_history=hist)
    assert d.approved


def test_저상관_동방향_허용(tmp_path):
    a = acct(positions={"USO": Position(symbol="USO", side=Side.LONG,
                                        quantity=6, avg_price=137,
                                        sector="ENERGY")})
    hist = history(["GLD", "USO"], corr_high=False)
    d = engine(tmp_path).evaluate(sig(), a, ctx(a), price_history=hist)
    assert d.approved


def test_가격이력없으면_상관검사_생략(tmp_path):
    a = acct(positions={"USO": Position(symbol="USO", side=Side.LONG,
                                        quantity=6, avg_price=137,
                                        sector="ENERGY")})
    d = engine(tmp_path).evaluate(sig(), a, ctx(a), price_history={})
    assert d.approved


# ── 복수 신호 ────────────────────────────────────

def test_강도순으로_슬롯배정(tmp_path):
    """슬롯이 1개면 강도가 높은 후보가 우선권을 갖는다."""
    eng = engine(tmp_path, max_positions_total=1)
    weak = sig(symbol="GLD", strength=0.3)
    strong = sig(symbol="USO", side=Side.SHORT, entry=137.0, stop=142.0,
                 strength=0.95)
    r = eng.evaluate_all([weak, strong], acct(), ctx())
    assert len(r.orders) == 1
    assert r.orders[0].symbol == "USO"
    assert r.blocked[0].signal.symbol == "GLD"


def test_복수승인시_증거금_누적반영(tmp_path):
    """먼저 승인된 주문의 증거금이 다음 심사에 반영되어야 한다."""
    eng = engine(tmp_path)
    a = acct(equity=10000, margin_used=5000)
    r = eng.evaluate_all(
        [sig(symbol="GLD", strength=0.9),
         sig(symbol="USO", side=Side.SHORT, entry=137.0, stop=142.0, strength=0.8)],
        a, ctx(a),
    )
    assert len(r.orders) == 1, r.summary()
    assert r.blocked[0].reason is BlockReason.MARGIN_BUFFER


def test_복수신호_정상처리(tmp_path):
    r = engine(tmp_path).evaluate_all(
        [sig(symbol="GLD"),
         sig(symbol="USO", side=Side.SHORT, entry=137.0, stop=142.0)],
        acct(), ctx(),
    )
    assert len(r.orders) == 2 and not r.blocked


def test_킬스위치시_리포트에_표시(tmp_path):
    (tmp_path / "KILL_SWITCH").write_text("stop")
    r = engine(tmp_path).evaluate_all([sig()], acct(), ctx())
    assert r.kill_switch_active
    assert "킬스위치" in r.summary()


def test_리포트_요약_출력(tmp_path):
    r = engine(tmp_path).evaluate_all([sig()], acct(), ctx())
    s = r.summary()
    assert "승인 1건" in s and "GLD" in s
