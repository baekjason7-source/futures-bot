"""포지션 사이징 테스트"""

import numpy as np
import pytest

from trading.risk.sizing import calculate, min_equity_for_one_lot
from trading.types import Side, Signal


def sig(entry=100.0, stop=98.0, side=Side.LONG, strength=1.0, **meta):
    return Signal(symbol="GLD", side=side, strength=strength,
                  entry=entry, stop=stop, meta=meta)


# ── 기본 공식 ────────────────────────────────────

def test_수량_공식():
    # 예산 10000×0.5% = 50, 손절폭 2.0 → 25주
    r = calculate(sig(), equity=10000, risk_per_trade_pct=0.5)
    assert r.quantity == 25
    assert r.risk_amount == pytest.approx(50.0)
    assert r.risk_pct == pytest.approx(0.5)
    assert r.notional == pytest.approx(2500.0)


def test_내림처리로_한도초과_방지():
    # 예산 50, 손절폭 3.0 → 16.67주 → 16주 (올림하면 한도 초과)
    r = calculate(sig(stop=97.0), equity=10000, risk_per_trade_pct=0.5)
    assert r.quantity == 16
    assert r.risk_amount <= 50.0


def test_계약승수_반영():
    # 금 선물: 손절폭 50 × 승수 100 = 5,000/계약
    r = calculate(sig(entry=2650.0, stop=2600.0),
                  equity=1_000_000, risk_per_trade_pct=0.5, multiplier=100)
    assert r.quantity == 1
    assert r.risk_amount == pytest.approx(5000.0)
    assert r.risk_pct == pytest.approx(0.5)


def test_증거금_계산():
    r = calculate(sig(), equity=10000, risk_per_trade_pct=0.5, margin_rate=0.05)
    assert r.required_margin == pytest.approx(r.notional * 0.05)


def test_숏방향도_동일():
    r = calculate(sig(entry=100.0, stop=102.0, side=Side.SHORT),
                  equity=10000, risk_per_trade_pct=0.5)
    assert r.quantity == 25


# ── 배수 ─────────────────────────────────────────

def test_고변동성_레짐에서_축소():
    base = calculate(sig(regime="LOW"), equity=10000, risk_per_trade_pct=0.5)
    high = calculate(sig(regime="HIGH"), equity=10000, risk_per_trade_pct=0.5)
    assert high.quantity == pytest.approx(base.quantity * 0.6)
    assert high.multipliers["regime"] == 0.6


def test_레짐_미확정이면_진입금지():
    r = calculate(sig(regime="UNKNOWN"), equity=10000, risk_per_trade_pct=0.5)
    assert not r.ok and "리스크 예산 0" in r.reason


def test_이벤트_배수_반영():
    r = calculate(sig(event_size_multiplier=0.5), equity=10000, risk_per_trade_pct=0.5)
    assert r.quantity == 12       # 25 × 0.5 = 12.5 → 내림


def test_배수는_중복적용():
    r = calculate(sig(regime="HIGH", event_size_multiplier=0.5),
                  equity=10000, risk_per_trade_pct=0.5)
    assert r.multipliers["total"] == pytest.approx(0.3)
    assert r.quantity == 7        # 25 × 0.3 = 7.5 → 내림


def test_배수는_1을_초과하지_못함():
    r = calculate(sig(event_size_multiplier=3.0), equity=10000, risk_per_trade_pct=0.5)
    assert r.quantity == 25       # 확대 불가


def test_레짐_무시옵션():
    r = calculate(sig(regime="HIGH"), equity=10000, risk_per_trade_pct=0.5,
                  apply_regime=False)
    assert r.quantity == 25


# ── 강도는 사이즈에 반영하지 않음 (설계) ─────────

def test_강도는_사이즈에_영향없음():
    """강도를 사이즈에 곱하면 거래당 리스크가 가변이 되어 한도가 무의미해진다."""
    weak = calculate(sig(strength=0.2), equity=10000, risk_per_trade_pct=0.5)
    strong = calculate(sig(strength=1.0), equity=10000, risk_per_trade_pct=0.5)
    assert weak.quantity == strong.quantity


# ── 거부 조건 ────────────────────────────────────

def test_손절없으면_사이징불가():
    s = Signal(symbol="GLD", side=Side.LONG, strength=1.0, entry=100.0, stop=None)
    r = calculate(s, equity=10000, risk_per_trade_pct=0.5)
    assert not r.ok and "손절가 미지정" in r.reason


def test_자본0이면_거부():
    assert not calculate(sig(), equity=0, risk_per_trade_pct=0.5).ok


def test_최소단위_미달이면_0():
    # 소액 계좌 + 큰 승수 → 1계약도 불가
    r = calculate(sig(entry=2650.0, stop=2600.0),
                  equity=10000, risk_per_trade_pct=0.5, multiplier=100)
    assert not r.ok and "최소 거래단위" in r.reason


def test_거래단위_반영():
    r = calculate(sig(), equity=10000, risk_per_trade_pct=0.5, lot_size=10)
    assert r.quantity == 20       # 25 → 10단위 내림


def test_승수_음수면_거부():
    assert not calculate(sig(), equity=10000, risk_per_trade_pct=0.5,
                         multiplier=0).ok


# ── 불변식 ───────────────────────────────────────

def test_리스크는_항상_한도이하():
    """무작위 조합에서 실제 리스크가 설정 한도를 넘지 않아야 한다."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        entry = float(rng.uniform(5, 3000))
        stop = entry * (1 - float(rng.uniform(0.005, 0.2)))
        equity = float(rng.uniform(5_000, 2_000_000))
        pct = float(rng.choice([0.25, 0.5, 1.0]))
        mult = float(rng.choice([1, 10, 100]))
        r = calculate(sig(entry=entry, stop=stop), equity=equity,
                      risk_per_trade_pct=pct, multiplier=mult)
        if r.ok:
            assert r.risk_pct <= pct + 1e-9, (entry, stop, equity, pct, mult)


# ── 최소 계좌자본 ────────────────────────────────

def test_최소계좌자본_계산():
    # 금 선물: 손절폭 50 × 승수 100 ÷ 0.5% = 100만 달러
    assert min_equity_for_one_lot(50.0, risk_per_trade_pct=0.5,
                                  multiplier=100) == pytest.approx(1_000_000)
    # 마이크로 금 선물(10온스)
    assert min_equity_for_one_lot(50.0, risk_per_trade_pct=0.5,
                                  multiplier=10) == pytest.approx(100_000)


def test_최소계좌자본_검증():
    with pytest.raises(ValueError):
        min_equity_for_one_lot(0, risk_per_trade_pct=0.5)
