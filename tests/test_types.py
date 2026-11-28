"""신호·포지션 계약 테스트"""

import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trading.types import AccountState, Position, Side, Signal  # noqa: E402


def sig(**kw):
    base = dict(symbol="GLD", side=Side.LONG, strength=0.8, entry=200.0, stop=195.0)
    base.update(kw)
    return Signal(**base)


def test_리스크폭_손익비_계산():
    s = sig(target=210.0)
    assert s.risk_per_unit == 5.0
    assert s.rr_ratio == 2.0
    assert s.is_valid


def test_손절없는신호는_무효():
    s = sig(stop=None)
    assert not s.is_valid
    assert s.risk_per_unit is None


def test_롱신호_손절가_진입가이상이면_예외():
    with pytest.raises(ValueError, match="LONG"):
        sig(stop=205.0)


def test_숏신호_손절가_진입가이하이면_예외():
    with pytest.raises(ValueError, match="SHORT"):
        sig(side=Side.SHORT, stop=195.0)


def test_강도_범위검증():
    with pytest.raises(ValueError, match="strength"):
        sig(strength=1.5)


def test_포지션_미실현손익():
    p = Position(symbol="GLD", side=Side.LONG, quantity=10, avg_price=200.0)
    assert p.unrealized_pnl(205.0) == 50.0
    short = Position(symbol="USO", side=Side.SHORT, quantity=10, avg_price=80.0)
    assert short.unrealized_pnl(75.0) == 50.0


def test_포지션_선물승수_반영():
    p = Position(symbol="GC", side=Side.LONG, quantity=1, avg_price=2000.0)
    assert p.unrealized_pnl(2010.0, multiplier=100) == 1000.0


def test_증거금버퍼_계산():
    a = AccountState(equity=10000, cash=10000, margin_used=3000)
    assert a.margin_buffer_pct == 70.0
