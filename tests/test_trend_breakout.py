"""S1 추세추종 전략 테스트"""

from datetime import datetime, timezone

import numpy as np
import pytest

from trading.signals.trend_breakout import ADX_FULL_STRENGTH_SPAN, TrendBreakout
from trading.types import AccountState, Context, Side
from tests.factories import feat_frame

PARAMS = {"donchian_period": 55, "adx_period": 14, "adx_min": 25, "atr_stop_mult": 2.5}


def ctx():
    return Context(now=datetime(2026, 1, 1, tzinfo=timezone.utc),
                   account=AccountState(equity=10000, cash=10000))


def strat(**over):
    return TrendBreakout(params={**PARAMS, **over}, weight=0.6)


# ── 진입 ─────────────────────────────────────────

def test_상단돌파시_롱신호():
    df = feat_frame(close=110.0, dc_upper=105.0, adx=35.0, plus_di=30, minus_di=10)
    s = strat().generate("GLD", df, ctx())
    assert s is not None
    assert s.side is Side.LONG
    assert s.entry == 110.0
    assert s.stop == pytest.approx(110.0 - 2.5 * 2.0)     # ATR 2.0 × 2.5
    assert s.target is None, "추세추종은 목표가 없이 트레일링으로 운용"
    assert s.meta["trailing_stop"] is True


def test_하단이탈시_숏신호():
    df = feat_frame(close=90.0, dc_lower=95.0, adx=35.0, plus_di=10, minus_di=30)
    s = strat().generate("USO", df, ctx())
    assert s is not None and s.side is Side.SHORT
    assert s.stop == pytest.approx(90.0 + 2.5 * 2.0)


# ── 차단 조건 ────────────────────────────────────

def test_ADX_미달이면_신호없음():
    df = feat_frame(close=110.0, dc_upper=105.0, adx=20.0)
    assert strat().generate("GLD", df, ctx()) is None


def test_돌파없으면_신호없음():
    df = feat_frame(close=100.0, dc_upper=105.0, dc_lower=95.0, adx=40.0)
    assert strat().generate("GLD", df, ctx()) is None


def test_DI방향_불일치시_신호없음():
    """상단 돌파했으나 -DI 가 더 크면 추세 방향이 반대 — 진입하지 않는다."""
    df = feat_frame(close=110.0, dc_upper=105.0, adx=35.0, plus_di=10, minus_di=30)
    assert strat().generate("GLD", df, ctx()) is None


def test_ATR_0이면_신호없음():
    df = feat_frame(close=110.0, dc_upper=105.0, adx=35.0, atr=0.0)
    assert strat().generate("GLD", df, ctx()) is None


def test_워밍업_NaN이면_신호없음():
    df = feat_frame(close=110.0, dc_upper=np.nan, adx=35.0)
    assert strat().generate("GLD", df, ctx()) is None


def test_봉수부족시_신호없음():
    df = feat_frame(n=30, close=110.0, dc_upper=105.0, adx=35.0)
    assert strat().generate("GLD", df, ctx()) is None


def test_손절가_음수면_신호없음():
    """저가 자산에서 ATR 이 과도하면 손절가가 0 이하가 될 수 있다."""
    df = feat_frame(close=3.0, dc_upper=2.0, adx=35.0, atr=5.0)
    assert strat().generate("GLD", df, ctx()) is None


def test_피처컬럼_누락시_예외():
    df = feat_frame(close=110.0, dc_upper=105.0, adx=35.0).drop(columns=["adx"])
    with pytest.raises(KeyError, match="피처 컬럼 누락"):
        strat().generate("GLD", df, ctx())


# ── 강도 ─────────────────────────────────────────

def test_강도는_ADX초과폭에_비례():
    weak = strat().generate("GLD", feat_frame(
        close=110.0, dc_upper=105.0, adx=30.0), ctx())
    strong = strat().generate("GLD", feat_frame(
        close=110.0, dc_upper=105.0, adx=45.0), ctx())
    assert weak.strength < strong.strength
    assert weak.strength == pytest.approx(5 / ADX_FULL_STRENGTH_SPAN)


def test_강도_상한_1():
    s = strat().generate("GLD", feat_frame(
        close=110.0, dc_upper=105.0, adx=95.0), ctx())
    assert s.strength == 1.0


def test_강도_하한():
    s = strat().generate("GLD", feat_frame(
        close=110.0, dc_upper=105.0, adx=25.0001), ctx())
    assert s.strength == pytest.approx(0.2)


def test_사유에_근거_포함():
    s = strat().generate("GLD", feat_frame(
        close=110.0, dc_upper=105.0, adx=35.0), ctx())
    assert "Donchian" in s.reason and "ADX" in s.reason


def test_필요봉수():
    assert strat().required_bars() == 56
    assert strat(donchian_period=100).required_bars() == 101
