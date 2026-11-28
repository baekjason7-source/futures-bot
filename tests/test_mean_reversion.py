"""S2 평균회귀 전략 테스트"""

from datetime import datetime, timezone

import numpy as np
import pytest

from trading.signals.mean_reversion import MIN_RR, STOP_ATR_MULT, MeanReversion
from trading.types import AccountState, Context, Side
from tests.factories import feat_frame

PARAMS = {"bb_period": 20, "bb_std": 2.0, "rsi_period": 14, "rsi_oversold": 30}


def ctx():
    return Context(now=datetime(2026, 1, 1, tzinfo=timezone.utc),
                   account=AccountState(equity=10000, cash=10000))


def strat(**over):
    return MeanReversion(params={**PARAMS, **over}, weight=0.4)


# ── 진입 ─────────────────────────────────────────

def test_하단이탈_과매도_저변동성에서_롱():
    df = feat_frame(close=95.0, bb_lower=96.0, bb_mid=100.0, rsi=25.0,
                    regime="LOW", atr=2.0)
    s = strat().generate("GLD", df, ctx())
    assert s is not None and s.side is Side.LONG
    assert s.stop == pytest.approx(95.0 - STOP_ATR_MULT * 2.0)
    assert s.target == pytest.approx(100.0), "목표는 볼린저 중심선"
    assert s.rr_ratio == pytest.approx(5.0 / 4.0)


def test_상단이탈_과매수에서_숏():
    df = feat_frame(close=105.0, bb_upper=104.0, bb_mid=100.0, rsi=75.0,
                    regime="LOW", atr=2.0)
    s = strat().generate("GLD", df, ctx())
    assert s is not None and s.side is Side.SHORT
    assert s.stop == pytest.approx(105.0 + 4.0)
    assert s.target == pytest.approx(100.0)


# ── 레짐 제한 (핵심 설계) ────────────────────────

@pytest.mark.parametrize("regime", ["NORMAL", "HIGH", "UNKNOWN"])
def test_저변동성_외_레짐에서는_차단(regime):
    df = feat_frame(close=95.0, bb_lower=96.0, bb_mid=100.0, rsi=25.0,
                    regime=regime)
    assert strat().generate("GLD", df, ctx()) is None


def test_저변동성에서만_허용됨을_확인():
    kw = dict(close=95.0, bb_lower=96.0, bb_mid=100.0, rsi=25.0)
    assert strat().generate("GLD", feat_frame(regime="LOW", **kw), ctx()) is not None
    assert strat().generate("GLD", feat_frame(regime="HIGH", **kw), ctx()) is None


# ── 차단 조건 ────────────────────────────────────

def test_RSI_과매도_미달이면_신호없음():
    df = feat_frame(close=95.0, bb_lower=96.0, rsi=35.0, regime="LOW")
    assert strat().generate("GLD", df, ctx()) is None


def test_밴드내부면_신호없음():
    df = feat_frame(close=99.0, bb_lower=96.0, rsi=25.0, regime="LOW")
    assert strat().generate("GLD", df, ctx()) is None


def test_손익비_미달이면_신호없음():
    """손절폭 대비 목표폭이 1.0 미만이면 기대값 확보가 어렵다."""
    # 손절폭 = 2×ATR = 8.0, 목표폭 = 2.0 → RR 0.25
    df = feat_frame(close=95.0, bb_lower=96.0, bb_mid=97.0, rsi=25.0,
                    regime="LOW", atr=4.0)
    assert strat().generate("GLD", df, ctx()) is None


def test_손익비_경계값_통과():
    # 손절폭 = 2×1.0 = 2.0, 목표폭 = 2.5 → RR 1.25
    df = feat_frame(close=95.0, bb_lower=96.0, bb_mid=97.5, rsi=25.0,
                    regime="LOW", atr=1.0)
    s = strat().generate("GLD", df, ctx())
    assert s is not None and s.rr_ratio >= MIN_RR


def test_중심선이_역방향이면_신호없음():
    """이미 중심선을 넘어섰으면 회귀 여지가 없다."""
    df = feat_frame(close=95.0, bb_lower=96.0, bb_mid=94.0, rsi=25.0,
                    regime="LOW")
    assert strat().generate("GLD", df, ctx()) is None


def test_ATR_0이면_신호없음():
    df = feat_frame(close=95.0, bb_lower=96.0, rsi=25.0, regime="LOW", atr=0.0)
    assert strat().generate("GLD", df, ctx()) is None


def test_워밍업_NaN이면_신호없음():
    df = feat_frame(close=95.0, bb_lower=np.nan, rsi=25.0, regime="LOW")
    assert strat().generate("GLD", df, ctx()) is None


def test_피처컬럼_누락시_예외():
    df = feat_frame(regime="LOW").drop(columns=["rsi"])
    with pytest.raises(KeyError, match="피처 컬럼 누락"):
        strat().generate("GLD", df, ctx())


# ── 강도 ─────────────────────────────────────────

def test_강도는_RSI_이탈폭에_비례():
    a = strat().generate("GLD", feat_frame(
        close=95.0, bb_lower=96.0, bb_mid=100.0, rsi=29.0, regime="LOW"), ctx())
    b = strat().generate("GLD", feat_frame(
        close=95.0, bb_lower=96.0, bb_mid=100.0, rsi=10.0, regime="LOW"), ctx())
    assert a.strength < b.strength


def test_강도_범위():
    s = strat().generate("GLD", feat_frame(
        close=95.0, bb_lower=96.0, bb_mid=100.0, rsi=1.0, regime="LOW"), ctx())
    assert 0 < s.strength <= 1.0


def test_사유에_레짐_포함():
    s = strat().generate("GLD", feat_frame(
        close=95.0, bb_lower=96.0, bb_mid=100.0, rsi=25.0, regime="LOW"), ctx())
    assert "LOW" in s.reason and "손익비" in s.reason
