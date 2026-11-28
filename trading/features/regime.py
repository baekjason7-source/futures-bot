"""
trading/features/regime.py — 변동성 레짐 판정

평균회귀 전략은 저변동성 구간에서만 유효하다.
고변동성 구간(추세 분출·패닉)에서 평균회귀 진입은 손실이 누적되므로
레짐으로 전략 적용 구간을 분리한다.

판정 방식
  실현변동성의 '과거 구간 내 백분위'를 사용한다.
  절대 임계값(예: 연 20%)은 자산·시대별로 기준이 달라 적용이 어렵다.
  백분위는 현재 봉까지의 데이터만 사용하므로 룩어헤드가 없다.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

import pandas as pd

from trading.features.indicators import realized_vol


class Regime(str, Enum):
    LOW = "LOW"          # 저변동성 — 평균회귀 유효
    NORMAL = "NORMAL"
    HIGH = "HIGH"        # 고변동성 — 평균회귀 차단, 추세추종 우위
    UNKNOWN = "UNKNOWN"  # 워밍업 구간


def vol_percentile(
    close: pd.Series,
    *,
    vol_period: int = 20,
    lookback: int = 252,
) -> pd.Series:
    """실현변동성의 과거 lookback 구간 내 백분위(0~1).

    롤링 윈도는 현재 봉까지만 포함하므로 미래 정보가 섞이지 않는다.
    """
    rv = realized_vol(close, vol_period)
    return rv.rolling(lookback, min_periods=max(vol_period * 2, 40)).rank(pct=True)


def classify(
    close: pd.Series,
    *,
    vol_period: int = 20,
    lookback: int = 252,
    low_pct: float = 0.33,
    high_pct: float = 0.67,
) -> pd.Series:
    """봉별 레짐 시계열을 반환한다."""
    if not 0 < low_pct < high_pct < 1:
        raise ValueError("low_pct < high_pct 이며 둘 다 0~1 범위여야 합니다")

    pct = vol_percentile(close, vol_period=vol_period, lookback=lookback)

    out = pd.Series(Regime.UNKNOWN.value, index=close.index, dtype="object")
    out = out.mask(pct <= low_pct, Regime.LOW.value)
    out = out.mask((pct > low_pct) & (pct < high_pct), Regime.NORMAL.value)
    out = out.mask(pct >= high_pct, Regime.HIGH.value)
    out = out.where(pct.notna(), Regime.UNKNOWN.value)
    return out


def current(
    close: pd.Series,
    **kwargs,
) -> Regime:
    """최신 봉의 레짐."""
    s = classify(close, **kwargs)
    if s.empty:
        return Regime.UNKNOWN
    return Regime(s.iloc[-1])


def allows_mean_reversion(regime: Regime | str) -> bool:
    """평균회귀 전략 허용 여부. UNKNOWN 은 보수적으로 차단한다."""
    r = Regime(regime) if isinstance(regime, str) else regime
    return r is Regime.LOW


def size_multiplier(regime: Regime | str) -> float:
    """레짐별 포지션 크기 조정 배수.

    고변동성 구간에서는 동일 리스크% 라도 실제 손실 분산이 커지므로
    포지션을 축소한다.
    """
    r = Regime(regime) if isinstance(regime, str) else regime
    return {
        Regime.LOW: 1.0,
        Regime.NORMAL: 1.0,
        Regime.HIGH: 0.6,
        Regime.UNKNOWN: 0.0,
    }[r]
