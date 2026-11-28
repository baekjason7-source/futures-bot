"""변동성 레짐 판정 테스트"""

import numpy as np
import pandas as pd
import pytest

from trading.features.regime import (
    Regime, allows_mean_reversion, classify, current, size_multiplier, vol_percentile,
)
from tests.test_data_quality import make_df


def test_레짐_값_집합():
    s = classify(make_df(n=500)["close"])
    assert set(s.unique()) <= {r.value for r in Regime}


def test_워밍업구간은_UNKNOWN():
    s = classify(make_df(n=500)["close"])
    assert s.iloc[0] == Regime.UNKNOWN.value
    assert s.iloc[:39].eq(Regime.UNKNOWN.value).all()


def test_백분위_0에서1():
    p = vol_percentile(make_df(n=500)["close"]).dropna()
    assert p.between(0, 1).all()


def test_변동성_급증시_HIGH로_전환():
    """저변동 구간 뒤 고변동 구간을 붙이면 레짐이 HIGH 로 바뀐다."""
    rng = np.random.default_rng(0)
    calm = 100 + np.cumsum(rng.normal(0, 0.2, 300))
    wild = calm[-1] + np.cumsum(rng.normal(0, 4.0, 60))
    close = pd.Series(
        np.concatenate([calm, wild]),
        index=pd.bdate_range("2024-01-01", periods=360, tz="UTC"),
    )
    s = classify(close, lookback=252)
    assert s.iloc[-1] == Regime.HIGH.value
    assert s.iloc[290] in (Regime.LOW.value, Regime.NORMAL.value)


def test_평균회귀_허용은_저변동성만():
    assert allows_mean_reversion(Regime.LOW)
    assert not allows_mean_reversion(Regime.NORMAL)
    assert not allows_mean_reversion(Regime.HIGH)
    assert not allows_mean_reversion(Regime.UNKNOWN), "워밍업은 보수적으로 차단"
    assert allows_mean_reversion("LOW")


def test_레짐별_사이즈배수():
    assert size_multiplier(Regime.LOW) == 1.0
    assert size_multiplier(Regime.HIGH) == 0.6
    assert size_multiplier(Regime.UNKNOWN) == 0.0, "레짐 미확정 시 진입 금지"


def test_임계값_검증():
    with pytest.raises(ValueError, match="low_pct"):
        classify(make_df(n=300)["close"], low_pct=0.8, high_pct=0.3)


def test_current_최신봉_반환():
    close = make_df(n=500)["close"]
    assert current(close) == Regime(classify(close).iloc[-1])


def test_레짐_룩어헤드_없음():
    close = make_df(n=500, seed=3)["close"]
    full = classify(close)
    for k in (300, 400, 480):
        assert classify(close.iloc[:k]).iloc[-1] == full.iloc[k - 1]
