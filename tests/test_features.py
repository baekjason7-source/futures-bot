"""피처 파이프라인 테스트"""

import numpy as np
import pandas as pd
import pytest

from trading.features import (
    DEFAULTS, FEATURE_COLUMNS, compute_features, required_bars,
)
from tests.test_data_quality import make_df


def test_모든_피처컬럼_생성():
    f = compute_features(make_df(n=400))
    missing = [c for c in FEATURE_COLUMNS if c not in f.columns]
    assert not missing, f"누락: {missing}"


def test_원본_불변():
    df = make_df(n=300)
    before = df.copy()
    compute_features(df)
    pd.testing.assert_frame_equal(df, before)


def test_OHLCV_보존():
    df = make_df(n=300)
    f = compute_features(df)
    for c in ("open", "high", "low", "close", "volume"):
        pd.testing.assert_series_equal(f[c], df[c])


def test_필요봉수_계산():
    assert required_bars() >= DEFAULTS["donchian_period"]
    assert required_bars({"ma_slow": 400}) >= 400


def test_필요봉수_충족시_결측없음():
    n = required_bars() + 300
    f = compute_features(make_df(n=n), dropna=True)
    assert len(f) > 0
    core = [c for c in FEATURE_COLUMNS if c != "regime"]
    assert not f[core].isna().to_numpy().any()


def test_dropna_시_워밍업제거():
    f = compute_features(make_df(n=500), dropna=True)
    assert len(f) < 500


def test_파라미터_덮어쓰기():
    df = make_df(n=400)
    a = compute_features(df, {"donchian_period": 20})
    b = compute_features(df, {"donchian_period": 55})
    # 특정 봉에서는 20봉·55봉 최고가가 우연히 같을 수 있으므로 전 구간으로 비교한다
    assert not a["dc_upper"].equals(b["dc_upper"])
    assert a["dc_upper"].notna().sum() > b["dc_upper"].notna().sum()


def test_피처_룩어헤드_없음():
    """파이프라인 전체에 대해 절단 불변성을 검증한다."""
    df = make_df(n=500, seed=11)
    full = compute_features(df)
    check = ["atr", "adx", "rsi", "bb_upper", "dc_upper", "realized_vol", "regime"]
    for k in (350, 420, 490):
        cut = compute_features(df.iloc[:k])
        for c in check:
            fv, cv = full[c].iloc[k - 1], cut[c].iloc[-1]
            if isinstance(fv, str):
                assert fv == cv, f"{c} @ {k}"
            else:
                assert cv == pytest.approx(fv), f"{c} @ {k}"


def test_데이터부족시_예외없이_NaN():
    f = compute_features(make_df(n=30))
    assert len(f) == 30
    assert f["dc_upper"].isna().all()


# ── 지표 파라미터 전달 ───────────────────────────

def test_지표파라미터_수집():
    """전략 설정의 지표 파라미터가 피처 계산에 전달되어야 한다.

    과거 이 연결이 없어 donchian_period·bb_std 를 바꿔도 백테스트 결과가
    전혀 변하지 않는 버그가 있었다(민감도 분석에서 발견).
    """
    import config.settings as cs
    from trading.features import feature_params_from

    fp = feature_params_from(cs.load())
    assert fp["donchian_period"] == 55
    assert fp["adx_period"] == 14


def test_지표파라미터_충돌시_예외():
    import copy

    import config.settings as cs
    from trading.features import FeatureParamConflict, feature_params_from

    st = cs.load()
    sc = st.strategies["mean_reversion"]
    st.strategies["mean_reversion"] = type(sc)(
        name=sc.name, enabled=True, weight=0.0,
        params={**sc.params, "adx_period": 99},     # trend_breakout 은 14
    )
    with pytest.raises(FeatureParamConflict, match="adx_period"):
        feature_params_from(st)


def test_파라미터가_실제_지표를_바꾼다():
    df = make_df(n=400)
    a = compute_features(df, {"bb_std": 1.0})
    b = compute_features(df, {"bb_std": 3.0})
    assert not a["bb_upper"].equals(b["bb_upper"])
    assert a["bb_upper"].iloc[-1] < b["bb_upper"].iloc[-1]
