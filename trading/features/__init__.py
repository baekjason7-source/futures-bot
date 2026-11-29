"""
trading/features — 피처 계산 레이어

사용 예
    from trading.features import compute_features, required_bars
    feat = compute_features(df)            # 지표 컬럼이 추가된 DataFrame
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd

from trading.features import indicators as ind
from trading.features.regime import (
    Regime, allows_mean_reversion, classify, current, size_multiplier, vol_percentile,
)

# 기본 파라미터 — config 의 전략 params 로 덮어쓸 수 있다
DEFAULTS: Dict[str, Any] = {
    "atr_period": 14,
    "adx_period": 14,
    "rsi_period": 14,
    "bb_period": 20,
    "bb_std": 2.0,
    "donchian_period": 55,
    "vol_period": 20,
    "regime_lookback": 252,
    "ma_fast": 20,
    "ma_slow": 100,
}

FEATURE_COLUMNS = [
    "atr", "atr_pct", "tr",
    "adx", "plus_di", "minus_di",
    "rsi",
    "bb_mid", "bb_upper", "bb_lower", "bb_width", "bb_pos",
    "dc_upper", "dc_lower", "dc_mid",
    "ma_fast", "ma_slow",
    "log_ret", "realized_vol", "vol_pct", "regime",
]


# 지표 계산에 쓰이는 파라미터 — 전략 설정에서 이 키들을 수집해 피처에 전달한다.
FEATURE_PARAM_KEYS = (
    "atr_period", "adx_period", "rsi_period",
    "bb_period", "bb_std", "donchian_period",
    "vol_period", "regime_lookback", "ma_fast", "ma_slow",
)


class FeatureParamConflict(ValueError):
    """두 전략이 같은 지표 파라미터에 다른 값을 지정한 경우."""


def feature_params_from(settings) -> Dict[str, Any]:
    """활성 전략들의 지표 파라미터를 병합한다.

    같은 키에 서로 다른 값을 지정하면 하나의 지표 컬럼으로 두 전략을 모두
    만족시킬 수 없으므로 예외를 발생시킨다. 조용히 한쪽을 버리면
    설정값이 무시되는 것을 알 수 없다.
    """
    merged: Dict[str, Any] = {}
    origin: Dict[str, str] = {}
    for st in settings.active_strategies:
        for k, v in (st.params or {}).items():
            if k not in FEATURE_PARAM_KEYS:
                continue
            if k in merged and merged[k] != v:
                raise FeatureParamConflict(
                    f"지표 파라미터 '{k}' 충돌: "
                    f"{origin[k]}={merged[k]} vs {st.name}={v}"
                )
            merged[k], origin[k] = v, st.name
    return merged


def required_bars(params: Optional[Dict[str, Any]] = None) -> int:
    """모든 지표가 값을 갖기 위해 필요한 최소 봉 개수."""
    p = {**DEFAULTS, **(params or {})}
    return max(
        p["donchian_period"] + 1,
        p["ma_slow"],
        p["vol_period"] * 2 + 40,
        p["atr_period"] * 3,
    )


def compute_features(
    df: pd.DataFrame,
    params: Optional[Dict[str, Any]] = None,
    *,
    dropna: bool = False,
) -> pd.DataFrame:
    """OHLCV 에 지표 컬럼을 추가한다.

    원본 df 는 변경하지 않는다. 워밍업 구간은 NaN 으로 남기며,
    dropna=True 시 지표가 모두 확정된 구간만 반환한다.
    """
    p = {**DEFAULTS, **(params or {})}
    out = df.copy()

    out["tr"] = ind.true_range(out)
    out["atr"] = ind.atr(out, p["atr_period"])
    out["atr_pct"] = out["atr"] / out["close"]

    adx_df = ind.adx(out, p["adx_period"])
    out[["adx", "plus_di", "minus_di"]] = adx_df[["adx", "plus_di", "minus_di"]]

    out["rsi"] = ind.rsi(out["close"], p["rsi_period"])

    bb = ind.bollinger(out["close"], p["bb_period"], p["bb_std"])
    out[bb.columns.tolist()] = bb

    dc = ind.donchian(out, p["donchian_period"], exclude_current=True)
    out[dc.columns.tolist()] = dc

    out["ma_fast"] = ind.sma(out["close"], p["ma_fast"])
    out["ma_slow"] = ind.sma(out["close"], p["ma_slow"])

    out["log_ret"] = ind.log_return(out["close"])
    out["realized_vol"] = ind.realized_vol(out["close"], p["vol_period"])
    out["vol_pct"] = vol_percentile(
        out["close"], vol_period=p["vol_period"], lookback=p["regime_lookback"]
    )
    out["regime"] = classify(
        out["close"], vol_period=p["vol_period"], lookback=p["regime_lookback"]
    )

    if dropna:
        core = [c for c in FEATURE_COLUMNS if c != "regime"]
        out = out.dropna(subset=core)
    return out


__all__ = [
    "compute_features", "required_bars", "DEFAULTS", "FEATURE_COLUMNS",
    "feature_params_from", "FEATURE_PARAM_KEYS", "FeatureParamConflict",
    "indicators", "Regime", "classify", "current", "vol_percentile",
    "allows_mean_reversion", "size_multiplier",
]
