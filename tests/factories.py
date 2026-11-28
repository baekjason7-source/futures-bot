"""테스트용 피처 프레임 생성기

전략은 마지막 봉의 피처값만 읽으므로, 가격에서 지표를 계산하는 대신
피처 컬럼을 직접 구성해 조건을 정밀하게 재현한다.
"""

from __future__ import annotations

import pandas as pd

BASE = {
    "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000.0,
    "tr": 2.0, "atr": 2.0, "atr_pct": 0.02,
    "adx": 30.0, "plus_di": 30.0, "minus_di": 10.0,
    "rsi": 50.0,
    "bb_mid": 100.0, "bb_upper": 104.0, "bb_lower": 96.0,
    "bb_width": 0.08, "bb_pos": 0.5,
    "dc_upper": 105.0, "dc_lower": 95.0, "dc_mid": 100.0,
    "ma_fast": 100.0, "ma_slow": 100.0,
    "log_ret": 0.0, "realized_vol": 0.15, "vol_pct": 0.2,
    "regime": "LOW",
}


def feat_frame(n: int = 200, **last) -> pd.DataFrame:
    """n봉 피처 프레임. last 로 마지막 봉 값을 덮어쓴다."""
    idx = pd.bdate_range("2025-01-01", periods=n, tz="UTC")
    df = pd.DataFrame([BASE] * n, index=idx)
    for k, v in last.items():
        if k not in df.columns:
            raise KeyError(f"알 수 없는 컬럼: {k}")
        df.iloc[-1, df.columns.get_loc(k)] = v
    return df
