"""
trading/features/cot.py — COT 지수 및 가격 시계열 정렬

COT 지수 (Williams COT Index)
    index = (net - min(net, N주)) / (max(net, N주) - min(net, N주)) × 100

    순포지션의 절대 수준은 비교 불가하다. 상품 대부분에서 상업 세력은
    구조적으로 순매도다(생산자 헤지). 따라서 '자기 과거 범위 내 상대 위치'
    로만 극단을 판정한다.

공시 지연 정렬
    보고 기준일(화요일) + PUBLICATION_LAG_DAYS 이후 첫 거래일부터 사용한다.
    merge_asof(direction="backward") 로 일별 가격 인덱스에 붙인다.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from trading.data.cot import PUBLICATION_LAG_DAYS

DEFAULT_LOOKBACK_WEEKS = 156      # 사전등록 고정값 (3년)


def cot_index(net: pd.Series, lookback_weeks: int = DEFAULT_LOOKBACK_WEEKS) -> pd.Series:
    """순포지션의 롤링 범위 내 상대 위치(0~100). 워밍업 구간은 NaN."""
    if lookback_weeks < 10:
        raise ValueError("lookback_weeks 는 10 이상이어야 합니다")
    lo = net.rolling(lookback_weeks, min_periods=lookback_weeks).min()
    hi = net.rolling(lookback_weeks, min_periods=lookback_weeks).max()
    span = (hi - lo).replace(0, np.nan)
    return ((net - lo) / span * 100).clip(0, 100)


def build_weekly(
    cot: pd.DataFrame, lookback_weeks: int = DEFAULT_LOOKBACK_WEEKS
) -> pd.DataFrame:
    """주간 COT 프레임에 지수 컬럼과 사용 가능 시점(effective_date)을 추가한다."""
    out = cot.copy()
    out["comm_index"] = cot_index(out["comm_net"], lookback_weeks)
    out["noncomm_index"] = cot_index(out["noncomm_net"], lookback_weeks)
    out["noncomm_net_pct_oi"] = out["noncomm_net"] / out["open_interest"].replace(0, np.nan)
    out["effective_date"] = out.index + pd.Timedelta(days=PUBLICATION_LAG_DAYS)
    return out


def align_to_prices(
    weekly: pd.DataFrame,
    price_index: pd.DatetimeIndex,
    *,
    columns: Optional[list] = None,
) -> pd.DataFrame:
    """주간 COT 를 일별 가격 인덱스에 정렬한다(공시 지연 반영).

    각 거래일에는 '그 날까지 이미 공시된' 가장 최근 보고서만 붙는다.
    """
    cols = columns or ["comm_index", "noncomm_index", "comm_net",
                       "noncomm_net", "noncomm_net_pct_oi", "open_interest"]
    left = pd.DataFrame(index=pd.DatetimeIndex(price_index)).reset_index()
    left.columns = ["date"]

    right = weekly.reset_index()[["effective_date", "report_date"] + cols]
    right = right.sort_values("effective_date")

    merged = pd.merge_asof(
        left.sort_values("date"), right,
        left_on="date", right_on="effective_date",
        direction="backward",
    )
    merged = merged.set_index("date")
    merged.index.name = None
    merged["cot_age_days"] = (merged.index - merged["report_date"]).dt.days
    return merged


def assert_no_lookahead(aligned: pd.DataFrame) -> None:
    """정렬 결과가 공시 지연을 위반하지 않는지 검증한다."""
    valid = aligned.dropna(subset=["report_date"])
    if valid.empty:
        return
    age = (valid.index - valid["report_date"]).dt.days
    if (age < PUBLICATION_LAG_DAYS).any():
        worst = int(age.min())
        raise AssertionError(
            f"공시 지연 위반: 보고 기준일로부터 {worst}일 된 데이터가 사용됨 "
            f"(최소 {PUBLICATION_LAG_DAYS}일 필요)"
        )
