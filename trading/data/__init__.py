"""
trading/data — 시세 데이터 레이어

사용 예
    from trading.data import get_provider, load_ohlcv
    df = load_ohlcv("GLD", "1d")          # 수집 + 정규화 + 품질검증
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import pandas as pd

from trading.data.base import DataProviderBase, DataQualityError
from trading.data.quality import QualityPolicy, QualityReport, assert_ok, validate

log = logging.getLogger(__name__)

_PROVIDERS = {}


def get_provider(name: str = "yfinance", **kwargs) -> DataProviderBase:
    """공급자 팩토리. 설정의 DATA_PROVIDER 값으로 교체한다."""
    name = (name or "yfinance").lower()
    key = name + ("_tr" if kwargs.get("total_return") else "")
    if key in _PROVIDERS:
        return _PROVIDERS[key]

    if name == "yfinance":
        from trading.data.yfinance_provider import YFinanceProvider
        p: DataProviderBase = YFinanceProvider(**kwargs)
    elif name == "csv":
        from trading.data.csv_provider import CsvProvider
        p = CsvProvider(**kwargs)
    else:
        raise DataQualityError(
            f"지원하지 않는 공급자: {name} (사용 가능: yfinance, csv)"
        )
    _PROVIDERS[key] = p
    return p


def load_ohlcv(
    symbol: str,
    timeframe: str = "1d",
    *,
    provider: str | DataProviderBase = "yfinance",
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
    policy: Optional[QualityPolicy] = None,
    strict: bool = True,
    now: Optional[datetime] = None,
) -> tuple[pd.DataFrame, QualityReport]:
    """수집 → 정규화 → 품질검증을 한 번에 수행한다.

    strict=True  : ERROR 발생 시 예외 (실거래·페이퍼 경로)
    strict=False : 리포트만 반환 (조사·백테스트 경로)
    """
    p = provider if isinstance(provider, DataProviderBase) else get_provider(provider)
    df = p.ohlcv(symbol, timeframe, start=start, end=end)
    report = validate(df, symbol, timeframe, policy=policy, now=now)

    for f in report.warnings:
        log.warning("%s %s", symbol, f)
    for f in report.errors:
        log.error("%s %s", symbol, f)

    if strict:
        assert_ok(report)
    return df, report


__all__ = [
    "DataProviderBase", "DataQualityError",
    "QualityPolicy", "QualityReport",
    "get_provider", "load_ohlcv", "validate", "assert_ok",
]
