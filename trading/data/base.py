"""
trading/data/base.py — 시세 데이터 공급자 인터페이스

yfinance(검증) / 유료 피드(실전) / 브로커 피드를 동일 인터페이스로 교체한다.
반환 DataFrame 규격: index=UTC tz-aware, columns=[open, high, low, close, volume]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Optional

REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]


class DataProviderBase(ABC):
    name: str = "base"

    @abstractmethod
    def ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ):
        """정규화된 OHLCV DataFrame 반환."""

    @abstractmethod
    def last_price(self, symbol: str) -> float:
        """최종가 조회."""


class DataQualityError(Exception):
    """데이터 품질 검증 실패 — 신호 생성을 중단시킨다(STALE_DATA)."""
