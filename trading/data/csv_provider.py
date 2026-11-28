"""
trading/data/csv_provider.py — 로컬 CSV 공급자

용도
  - 오프라인 백테스트 (유료 피드에서 내려받은 파일)
  - 네트워크 없는 환경의 테스트
  - 공급자 간 결과 비교 검증

파일 위치: data/raw/{SYMBOL}_{TIMEFRAME}.csv
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from trading.data.base import DataProviderBase, DataQualityError
from trading.data.normalize import normalize

RAW_DIR = Path("data/raw")


def _utc(ts) -> pd.Timestamp:
    """tz 유무와 무관하게 UTC Timestamp 로 변환한다."""
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")


class CsvProvider(DataProviderBase):
    name = "csv"

    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root or RAW_DIR)

    def _file(self, symbol: str, timeframe: str) -> Path:
        safe = symbol.replace("/", "_").replace("=", "_")
        return self.root / f"{safe}_{timeframe}.csv"

    def ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> pd.DataFrame:
        p = self._file(symbol, timeframe)
        if not p.exists():
            raise DataQualityError(f"CSV 파일이 없습니다: {p}")
        df = normalize(pd.read_csv(p))
        if start is not None:
            df = df[df.index >= _utc(start)]
        if end is not None:
            df = df[df.index <= _utc(end)]
        return df

    def last_price(self, symbol: str) -> float:
        df = self.ohlcv(symbol)
        if df.empty:
            raise DataQualityError(f"{symbol}: 데이터 없음")
        return float(df["close"].iloc[-1])
