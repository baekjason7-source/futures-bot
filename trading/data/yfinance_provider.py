"""
trading/data/yfinance_provider.py — yfinance 공급자 (검증 단계용)

제약 (실거래 전 유료 피드 교체 필요)
  - 15~20분 지연 시세
  - 분봉 조회 기간 제한 (1m: 7일, 그 외 60일)
  - 무상 서비스로 가용성 보장 없음
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd

from trading.data import cache
from trading.data.base import DataProviderBase, DataQualityError
from trading.data.normalize import normalize

log = logging.getLogger(__name__)

# 내부 타임프레임 → yfinance interval
INTERVAL = {
    "1m": "1m", "5m": "5m", "15m": "15m",
    "1h": "1h", "4h": "1h",   # 4h 는 1h 를 리샘플링
    "1d": "1d",
}

# yfinance 분봉 조회 기간 상한
MAX_LOOKBACK = {
    "1m": timedelta(days=7),
    "5m": timedelta(days=59),
    "15m": timedelta(days=59),
    "1h": timedelta(days=729),
}

RETRY = 3
BACKOFF_SEC = 2


class YFinanceProvider(DataProviderBase):
    name = "yfinance"

    def __init__(self, use_cache: bool = True, cache_root=None,
                 total_return: bool = False) -> None:
        self.use_cache = use_cache
        self.cache_root = cache_root
        # total_return=True 면 수정종가(배당·분할 반영)를 종가로 사용한다.
        # 주식·채권 ETF 는 배당이 연 1~4% 라 가격만 쓰면 수익률이 과소평가된다.
        # 특히 배당이 높은 저변동성 섹터가 체계적으로 불리하게 측정된다.
        self.total_return = total_return

    # ── 공개 API ─────────────────────────────────
    def ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> pd.DataFrame:
        if timeframe not in INTERVAL:
            raise DataQualityError(f"지원하지 않는 타임프레임: {timeframe}")

        tf_key = f"{timeframe}_tr" if self.total_return else timeframe
        if self.use_cache and start is None and end is None:
            cached = cache.read(symbol, tf_key, root=self.cache_root)
            if cached is not None and not cached.empty:
                log.debug("캐시 사용: %s %s (%d봉)", symbol, timeframe, len(cached))
                return cached

        start = self._clamp_start(timeframe, start)
        df = self._download(symbol, timeframe, start, end)
        df = normalize(df, prefer_adjusted=self.total_return)

        if timeframe == "4h":
            df = self.resample(df, "4h")

        if df.empty:
            raise DataQualityError(f"{symbol} {timeframe}: 수집 결과가 비어 있습니다")

        if self.use_cache:
            cache.write(symbol, tf_key, df, root=self.cache_root)
        return df

    def last_price(self, symbol: str) -> float:
        df = self.ohlcv(symbol, "1d")
        if df.empty:
            raise DataQualityError(f"{symbol}: 가격 조회 실패")
        return float(df["close"].iloc[-1])

    # ── 내부 ─────────────────────────────────────
    def _clamp_start(self, timeframe: str, start: Optional[datetime]) -> Optional[datetime]:
        """분봉 조회 기간 상한을 넘기면 자동으로 잘라낸다."""
        cap = MAX_LOOKBACK.get(INTERVAL[timeframe])
        if cap is None or start is None:
            return start
        earliest = datetime.now(timezone.utc) - cap
        if start < earliest:
            log.warning(
                "%s 봉은 %s 이전 조회 불가 — 시작일을 조정합니다",
                timeframe, earliest.date(),
            )
            return earliest
        return start

    def _download(self, symbol, timeframe, start, end) -> pd.DataFrame:
        """지수 백오프 재시도. 3회 실패 시 예외."""
        import time

        import yfinance as yf

        last_err: Optional[Exception] = None
        for attempt in range(1, RETRY + 1):
            try:
                df = yf.download(
                    symbol,
                    interval=INTERVAL[timeframe],
                    start=start,
                    end=end,
                    period=None if start else "max",
                    auto_adjust=False,
                    progress=False,
                    threads=False,
                )
                if df is not None and len(df):
                    return df
                last_err = DataQualityError("빈 응답")
            except Exception as e:
                last_err = e
                log.warning("수집 실패 %s (%d/%d): %s", symbol, attempt, RETRY, e)
            if attempt < RETRY:
                time.sleep(BACKOFF_SEC ** attempt)
        raise DataQualityError(f"{symbol} {timeframe} 수집 실패: {last_err}")

    # ── 리샘플링 ─────────────────────────────────
    @staticmethod
    def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
        """상위 타임프레임 생성 (예: 1h → 4h)."""
        if df.empty:
            return df
        agg = {
            "open": "first", "high": "max", "low": "min",
            "close": "last", "volume": "sum",
        }
        out = df.resample(rule, label="right", closed="right").agg(agg)
        return out.dropna(subset=["open", "high", "low", "close"])
