"""
trading/data/cache.py — 로컬 시세 캐시

동일 심볼·타임프레임의 반복 호출로 API 쿼터를 소모하지 않도록
CSV 로 캐싱한다(의존성 최소화 목적. parquet 사용 가능 시 자동 전환).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

log = logging.getLogger(__name__)

CACHE_DIR = Path("data/cache")

REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]

# 타임프레임별 캐시 유효시간
TTL = {
    "1m": timedelta(minutes=1),
    "5m": timedelta(minutes=5),
    "15m": timedelta(minutes=15),
    "1h": timedelta(minutes=30),
    "4h": timedelta(hours=2),
    "1d": timedelta(hours=6),
}


def _path(symbol: str, timeframe: str, root: Optional[Path] = None) -> Path:
    safe = symbol.replace("/", "_").replace("=", "_").replace("^", "_")
    return (root or CACHE_DIR) / f"{safe}_{timeframe}.csv"


def read(
    symbol: str,
    timeframe: str,
    *,
    root: Optional[Path] = None,
    now: Optional[datetime] = None,
    ignore_ttl: bool = False,
) -> Optional[pd.DataFrame]:
    """유효한 캐시가 있으면 반환, 없으면 None."""
    p = _path(symbol, timeframe, root)
    if not p.exists():
        return None

    if not ignore_ttl:
        now = now or datetime.now(timezone.utc)
        age = now - datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)
        if age > TTL.get(timeframe, timedelta(hours=6)):
            return None

    try:
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index, utc=True, errors="raise")
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing or df.empty:
            raise ValueError(f"캐시 규격 불일치 (누락 컬럼: {missing}, 행수: {len(df)})")
        return df
    except Exception as e:  # 손상된 캐시는 무시하고 재수집
        log.warning("캐시 읽기 실패 (%s): %s", p.name, e)
        return None


def write(symbol: str, timeframe: str, df: pd.DataFrame, *, root: Optional[Path] = None) -> Path:
    p = _path(symbol, timeframe, root)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p)
    return p


def clear(symbol: Optional[str] = None, *, root: Optional[Path] = None) -> int:
    """캐시 삭제. symbol 미지정 시 전체."""
    d = root or CACHE_DIR
    if not d.exists():
        return 0
    pattern = f"{symbol}_*.csv" if symbol else "*.csv"
    n = 0
    for f in d.glob(pattern):
        f.unlink()
        n += 1
    return n
