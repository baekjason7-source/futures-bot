"""
trading/data/normalize.py — OHLCV 정규화

공급자별로 다른 컬럼명·시간대·정렬 상태를 단일 규격으로 변환한다.

출력 규격
  index   : UTC tz-aware DatetimeIndex (오름차순, 중복 없음)
  columns : open, high, low, close, volume  (float64)
"""

from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd

REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]

# 공급자별 컬럼명 → 표준명
_ALIASES = {
    "o": "open", "op": "open", "open": "open",
    "h": "high", "hi": "high", "high": "high",
    "l": "low", "lo": "low", "low": "low",
    "c": "close", "cl": "close", "close": "close",
    "adj close": "close", "adjclose": "close", "adj_close": "close",
    "v": "volume", "vol": "volume", "volume": "volume",
    "t": "datetime", "date": "datetime", "datetime": "datetime",
    "timestamp": "datetime", "time": "datetime", "index": "datetime",
}


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """yfinance 멀티인덱스 컬럼 (('Close','GLD')) 평탄화."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [
            next((str(p) for p in col if str(p).strip()), "") for col in df.columns
        ]
    return df


def normalize(
    df: pd.DataFrame,
    *,
    prefer_adjusted: bool = False,
    extra_columns: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """OHLCV DataFrame 을 표준 규격으로 변환한다.

    prefer_adjusted=False 이면 'Adj Close' 는 무시하고 'Close' 를 사용한다.
    배당·분할 조정가는 백테스트에서 과거 수익률을 왜곡할 수 있어 기본 비활성.
    """
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=REQUIRED_COLUMNS).astype("float64")

    out = _flatten_columns(df).copy()

    # ── 컬럼명 표준화 ────────────────────────────
    renamed: dict = {}
    for col in out.columns:
        key = str(col).strip().lower().replace("-", " ")
        is_adj = key in ("adj close", "adjclose", "adj_close")
        if is_adj and not prefer_adjusted:
            continue  # 조정가 버림
        if key in _ALIASES:
            std = _ALIASES[key]
            if is_adj and prefer_adjusted:
                # 수정종가가 원 종가를 대체한다(먼저 매핑된 close 를 치환)
                renamed = {k: v for k, v in renamed.items() if v != "close"}
                renamed[col] = "close"
                continue
            if std not in renamed.values():
                renamed[col] = std
    out = out.rename(columns=renamed)

    # 중복 컬럼 제거 (첫 번째 유지)
    out = out.loc[:, ~pd.Index(out.columns).duplicated()]

    # ── 인덱스 복원 ──────────────────────────────
    # CSV 왕복 시 DatetimeIndex 가 이름 없는 컬럼('Unnamed: 0')으로 저장된다.
    # 이를 놓치면 인덱스가 정수로 남아 1970년 날짜로 변환되므로 먼저 복원한다.
    if "datetime" not in out.columns and not isinstance(out.index, pd.DatetimeIndex):
        for col in list(out.columns):
            if not str(col).lower().startswith("unnamed"):
                continue
            parsed = pd.to_datetime(out[col], utc=True, errors="coerce")
            if parsed.notna().mean() > 0.9:      # 90% 이상 파싱되면 시각 컬럼으로 인정
                out = out.rename(columns={col: "datetime"})
                break

    # ── 인덱스 처리 ──────────────────────────────
    if "datetime" in out.columns:
        out = out.set_index("datetime")
    out.index = pd.to_datetime(out.index, utc=True, errors="coerce")
    out = out[out.index.notna()]
    out.index.name = "datetime"

    # ── 수치 변환 ────────────────────────────────
    keep = [c for c in REQUIRED_COLUMNS if c in out.columns]
    if extra_columns:
        keep += [c for c in extra_columns if c in out.columns and c not in keep]
    out = out[keep]
    for c in keep:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    # 누락 컬럼 보강 (volume 없는 공급자 대응)
    for c in REQUIRED_COLUMNS:
        if c not in out.columns:
            out[c] = 0.0 if c == "volume" else pd.NA
            out[c] = pd.to_numeric(out[c], errors="coerce")

    out = out[REQUIRED_COLUMNS + [c for c in out.columns if c not in REQUIRED_COLUMNS]]

    # ── 정렬·중복 제거 ───────────────────────────
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]   # 최신 수정치 우선

    # OHLC 전부 결측인 행 제거 (휴장일 플레이스홀더)
    out = out.dropna(subset=["open", "high", "low", "close"], how="all")

    return out.astype("float64")
