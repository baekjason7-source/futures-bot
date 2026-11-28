"""
trading/data/quality.py — 데이터 품질 검증

신호 생성 전 반드시 통과해야 하는 관문이다.
ERROR 1건이라도 발생하면 해당 심볼의 신호 생성을 중단한다(BlockReason.STALE_DATA).
WARN 은 리포트에만 기록하고 진행한다.

검증 항목
  1. 필수 컬럼 존재
  2. 최소 봉 개수
  3. 인덱스 정합성 (tz-aware / 오름차순 / 중복 없음)
  4. OHLC 논리 정합성 (high ≥ max(o,c), low ≤ min(o,c), high ≥ low)
  5. 비정상 가격 (0 이하, 결측)
  6. 결측률
  7. 거래량 0 비율
  8. 가격 동결 (거래정지·공급자 오류 의심)
  9. 봉 누락률 (타임프레임 기준 기대 봉 수 대비)
 10. 수익률 이상치 (절대 임계 + 변동성 대비)
 11. 데이터 지연 (최신 봉 경과시간)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import List, Optional

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]

# 타임프레임 → (봉 간격, 지연 허용 배수)
TIMEFRAME_DELTA = {
    "1m": timedelta(minutes=1),
    "5m": timedelta(minutes=5),
    "15m": timedelta(minutes=15),
    "1h": timedelta(hours=1),
    "4h": timedelta(hours=4),
    "1d": timedelta(days=1),
}


class Severity(str, Enum):
    ERROR = "ERROR"
    WARN = "WARN"


@dataclass
class Finding:
    code: str
    severity: Severity
    message: str
    value: Optional[float] = None

    def __str__(self) -> str:
        v = "" if self.value is None else f" ({self.value:,.4g})"
        return f"[{self.severity.value}] {self.code}: {self.message}{v}"


@dataclass
class QualityPolicy:
    """검증 임계값. 자산·타임프레임별로 조정 가능."""
    min_bars: int = 120                  # 최소 봉 개수 (지표 계산 하한)
    max_nan_ratio: float = 0.02          # 결측률 상한 (ERROR)
    max_zero_volume_ratio: float = 0.10  # 거래량 0 비율 (WARN)
    max_missing_bar_ratio: float = 0.15  # 봉 누락률 (WARN)
    max_frozen_bars: int = 5             # 연속 동일 종가 허용 개수
    outlier_abs_return: float = 0.25     # 1봉 25% 이상 변동 → 이상치
    outlier_sigma: float = 8.0           # 변동성 대비 배수
    max_outlier_count: int = 3           # 이상치 개수 상한 (초과 시 ERROR)
    staleness_multiple: float = 3.0      # 봉 간격 × 배수 초과 시 지연
    allow_stale: bool = False            # True 면 지연을 WARN 으로 완화(백테스트용)


@dataclass
class QualityReport:
    symbol: str
    timeframe: str
    rows: int
    first: Optional[pd.Timestamp] = None
    last: Optional[pd.Timestamp] = None
    findings: List[Finding] = field(default_factory=list)

    @property
    def errors(self) -> List[Finding]:
        return [f for f in self.findings if f.severity is Severity.ERROR]

    @property
    def warnings(self) -> List[Finding]:
        return [f for f in self.findings if f.severity is Severity.WARN]

    @property
    def ok(self) -> bool:
        return not self.errors

    def add(self, code: str, severity: Severity, message: str, value=None) -> None:
        self.findings.append(Finding(code, severity, message, value))

    def summary(self) -> str:
        head = (
            f"{self.symbol} [{self.timeframe}] {self.rows}봉 "
            f"{'통과' if self.ok else '실패'} "
            f"(ERROR {len(self.errors)} / WARN {len(self.warnings)})"
        )
        if not self.findings:
            return head
        return head + "\n" + "\n".join(f"  - {f}" for f in self.findings)


# ══════════════════════════════════════════════════
# 검증 본체
# ══════════════════════════════════════════════════

def validate(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str = "1d",
    *,
    policy: Optional[QualityPolicy] = None,
    now: Optional[datetime] = None,
) -> QualityReport:
    pol = policy or QualityPolicy()
    now = now or datetime.now(timezone.utc)
    rep = QualityReport(symbol=symbol, timeframe=timeframe, rows=0 if df is None else len(df))

    # ── 1. 필수 컬럼 ─────────────────────────────
    if df is None or len(df) == 0:
        rep.add("EMPTY", Severity.ERROR, "데이터가 비어 있습니다")
        return rep

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        rep.add("MISSING_COLUMNS", Severity.ERROR, f"필수 컬럼 누락: {missing}")
        return rep

    rep.first, rep.last = df.index[0], df.index[-1]

    # ── 2. 최소 봉 개수 ──────────────────────────
    if len(df) < pol.min_bars:
        rep.add(
            "INSUFFICIENT_BARS", Severity.ERROR,
            f"봉 개수 부족 (최소 {pol.min_bars})", len(df),
        )

    # ── 3. 인덱스 정합성 ─────────────────────────
    if not isinstance(df.index, pd.DatetimeIndex):
        rep.add("INDEX_TYPE", Severity.ERROR, "인덱스가 DatetimeIndex 가 아닙니다")
        return rep
    if df.index.tz is None:
        rep.add("INDEX_TZ", Severity.ERROR, "인덱스에 시간대 정보가 없습니다")
    if not df.index.is_monotonic_increasing:
        rep.add("INDEX_ORDER", Severity.ERROR, "인덱스가 오름차순이 아닙니다")
    dup = int(df.index.duplicated().sum())
    if dup:
        rep.add("INDEX_DUPLICATE", Severity.ERROR, "중복 인덱스 존재", dup)

    o, h, l, c = (df[x] for x in ("open", "high", "low", "close"))

    # ── 4. OHLC 논리 정합성 ──────────────────────
    bad_hl = int((h < l).sum())
    bad_h = int((h < np.maximum(o, c) - 1e-9).sum())
    bad_l = int((l > np.minimum(o, c) + 1e-9).sum())
    if bad_hl:
        rep.add("OHLC_HIGH_LOW", Severity.ERROR, "고가 < 저가 인 봉 존재", bad_hl)
    if bad_h:
        rep.add("OHLC_HIGH", Severity.ERROR, "고가 < max(시가,종가) 인 봉 존재", bad_h)
    if bad_l:
        rep.add("OHLC_LOW", Severity.ERROR, "저가 > min(시가,종가) 인 봉 존재", bad_l)

    # ── 5. 비정상 가격 ───────────────────────────
    nonpos = int((df[["open", "high", "low", "close"]] <= 0).to_numpy().sum())
    if nonpos:
        rep.add("NON_POSITIVE_PRICE", Severity.ERROR, "0 이하 가격 존재", nonpos)

    # ── 6. 결측률 ────────────────────────────────
    nan_ratio = float(df[["open", "high", "low", "close"]].isna().to_numpy().mean())
    if nan_ratio > pol.max_nan_ratio:
        rep.add("NAN_RATIO", Severity.ERROR, f"결측률 {nan_ratio:.2%} 초과", nan_ratio)
    elif nan_ratio > 0:
        rep.add("NAN_PRESENT", Severity.WARN, f"결측 {nan_ratio:.2%} 존재", nan_ratio)

    # ── 7. 거래량 0 비율 ─────────────────────────
    v = df["volume"].fillna(0)
    zero_vol = float((v <= 0).mean())
    if zero_vol > pol.max_zero_volume_ratio:
        rep.add("ZERO_VOLUME", Severity.WARN,
                f"거래량 0 비율 {zero_vol:.2%} — 유동성·공급자 확인 필요", zero_vol)

    # ── 8. 가격 동결 (거래정지 의심) ─────────────
    frozen = _max_run(c.diff().fillna(1) == 0)
    if frozen > pol.max_frozen_bars:
        rep.add("FROZEN_PRICE", Severity.WARN,
                f"종가 {frozen}봉 연속 동일 — 거래정지·피드 오류 의심", frozen)

    # ── 9. 봉 누락률 ─────────────────────────────
    expected = _expected_bars(rep.first, rep.last, timeframe)
    if expected:
        missing_ratio = max(0.0, 1 - len(df) / expected)
        if missing_ratio > pol.max_missing_bar_ratio:
            rep.add("MISSING_BARS", Severity.WARN,
                    f"기대 {expected}봉 대비 누락률 {missing_ratio:.2%}", missing_ratio)

    # ── 10. 수익률 이상치 ────────────────────────
    ret = c.pct_change()
    # 표준편차는 이상치 자신에 의해 부풀려져 탐지를 가린다(마스킹).
    # 이상치에 둔감한 MAD(중위절대편차) 기반 robust 변동성을 사용하고,
    # 현재 봉을 제외하기 위해 1봉 시프트한다.
    sigma = _robust_sigma(ret, window=60, min_periods=20).shift(1)
    abs_hit = ret.abs() > pol.outlier_abs_return
    sig_hit = (ret.abs() > pol.outlier_sigma * sigma) & sigma.notna()
    outliers = int((abs_hit & sig_hit).sum())
    if outliers:
        sev = Severity.ERROR if outliers > pol.max_outlier_count else Severity.WARN
        worst = float(ret.abs().max())
        rep.add("RETURN_OUTLIER", sev,
                f"이상 수익률 {outliers}건 (최대 {worst:.2%}) — 분할·피드 오류 의심",
                outliers)

    # ── 11. 데이터 지연 ──────────────────────────
    delta = TIMEFRAME_DELTA.get(timeframe)
    if delta is not None and df.index.tz is not None:
        age = now - rep.last.to_pydatetime()
        tol = delta * pol.staleness_multiple
        if age > tol:
            sev = Severity.WARN if pol.allow_stale else Severity.ERROR
            rep.add("STALE_DATA", sev,
                    f"최신 봉이 {age.total_seconds()/3600:.1f}시간 경과 "
                    f"(허용 {tol.total_seconds()/3600:.1f}시간)",
                    age.total_seconds() / 3600)

    return rep


# ══════════════════════════════════════════════════
# 보조 함수
# ══════════════════════════════════════════════════

def _robust_sigma(ret: pd.Series, window: int = 60, min_periods: int = 20) -> pd.Series:
    """MAD 기반 robust 표준편차 추정치.

    1.4826 은 정규분포에서 MAD 를 표준편차로 환산하는 상수다.
    소수의 급등·급락 봉이 임계값을 부풀리는 문제를 방지한다.
    """
    med = ret.rolling(window, min_periods=min_periods).median()
    mad = (ret - med).abs().rolling(window, min_periods=min_periods).median()
    return 1.4826 * mad


def _max_run(mask: pd.Series) -> int:
    """True 연속 최대 길이."""
    if mask.empty:
        return 0
    arr = mask.to_numpy()
    best = run = 0
    for x in arr:
        run = run + 1 if x else 0
        best = max(best, run)
    return int(best)


def _expected_bars(first: pd.Timestamp, last: pd.Timestamp, timeframe: str) -> Optional[int]:
    """기간·타임프레임 기준 기대 봉 개수. 일봉은 영업일 기준."""
    if first is None or last is None or last <= first:
        return None
    if timeframe == "1d":
        return int(len(pd.bdate_range(first.normalize(), last.normalize())))
    delta = TIMEFRAME_DELTA.get(timeframe)
    if delta is None:
        return None
    # 분·시간봉은 24시간 거래 가정(상품 선물 기준)
    return int((last - first) / delta) + 1


def assert_ok(report: QualityReport) -> None:
    """ERROR 발생 시 예외 발생. 신호 생성 파이프라인에서 호출한다."""
    from trading.data.base import DataQualityError
    if not report.ok:
        raise DataQualityError(report.summary())
