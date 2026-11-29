"""
trading/research/cot_study.py — COT 가설 이벤트 스터디

사전등록 문서(docs/COT_PREREGISTRATION.md)의 규격을 그대로 구현한다.
파라미터는 모두 고정이며 격자 탐색을 하지 않는다.

측정 대상
    결과변수 = 20거래일 선행수익률 / 직전 20일 변동성 (변동성 정규화)
    가설이 음(-)을 예측하는 경우 부호를 뒤집어 '가설이 맞으면 양수' 로 통일

중복 관측 제거
    20거래일 선행수익률을 매주 계산하면 구간이 겹쳐 t값이 과대평가된다.
    시장별로 최소 HORIZON 거래일 간격의 비중복 관측만 사용한다.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from trading.data.cot import MARKET_MAP, PROXY_MARKETS, fetch
from trading.features.cot import (
    DEFAULT_LOOKBACK_WEEKS, align_to_prices, assert_no_lookahead, build_weekly,
)

log = logging.getLogger(__name__)

# ── 사전등록 고정 파라미터 ───────────────────────
HORIZON_DAYS = 20          # 보유기간 (약 4주)
VOL_WINDOW = 20            # 변동성 추정 구간
EXTREME_HIGH = 80.0        # COT 지수 극단 상단
EXTREME_LOW = 20.0         # COT 지수 극단 하단
LOOKBACK_WEEKS = DEFAULT_LOOKBACK_WEEKS

IS_START, IS_END = "2006-01-01", "2017-12-31"
OOS_START, OOS_END = "2018-01-01", "2026-12-31"

# 다중 검정 보정 (부칙 1, 4절)
# 1차 측정에서 홀드아웃을 1회 열어보았으므로 소진으로 간주하고 임계값을 올렸다.
# 누적 검정 4개(가설 2 × 열람 2) → α = 0.05/4 = 0.0125 양측 → |t| = 2.50
CRITICAL_T_IS = 2.50
CRITICAL_T_OOS = 2.50

HYPOTHESES = {
    "H1_commercial": ("comm_index", +1),      # 지수 높음 → 수익률 양(+) 예상
    "H2_noncommercial": ("noncomm_index", -1),  # 지수 높음 → 수익률 음(-) 예상
}


@dataclass
class Observation:
    symbol: str
    date: pd.Timestamp
    cot_value: float
    side: int                 # +1 롱 기대 / -1 숏 기대
    raw_return: float
    std_return: float         # 변동성 정규화
    aligned: float            # 가설 방향으로 부호 통일


@dataclass
class TestResult:
    label: str
    n: int
    mean: float
    std: float
    t_stat: float
    win_rate: float
    by_symbol: Dict[str, dict] = field(default_factory=dict)

    @property
    def se(self) -> float:
        return self.std / np.sqrt(self.n) if self.n else float("nan")

    def line(self) -> str:
        return (f"{self.label:<12}{self.n:>7}{self.mean:>10.4f}"
                f"{self.std:>9.3f}{self.se:>9.4f}{self.t_stat:>8.2f}"
                f"{self.win_rate:>8.1f}%")


# ══════════════════════════════════════════════════
# 데이터 준비
# ══════════════════════════════════════════════════

def prepare(
    prices: Mapping[str, pd.DataFrame],
    *,
    lookback_weeks: int = LOOKBACK_WEEKS,
    use_cache: bool = True,
) -> Dict[str, pd.DataFrame]:
    """시장별로 가격 + COT 지수 + 선행수익률을 결합한 프레임을 만든다."""
    out: Dict[str, pd.DataFrame] = {}
    for sym, market in MARKET_MAP.items():
        px = prices.get(sym)
        if px is None or px.empty:
            log.warning("%s: 가격 데이터 없음 — 제외", sym)
            continue
        try:
            raw = fetch(market, use_cache=use_cache)
        except Exception as e:
            log.warning("%s (%s): COT 수집 실패 — %s", sym, market, e)
            continue

        weekly = build_weekly(raw, lookback_weeks)
        aligned = align_to_prices(weekly, px.index)
        assert_no_lookahead(aligned)

        df = px[["close"]].copy()
        df["comm_index"] = aligned["comm_index"]
        df["noncomm_index"] = aligned["noncomm_index"]
        df["cot_age_days"] = aligned["cot_age_days"]

        ret = np.log(df["close"] / df["close"].shift(1))
        df["vol"] = ret.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std() * np.sqrt(HORIZON_DAYS)
        df["fwd_ret"] = df["close"].shift(-HORIZON_DAYS) / df["close"] - 1
        df["std_fwd"] = df["fwd_ret"] / df["vol"].replace(0, np.nan)
        out[sym] = df
    return out


# ══════════════════════════════════════════════════
# 이벤트 추출
# ══════════════════════════════════════════════════

def extract_events(
    data: Mapping[str, pd.DataFrame],
    column: str,
    sign: int,
    *,
    start: str,
    end: str,
) -> List[Observation]:
    """비중복 관측만 추출한다.

    sign=+1 : 지수 높음(≥80) → 양(+) 기대, 낮음(≤20) → 음(-) 기대
    sign=-1 : 반대
    """
    obs: List[Observation] = []
    lo = pd.Timestamp(start, tz="UTC")
    hi = pd.Timestamp(end, tz="UTC")

    for sym, df in data.items():
        sub = df[(df.index >= lo) & (df.index <= hi)]
        sub = sub.dropna(subset=[column, "std_fwd", "vol"])
        if sub.empty:
            continue

        values = sub[column].to_numpy()
        stds = sub["std_fwd"].to_numpy()
        raws = sub["fwd_ret"].to_numpy()
        dates = sub.index

        last_taken = -(10 ** 9)
        for i in range(len(sub)):
            v = values[i]
            if v >= EXTREME_HIGH:
                side = sign
            elif v <= EXTREME_LOW:
                side = -sign
            else:
                continue
            if i - last_taken < HORIZON_DAYS:
                continue          # 구간 중복 — 건너뜀
            last_taken = i
            obs.append(Observation(
                symbol=sym, date=dates[i], cot_value=float(v), side=side,
                raw_return=float(raws[i]), std_return=float(stds[i]),
                aligned=float(stds[i]) * side,
            ))
    return obs


def test(observations: List[Observation], label: str) -> TestResult:
    """가설 정렬 수익률의 평균이 0인지 검정한다."""
    if not observations:
        return TestResult(label=label, n=0, mean=float("nan"), std=float("nan"),
                          t_stat=float("nan"), win_rate=float("nan"))
    a = np.array([o.aligned for o in observations], dtype="float64")
    a = a[np.isfinite(a)]
    n = len(a)
    mean, std = float(a.mean()), float(a.std(ddof=1)) if n > 1 else float("nan")
    t = mean / (std / np.sqrt(n)) if n > 1 and std > 0 else float("nan")

    by_symbol: Dict[str, dict] = {}
    for sym in sorted({o.symbol for o in observations}):
        vals = np.array([o.aligned for o in observations if o.symbol == sym])
        vals = vals[np.isfinite(vals)]
        if len(vals):
            by_symbol[sym] = {"n": len(vals), "mean": float(vals.mean()),
                              "win_rate": float((vals > 0).mean() * 100)}
    return TestResult(label=label, n=n, mean=mean, std=std, t_stat=t,
                      win_rate=float((a > 0).mean() * 100), by_symbol=by_symbol)


def run_hypothesis(
    data: Mapping[str, pd.DataFrame], name: str
) -> Tuple[TestResult, TestResult]:
    """인샘플과 홀드아웃을 각각 검정한다."""
    column, sign = HYPOTHESES[name]
    ins = test(extract_events(data, column, sign, start=IS_START, end=IS_END), "인샘플")
    oos = test(extract_events(data, column, sign, start=OOS_START, end=OOS_END), "홀드아웃")
    return ins, oos


def verdict(ins: TestResult, oos: TestResult) -> Tuple[str, List[str]]:
    """사전등록 5절의 통과 기준을 적용한다."""
    reasons: List[str] = []
    ok = True

    if not np.isfinite(ins.t_stat):
        ok = False
        reasons.append("인샘플 t값 산출 불가 (관측 부족)")
    elif abs(ins.t_stat) > CRITICAL_T_IS:
        reasons.append(f"인샘플 |t| {abs(ins.t_stat):.2f} > {CRITICAL_T_IS} 충족")
    else:
        ok = False
        reasons.append(f"인샘플 |t| {abs(ins.t_stat):.2f} ≤ {CRITICAL_T_IS} 미달")

    if np.isfinite(ins.mean) and np.isfinite(oos.mean):
        if np.sign(ins.mean) == np.sign(oos.mean):
            reasons.append(f"홀드아웃 부호 일치 (인샘플 {ins.mean:+.4f} / "
                           f"홀드아웃 {oos.mean:+.4f})")
        else:
            ok = False
            reasons.append(f"홀드아웃 부호 반전 (인샘플 {ins.mean:+.4f} / "
                           f"홀드아웃 {oos.mean:+.4f})")
    else:
        ok = False
        reasons.append("부호 비교 불가")

    if np.isfinite(oos.t_stat) and abs(oos.t_stat) > CRITICAL_T_OOS:
        reasons.append(f"홀드아웃 |t| {abs(oos.t_stat):.2f} > {CRITICAL_T_OOS} 충족")
    else:
        ok = False
        reasons.append(f"홀드아웃 |t| {abs(oos.t_stat):.2f} ≤ {CRITICAL_T_OOS} 미달")

    return ("통과" if ok else "탈락"), reasons
