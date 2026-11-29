"""
trading/research/factor_study.py — 주식 횡단면 팩터 검정

사전등록: docs/EQUITY_FACTOR_PREREGISTRATION.md
파라미터는 모두 고정이며 격자 탐색을 하지 않는다.

실행 지연
    신호는 월말 t 종가까지의 데이터로 산출하고,
    수익률은 t+1 영업일 종가부터 다음 월말 종가까지 측정한다.
    같은 종가로 신호를 만들고 그 종가에 체결하는 것은 불가능하다.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ── 사전등록 고정 파라미터 ───────────────────────
SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
COUNTRIES = ["EWA", "EWC", "EWG", "EWH", "EWJ", "EWL", "EWN", "EWQ",
             "EWS", "EWT", "EWU", "EWW", "EWY", "EWZ"]
UNIVERSE = SECTORS + COUNTRIES

MOM_LOOKBACK_MONTHS = 12
MOM_SKIP_MONTHS = 1
VOL_LOOKBACK_DAYS = 252
QUANTILE = 0.20
MIN_ASSETS = 10
COST_ONE_WAY = 0.0010           # 편도 0.10%

IS_START, IS_END = "2000-07-14", "2014-12-31"
OOS_START, OOS_END = "2015-01-01", "2026-12-31"

# 다중 검정 보정 (부칙 1, 4절)
# 1차 측정에서 홀드아웃을 1회 열어보았으므로 소진으로 간주하고 임계값을 올렸다.
# 이 가설군 누적 검정 4개(가설 2 × 열람 2) → α = 0.05/4 = 0.0125 양측 → |t| = 2.50
CRITICAL_T_IS = 2.50
CRITICAL_T_OOS = 2.50
TOTAL_RETURN = True            # 배당 반영 (부칙 1, 3절)

MONTHS_PER_YEAR = 12


@dataclass
class FactorResult:
    label: str
    n: int
    mean_monthly: float
    std_monthly: float
    t_stat: float
    ann_return: float
    ann_vol: float
    sharpe: float
    win_rate: float
    max_drawdown: float
    returns: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))

    def line(self) -> str:
        return (f"{self.label:<12}{self.n:>6}{self.mean_monthly * 100:>9.3f}%"
                f"{self.t_stat:>8.2f}{self.ann_return * 100:>9.2f}%"
                f"{self.ann_vol * 100:>8.2f}%{self.sharpe:>8.2f}"
                f"{self.win_rate:>8.1f}%{self.max_drawdown * 100:>9.2f}%")


# ══════════════════════════════════════════════════
# 패널 구성
# ══════════════════════════════════════════════════

def build_panel(prices: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """일별 종가 패널 (index=날짜, columns=심볼)."""
    cols = {s: prices[s]["close"] for s in UNIVERSE if s in prices}
    if not cols:
        raise ValueError("유니버스 가격 데이터가 없습니다")
    panel = pd.DataFrame(cols).sort_index()
    return panel


def month_ends(panel: pd.DataFrame) -> pd.DatetimeIndex:
    """각 월의 마지막 거래일."""
    s = pd.Series(panel.index, index=panel.index)
    return pd.DatetimeIndex(s.groupby([panel.index.year, panel.index.month]).last())


def momentum_signal(panel: pd.DataFrame, date: pd.Timestamp) -> pd.Series:
    """12-1 모멘텀: 12개월 전 ~ 1개월 전 수익률 (최근 1개월 제외)."""
    hist = panel.loc[:date]
    start = date - pd.DateOffset(months=MOM_LOOKBACK_MONTHS)
    skip = date - pd.DateOffset(months=MOM_SKIP_MONTHS)
    if hist.index[0] > start:
        return pd.Series(dtype="float64")

    p_start = hist.loc[:start].iloc[-1] if len(hist.loc[:start]) else None
    p_skip = hist.loc[:skip].iloc[-1] if len(hist.loc[:skip]) else None
    if p_start is None or p_skip is None:
        return pd.Series(dtype="float64")
    return (p_skip / p_start - 1).dropna()


def volatility_signal(panel: pd.DataFrame, date: pd.Timestamp) -> pd.Series:
    """직전 252 거래일 일간 수익률 표준편차. 낮을수록 매수 후보."""
    hist = panel.loc[:date]
    if len(hist) < VOL_LOOKBACK_DAYS + 1:
        return pd.Series(dtype="float64")
    window = hist.tail(VOL_LOOKBACK_DAYS + 1)
    ret = np.log(window / window.shift(1)).dropna(how="all")
    vol = ret.std()
    return vol[ret.notna().sum() >= VOL_LOOKBACK_DAYS * 0.8].dropna()


SIGNALS = {
    # 이름: (신호 함수, 높은 값을 롱으로 둘지 여부)
    "H3_momentum": (momentum_signal, True),
    "H4_low_volatility": (volatility_signal, False),
}


# ══════════════════════════════════════════════════
# 포트폴리오 수익률
# ══════════════════════════════════════════════════

def _forward_return(
    panel: pd.DataFrame, form: pd.Timestamp, nxt: pd.Timestamp
) -> pd.Series:
    """형성월 t+1 영업일 종가 → 다음 월말 종가 수익률 (실행 지연 반영)."""
    after = panel.loc[panel.index > form]
    if after.empty:
        return pd.Series(dtype="float64")
    entry_date = after.index[0]
    if entry_date >= nxt:
        return pd.Series(dtype="float64")
    return (panel.loc[nxt] / panel.loc[entry_date] - 1).dropna()


def run_factor(
    panel: pd.DataFrame, name: str
) -> Tuple[pd.Series, pd.Series, pd.DataFrame]:
    """월간 롱숏·롱온리 수익률 시계열과 보유 내역을 반환한다."""
    signal_fn, high_is_long = SIGNALS[name]
    ends = month_ends(panel)

    ls_rows: Dict[pd.Timestamp, float] = {}
    lo_rows: Dict[pd.Timestamp, float] = {}
    holdings: List[dict] = []
    prev_long: set = set()
    prev_short: set = set()

    for i in range(len(ends) - 1):
        form, nxt = ends[i], ends[i + 1]
        sig = signal_fn(panel, form)
        if len(sig) < MIN_ASSETS:
            continue
        fwd = _forward_return(panel, form, nxt)
        sig = sig[sig.index.isin(fwd.index)]
        if len(sig) < MIN_ASSETS:
            continue

        k = max(1, int(round(len(sig) * QUANTILE)))
        ranked = sig.sort_values(ascending=not high_is_long)
        longs = list(ranked.index[:k])
        shorts = list(ranked.index[-k:])

        long_ret = float(fwd[longs].mean())
        short_ret = float(fwd[shorts].mean())
        bench_ret = float(fwd.mean())

        # 거래비용: 교체된 종목 비율 × 편도비용 × 2(진입·청산)
        turn_l = len(set(longs) ^ prev_long) / (2 * k) if prev_long else 1.0
        turn_s = len(set(shorts) ^ prev_short) / (2 * k) if prev_short else 1.0
        cost_ls = (turn_l + turn_s) * COST_ONE_WAY
        cost_lo = turn_l * COST_ONE_WAY

        ls_rows[nxt] = long_ret - short_ret - cost_ls
        lo_rows[nxt] = long_ret - bench_ret - cost_lo
        holdings.append({"date": form, "n": len(sig), "k": k,
                         "long": ",".join(longs), "short": ",".join(shorts),
                         "long_ret": long_ret, "short_ret": short_ret,
                         "bench_ret": bench_ret})
        prev_long, prev_short = set(longs), set(shorts)

    return (pd.Series(ls_rows).sort_index(),
            pd.Series(lo_rows).sort_index(),
            pd.DataFrame(holdings))


# ══════════════════════════════════════════════════
# 검정
# ══════════════════════════════════════════════════

def summarize(returns: pd.Series, label: str) -> FactorResult:
    r = returns.dropna()
    n = len(r)
    nan = float("nan")
    if n < 2:
        return FactorResult(label, n, nan, nan, nan, nan, nan, nan, nan, nan,
                            returns=r)

    mean, std = float(r.mean()), float(r.std(ddof=1))
    # 변동이 전혀 없는 구간(합성 데이터 등)은 t 값을 정의하지 않는다
    t = mean / (std / np.sqrt(n)) if std > 1e-12 else float("nan")
    ann_ret = float((1 + r).prod() ** (MONTHS_PER_YEAR / n) - 1)
    ann_vol = std * np.sqrt(MONTHS_PER_YEAR)
    sharpe = (mean * MONTHS_PER_YEAR) / ann_vol if ann_vol > 0 else float("nan")
    curve = (1 + r).cumprod()
    mdd = float(((curve - curve.cummax()) / curve.cummax()).min())
    return FactorResult(label, n, mean, std, t, ann_ret, ann_vol, sharpe,
                        float((r > 0).mean() * 100), mdd, returns=r)


def split(returns: pd.Series) -> Tuple[FactorResult, FactorResult]:
    lo_a, hi_a = pd.Timestamp(IS_START, tz="UTC"), pd.Timestamp(IS_END, tz="UTC")
    lo_b, hi_b = pd.Timestamp(OOS_START, tz="UTC"), pd.Timestamp(OOS_END, tz="UTC")
    return (summarize(returns[(returns.index >= lo_a) & (returns.index <= hi_a)], "인샘플"),
            summarize(returns[(returns.index >= lo_b) & (returns.index <= hi_b)], "홀드아웃"))


def verdict(ins: FactorResult, oos: FactorResult) -> Tuple[str, List[str]]:
    reasons: List[str] = []
    ok = True

    if not np.isfinite(ins.t_stat):
        ok = False
        reasons.append("인샘플 t값 산출 불가")
    elif abs(ins.t_stat) > CRITICAL_T_IS:
        reasons.append(f"인샘플 |t| {abs(ins.t_stat):.2f} > {CRITICAL_T_IS} 충족")
    else:
        ok = False
        reasons.append(f"인샘플 |t| {abs(ins.t_stat):.2f} ≤ {CRITICAL_T_IS} 미달")

    if np.isfinite(ins.mean_monthly) and np.isfinite(oos.mean_monthly):
        if np.sign(ins.mean_monthly) == np.sign(oos.mean_monthly):
            reasons.append(f"홀드아웃 부호 일치 (인샘플 {ins.mean_monthly * 100:+.3f}% / "
                           f"홀드아웃 {oos.mean_monthly * 100:+.3f}%)")
        else:
            ok = False
            reasons.append(f"홀드아웃 부호 반전 (인샘플 {ins.mean_monthly * 100:+.3f}% / "
                           f"홀드아웃 {oos.mean_monthly * 100:+.3f}%)")
    else:
        ok = False
        reasons.append("부호 비교 불가")

    if np.isfinite(oos.t_stat) and abs(oos.t_stat) > CRITICAL_T_OOS:
        reasons.append(f"홀드아웃 |t| {abs(oos.t_stat):.2f} > {CRITICAL_T_OOS} 충족")
    else:
        ok = False
        reasons.append(f"홀드아웃 |t| {abs(oos.t_stat):.2f} ≤ {CRITICAL_T_OOS} 미달")

    return ("통과" if ok else "탈락"), reasons
