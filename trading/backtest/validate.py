"""
trading/backtest/validate.py — 과최적화 검증

세 가지 검증을 수행한다.

1. 인샘플 / 아웃오브샘플 분리
   앞 60% 로 성과를 확인하고 뒤 40% 로 재현되는지 본다.
   OOS 성과가 인샘플의 60% 미만이면 곡선 적합(curve fitting)으로 본다.

2. 워크포워드
   구간을 5개로 나눠 순차 검증한다. 특정 시기에만 작동하는 전략을 걸러낸다.

3. 파라미터 민감도
   파라미터를 ±범위로 흔들어 성과가 급변하는지 본다.
   한 점에서만 좋은 성과는 우연일 가능성이 높다.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pandas as pd

from trading.backtest.engine import Backtester, BacktestResult


@dataclass
class SplitResult:
    label: str
    start: pd.Timestamp
    end: pd.Timestamp
    result: BacktestResult

    @property
    def pf(self) -> Optional[float]:
        return self.result.metrics.profit_factor

    @property
    def cagr(self) -> Optional[float]:
        return self.result.metrics.cagr_pct

    @property
    def mdd(self) -> float:
        return self.result.metrics.max_drawdown_pct

    @property
    def trades(self) -> int:
        return self.result.metrics.trades


@dataclass
class ValidationReport:
    in_sample: Optional[SplitResult] = None
    out_of_sample: Optional[SplitResult] = None
    folds: List[SplitResult] = field(default_factory=list)
    sensitivity: Dict[str, List[dict]] = field(default_factory=dict)
    criteria: Dict[str, Any] = field(default_factory=dict)
    verdict: str = "미판정"
    reasons: List[str] = field(default_factory=list)

    @property
    def oos_ratio(self) -> Optional[float]:
        """OOS Profit Factor 초과분 / 인샘플 초과분.

        PF 는 1.0 이 손익분기이므로 (PF-1) 을 비교해야 의미가 있다.
        """
        if not (self.in_sample and self.out_of_sample):
            return None
        a, b = self.in_sample.pf, self.out_of_sample.pf
        if a is None or b is None or a <= 1.0:
            return None
        return (b - 1.0) / (a - 1.0)


# ══════════════════════════════════════════════════

def _bounds(timeline: Sequence[pd.Timestamp], ratio: float):
    cut = int(len(timeline) * ratio)
    return timeline[0], timeline[max(cut - 1, 0)], timeline[min(cut, len(timeline) - 1)], timeline[-1]


def _timeline(data: Mapping[str, pd.DataFrame]) -> List[pd.Timestamp]:
    return sorted(set().union(*[df.index for df in data.values()]))


def split_validate(
    settings,
    data: Mapping[str, pd.DataFrame],
    *,
    in_sample_ratio: float = 0.6,
) -> tuple:
    """인샘플·OOS 를 각각 독립 실행한다."""
    tl = _timeline(data)
    a_start, a_end, b_start, b_end = _bounds(tl, in_sample_ratio)

    bt = Backtester(settings)
    ins = SplitResult("인샘플", a_start, a_end,
                      bt.run(data, start=a_start, end=a_end))
    oos = SplitResult("OOS", b_start, b_end,
                      Backtester(settings).run(data, start=b_start, end=b_end))
    return ins, oos


def walk_forward(
    settings,
    data: Mapping[str, pd.DataFrame],
    *,
    folds: int = 5,
) -> List[SplitResult]:
    """구간을 folds 개로 나눠 각각 독립 실행한다."""
    tl = _timeline(data)
    size = len(tl) // folds
    out: List[SplitResult] = []
    for k in range(folds):
        s = tl[k * size]
        e = tl[(k + 1) * size - 1] if k < folds - 1 else tl[-1]
        try:
            r = Backtester(settings).run(data, start=s, end=e)
        except ValueError:
            continue
        out.append(SplitResult(f"구간 {k + 1}", s, e, r))
    return out


def sensitivity(
    settings,
    data: Mapping[str, pd.DataFrame],
    grid: Mapping[str, Mapping[str, Sequence]],
) -> Dict[str, List[dict]]:
    """파라미터를 하나씩 흔들어 성과 변화를 측정한다.

    grid 예시: {"trend_breakout": {"donchian_period": [20, 35, 55, 80]}}
    """
    out: Dict[str, List[dict]] = {}
    for strategy, params in grid.items():
        for key, values in params.items():
            rows = []
            for v in values:
                st = copy.deepcopy(settings)
                sc = st.strategies.get(strategy)
                if sc is None:
                    continue
                new_params = {**sc.params, key: v}
                st.strategies[strategy] = type(sc)(
                    name=sc.name, enabled=sc.enabled, weight=sc.weight,
                    params=new_params,
                )
                try:
                    r = Backtester(st).run(data)
                    m = r.metrics
                    rows.append({
                        "value": v, "trades": m.trades,
                        "pf": m.profit_factor, "cagr_pct": m.cagr_pct,
                        "mdd_pct": m.max_drawdown_pct,
                        "expectancy_r": m.expectancy_r,
                    })
                except Exception as e:                       # 설정 조합 실패 기록
                    rows.append({"value": v, "error": str(e)[:80]})
            out[f"{strategy}.{key}"] = rows
    return out


def judge(
    report: ValidationReport,
    full: BacktestResult,
    criteria: Mapping[str, float],
) -> ValidationReport:
    """통과·탈락 판정. 기준을 임의로 완화하지 않는다."""
    min_pf = float(criteria.get("min_profit_factor", 1.3))
    max_mdd = float(criteria.get("max_drawdown_pct", 20.0))
    min_oos = float(criteria.get("min_oos_ratio", 0.6))

    m = full.metrics
    reasons: List[str] = []
    passed = True

    if m.trades < 30:
        passed = False
        reasons.append(f"거래 표본 부족: {m.trades}건 (최소 30건) — 통계적 판단 불가")

    if m.profit_factor is None:
        passed = False
        reasons.append("Profit Factor 산출 불가 (손실 거래 없음 또는 표본 부족)")
    elif m.profit_factor < min_pf:
        passed = False
        reasons.append(f"Profit Factor {m.profit_factor:.2f} < 기준 {min_pf}")
    else:
        reasons.append(f"Profit Factor {m.profit_factor:.2f} ≥ 기준 {min_pf} 충족")

    if abs(m.max_drawdown_pct) > max_mdd:
        passed = False
        reasons.append(f"MDD {m.max_drawdown_pct:.2f}% 가 기준 -{max_mdd}% 초과")
    else:
        reasons.append(f"MDD {m.max_drawdown_pct:.2f}% 가 기준 -{max_mdd}% 이내")

    ratio = report.oos_ratio
    if ratio is None:
        passed = False
        reasons.append("OOS 비교 불가 (인샘플 PF ≤ 1.0 또는 표본 부족)")
    elif ratio < min_oos:
        passed = False
        reasons.append(f"OOS 재현율 {ratio:.2f} < 기준 {min_oos} — 곡선 적합 의심")
    else:
        reasons.append(f"OOS 재현율 {ratio:.2f} ≥ 기준 {min_oos} 충족")

    if report.folds:
        profitable = sum(1 for f in report.folds
                         if f.pf is not None and f.pf > 1.0)
        if profitable < len(report.folds) * 0.6:
            passed = False
            reasons.append(
                f"워크포워드 {len(report.folds)}구간 중 {profitable}구간만 PF>1 "
                "— 특정 시기 의존"
            )
        else:
            reasons.append(
                f"워크포워드 {profitable}/{len(report.folds)}구간 PF>1"
            )

    if m.expectancy_r is not None and m.expectancy_r <= 0:
        passed = False
        reasons.append(f"거래당 기대 R {m.expectancy_r:+.3f} ≤ 0")

    report.criteria = dict(criteria)
    report.reasons = reasons
    report.verdict = "통과" if passed else "탈락"
    return report


def full_validation(
    settings,
    data: Mapping[str, pd.DataFrame],
    *,
    grid: Optional[Mapping[str, Mapping[str, Sequence]]] = None,
) -> tuple:
    """전 구간 + 분리 + 워크포워드 + (선택) 민감도를 한 번에 수행한다."""
    bt = Backtester(settings)
    full = bt.run(data)

    rep = ValidationReport()
    rep.in_sample, rep.out_of_sample = split_validate(
        settings, data,
        in_sample_ratio=float(settings.backtest.get("in_sample_ratio", 0.6)),
    )
    rep.folds = walk_forward(
        settings, data,
        folds=int(settings.backtest.get("walk_forward_folds", 5)),
    )
    if grid:
        rep.sensitivity = sensitivity(settings, data, grid)

    criteria = {
        "min_profit_factor": settings.pass_criteria.min_profit_factor,
        "max_drawdown_pct": settings.pass_criteria.max_drawdown_pct,
        "min_oos_ratio": settings.pass_criteria.min_oos_ratio,
    }
    rep = judge(rep, full, criteria)
    return full, rep
