"""
trading/risk/correlation.py — 상관관계 기반 동시 진입 제한

같은 방향으로 고상관 자산을 동시에 보유하면 '거래당 0.5%' 를 지켜도
실제로는 한 번에 1.0% 이상이 걸린다. 분산된 것처럼 보이지만 아니다.

방향을 고려한 유효 상관
    유효상관 = 상관계수 × (같은 방향이면 +1, 반대 방향이면 -1)

    금·은을 동시 매수하면 유효상관 +0.8 → 위험 중복 → 차단
    금 매수 + 은 매도는 유효상관 -0.8 → 헤지 성격 → 허용

단순 상관계수만으로 차단하면 헤지 포지션까지 막힌다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional

import numpy as np
import pandas as pd

from trading.types import Position, Side


@dataclass(frozen=True)
class CorrelationCheck:
    passed: bool
    worst_symbol: Optional[str] = None
    worst_value: float = 0.0          # 유효 상관
    raw_value: float = 0.0            # 부호 미적용 상관계수
    detail: str = ""


def effective_correlation(corr: float, side_a: Side, side_b: Side) -> float:
    """방향을 반영한 유효 상관."""
    same = side_a is side_b
    return corr if same else -corr


def pairwise(
    a: pd.Series, b: pd.Series, lookback: int
) -> Optional[float]:
    """두 종가 시계열의 수익률 상관계수. 표본 부족 시 None."""
    ra = np.log(a / a.shift(1))
    rb = np.log(b / b.shift(1))
    joined = pd.concat([ra, rb], axis=1, join="inner").dropna()
    if len(joined) < max(lookback // 2, 20):
        return None
    tail = joined.tail(lookback)
    if tail.iloc[:, 0].std() == 0 or tail.iloc[:, 1].std() == 0:
        return None
    c = float(tail.iloc[:, 0].corr(tail.iloc[:, 1]))
    return None if np.isnan(c) else c


def check(
    symbol: str,
    side: Side,
    positions: Mapping[str, Position],
    price_history: Mapping[str, pd.Series],
    *,
    max_correlation: float,
    lookback: int = 60,
) -> CorrelationCheck:
    """후보 종목과 기존 포지션 간 유효 상관을 검사한다.

    가격 이력이 없는 종목은 검사할 수 없으므로 통과시키되 detail 에 남긴다
    (조용히 통과시키면 제한이 작동하지 않는 것을 알 수 없다).
    """
    if not positions:
        return CorrelationCheck(True, detail="기존 포지션 없음")

    cand = price_history.get(symbol)
    if cand is None or len(cand) < 20:
        return CorrelationCheck(True, detail=f"{symbol} 가격 이력 부족 — 검사 생략")

    worst_eff, worst_sym, worst_raw = -1.0, None, 0.0
    skipped = []

    for held_symbol, pos in positions.items():
        if held_symbol == symbol:
            continue
        other = price_history.get(held_symbol)
        if other is None:
            skipped.append(held_symbol)
            continue
        corr = pairwise(cand, other, lookback)
        if corr is None:
            skipped.append(held_symbol)
            continue
        eff = effective_correlation(corr, side, pos.side)
        if eff > worst_eff:
            worst_eff, worst_sym, worst_raw = eff, held_symbol, corr

    if worst_sym is None:
        return CorrelationCheck(
            True, detail=f"비교 가능한 포지션 없음 (생략: {skipped})" if skipped
            else "비교 대상 없음"
        )

    passed = worst_eff <= max_correlation
    detail = (f"{worst_sym} 와 유효상관 {worst_eff:+.2f} "
              f"(상관계수 {worst_raw:+.2f}, 한도 {max_correlation:.2f})")
    if skipped:
        detail += f" / 이력 부족 생략: {skipped}"

    return CorrelationCheck(
        passed=passed, worst_symbol=worst_sym,
        worst_value=worst_eff, raw_value=worst_raw, detail=detail,
    )
