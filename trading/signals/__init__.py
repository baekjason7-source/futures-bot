"""
trading/signals — 신호 생성 레이어

사용 예
    import config.settings as cs
    from trading.signals import build, evaluate

    st = cs.load()
    engine = build(st)
    result = evaluate(engine, "GLD", feat_df, ctx)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

# 전략 등록 (import 시점에 StrategyRegistry 에 등록된다)
from trading.signals import mean_reversion as _mr  # noqa: F401
from trading.signals import trend_breakout as _tb  # noqa: F401
from trading.signals.base import StrategyBase, StrategyRegistry
from trading.signals.calendar import Event, EventCalendar
from trading.signals.combiner import CONFLICT_MARGIN, CombineResult, combine
from trading.signals.event_guard import EventGuard, GuardDecision
from trading.types import Context


@dataclass
class SignalEngine:
    """설정으로 구성된 전략·가드 묶음."""
    strategies: List[StrategyBase] = field(default_factory=list)
    guard: Optional[EventGuard] = None
    weights_by_symbol: Dict[str, Dict[str, float]] = field(default_factory=dict)
    sentiment_cfg: Dict = field(default_factory=dict)

    def weights(self, symbol: str) -> Dict[str, float]:
        return self.weights_by_symbol.get(
            symbol, {s.name: 1.0 / max(len(self.strategies), 1) for s in self.strategies}
        )

    def required_bars(self) -> int:
        return max([s.required_bars() for s in self.strategies] or [0])


def build(settings, *, calendar: Optional[EventCalendar] = None) -> SignalEngine:
    """Settings 로부터 전략·가드를 구성한다."""
    strategies = [
        StrategyRegistry.create(s.name, s.params, s.weight,
                                allow_short=s.allow_short)
        for s in settings.active_strategies
    ]

    guard = None
    gc = settings.guard("macro_event")
    if gc is not None:
        guard = EventGuard(gc.params, calendar=calendar)

    weights = {i.symbol: settings.weights_for(i.symbol)
               for i in settings.active_universe}

    return SignalEngine(
        strategies=strategies,
        guard=guard,
        weights_by_symbol=weights,
        sentiment_cfg=dict(settings.sentiment or {}),
    )


def evaluate(
    engine: SignalEngine, symbol: str, df: pd.DataFrame, ctx: Context
) -> CombineResult:
    """단일 심볼에 대해 신호를 평가한다."""
    return combine(
        symbol, df, ctx,
        engine.strategies,
        engine.weights(symbol),
        guard=engine.guard,
        sentiment_cfg=engine.sentiment_cfg,
    )


__all__ = [
    "SignalEngine", "build", "evaluate",
    "StrategyBase", "StrategyRegistry",
    "EventGuard", "GuardDecision", "EventCalendar", "Event",
    "CombineResult", "combine", "CONFLICT_MARGIN",
]
