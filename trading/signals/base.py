"""
trading/signals/base.py — 전략 공통 인터페이스

모든 전략은 StrategyBase 를 상속하고 generate() 만 구현한다.
전략은 리스크·집행을 알지 못하며, 신호 생성에만 책임을 진다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from trading.types import Context, Signal


class StrategyBase(ABC):
    name: str = "base"

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        weight: float = 0.0,
        allow_short: bool = True,
    ) -> None:
        self.params = params or {}
        self.weight = weight
        self.allow_short = allow_short

    @abstractmethod
    def generate(self, symbol: str, df, ctx: Context) -> Optional[Signal]:
        """OHLCV DataFrame 을 받아 신호 1건 또는 None 을 반환한다.

        df: index=UTC datetime, columns=[open, high, low, close, volume]
        반환 신호에는 반드시 stop 을 포함해야 한다.
        """

    # ── 공통 유틸 ────────────────────────────────
    def p(self, key: str, default: Any = None) -> Any:
        return self.params.get(key, default)

    def required_bars(self) -> int:
        """신호 생성에 필요한 최소 봉 개수. 데이터 부족 시 건너뛰기 판단에 사용."""
        return 100


class StrategyRegistry:
    """config 의 전략명 → 클래스 매핑. STEP 4 에서 각 전략이 등록된다."""

    _registry: Dict[str, type] = {}

    @classmethod
    def register(cls, name: str):
        def deco(klass: type) -> type:
            cls._registry[name] = klass
            return klass
        return deco

    @classmethod
    def create(
        cls, name: str, params: Dict[str, Any], weight: float,
        allow_short: bool = True,
    ) -> StrategyBase:
        if name not in cls._registry:
            raise KeyError(f"등록되지 않은 전략: {name} (사용 가능: {list(cls._registry)})")
        return cls._registry[name](params=params, weight=weight,
                                   allow_short=allow_short)

    @classmethod
    def available(cls) -> List[str]:
        return sorted(cls._registry)
