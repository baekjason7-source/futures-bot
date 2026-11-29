"""
trading/backtest/costs.py — 거래비용 모델

ETF 단독 백테스트에서는 롤오버 비용을 별도로 더하지 않는다.
  USO·GLD 의 가격 시계열에는 선물 롤오버로 인한 기준가 감소가 이미
  반영되어 있다. 여기에 롤오버 비용을 추가하면 이중 차감이 된다.
  (실물 연속선물 계열을 쓸 때만 롤오버 비용을 별도 모델링한다)

슬리피지 방향
  진입·청산 모두 '불리한 쪽'으로 적용한다.
  매수는 비싸게, 매도는 싸게 체결된다고 가정한다.
"""

from __future__ import annotations

from dataclasses import dataclass

from trading.types import Side


@dataclass(frozen=True)
class CostModel:
    slippage_pct: float = 0.05          # 체결가 기준 편차 (%)
    commission_per_share: float = 0.005  # 1주(계약)당 수수료
    min_commission: float = 0.0

    # ── 체결가 ───────────────────────────────────
    def fill_price(self, reference: float, side: Side, *, entering: bool) -> float:
        """슬리피지를 불리한 방향으로 적용한 체결가."""
        slip = self.slippage_pct / 100.0
        buying = (side is Side.LONG) == entering   # 롱 진입·숏 청산 = 매수
        return reference * (1 + slip) if buying else reference * (1 - slip)

    # ── 수수료 ───────────────────────────────────
    def commission(self, quantity: float) -> float:
        fee = abs(quantity) * self.commission_per_share
        return max(fee, self.min_commission) if quantity else 0.0

    def round_trip_commission(self, quantity: float) -> float:
        return self.commission(quantity) * 2

    @classmethod
    def from_settings(cls, execution: dict) -> "CostModel":
        return cls(
            slippage_pct=float(execution.get("slippage_assumption_pct", 0.05)),
            commission_per_share=float(execution.get("commission_per_share", 0.005)),
            min_commission=float(execution.get("min_commission", 0.0)),
        )
