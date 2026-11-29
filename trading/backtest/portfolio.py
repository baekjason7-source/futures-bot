"""
trading/backtest/portfolio.py — 백테스트 포지션·자본 관리

자본 계산
    자본 = 초기자본 + 실현손익 + 미실현손익
  현금 흐름을 직접 모사하지 않고 손익 누적으로 계산한다.
  증거금은 리스크 엔진과 동일한 방식(명목금액 × 증거금률)으로 집계한다.

손실 한도 집계
  일간·주간 실현손익을 별도로 누적하고 날짜·주차가 바뀔 때 초기화한다.
  이것이 없으면 손실한도 검사가 백테스트에서 작동하지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional

import pandas as pd

from trading.backtest.costs import CostModel
from trading.backtest.metrics import Trade
from trading.types import AccountState, Position, Side


@dataclass
class OpenPosition:
    symbol: str
    side: Side
    quantity: float
    entry_price: float
    entry_time: pd.Timestamp
    stop: float
    target: Optional[float]
    sector: str
    strategy: str
    multiplier: float = 1.0
    margin_rate: float = 1.0
    trailing: bool = False
    atr_mult: float = 2.5
    risk_amount: float = 0.0
    entry_commission: float = 0.0
    bars_held: int = 0

    @property
    def direction(self) -> int:
        return 1 if self.side is Side.LONG else -1

    def unrealized(self, price: float) -> float:
        return (price - self.entry_price) * self.quantity * self.multiplier * self.direction

    def notional(self, price: float) -> float:
        return self.quantity * price * self.multiplier

    def to_position(self) -> Position:
        return Position(
            symbol=self.symbol, side=self.side, quantity=self.quantity,
            avg_price=self.entry_price, stop_price=self.stop,
            target_price=self.target, sector=self.sector,
            strategy=self.strategy, opened_at=self.entry_time,
        )


class Portfolio:
    def __init__(self, initial_equity: float, cost: CostModel) -> None:
        self.initial_equity = float(initial_equity)
        self.cost = cost
        self.realized_pnl = 0.0
        self.realized_today = 0.0
        self.realized_week = 0.0
        self.positions: Dict[str, OpenPosition] = {}
        self.trades: List[Trade] = []
        self._day: Optional[object] = None
        self._week: Optional[tuple] = None

    # ══════════════════════════════════════════════
    # 기간 경계
    # ══════════════════════════════════════════════
    def roll_period(self, ts: pd.Timestamp) -> None:
        day = ts.date()
        week = (ts.isocalendar().year, ts.isocalendar().week)
        if self._day is not None and day != self._day:
            self.realized_today = 0.0
        if self._week is not None and week != self._week:
            self.realized_week = 0.0
        self._day, self._week = day, week

    # ══════════════════════════════════════════════
    # 자본
    # ══════════════════════════════════════════════
    def unrealized(self, prices: Mapping[str, float]) -> float:
        total = 0.0
        for sym, p in self.positions.items():
            price = prices.get(sym)
            if price is not None:
                total += p.unrealized(price)
        return total

    def equity(self, prices: Mapping[str, float]) -> float:
        return self.initial_equity + self.realized_pnl + self.unrealized(prices)

    def margin_used(self, prices: Mapping[str, float]) -> float:
        total = 0.0
        for sym, p in self.positions.items():
            price = prices.get(sym, p.entry_price)
            total += p.notional(price) * p.margin_rate
        return total

    def account_state(self, prices: Mapping[str, float]) -> AccountState:
        eq = self.equity(prices)
        return AccountState(
            equity=eq,
            cash=eq - self.margin_used(prices),
            margin_used=self.margin_used(prices),
            realized_pnl_today=self.realized_today,
            realized_pnl_week=self.realized_week,
            positions={s: p.to_position() for s, p in self.positions.items()},
        )

    # ══════════════════════════════════════════════
    # 체결
    # ══════════════════════════════════════════════
    def open(self, pos: OpenPosition) -> None:
        if pos.symbol in self.positions:
            raise ValueError(f"{pos.symbol} 포지션 중복 진입")
        fee = self.cost.commission(pos.quantity)
        pos.entry_commission = fee
        self.realized_pnl -= fee
        self.realized_today -= fee
        self.realized_week -= fee
        self.positions[pos.symbol] = pos

    def close(
        self, symbol: str, exit_price: float, ts: pd.Timestamp, reason: str
    ) -> Optional[Trade]:
        pos = self.positions.pop(symbol, None)
        if pos is None:
            return None

        gross = pos.unrealized(exit_price)
        exit_fee = self.cost.commission(pos.quantity)
        net = gross - exit_fee          # 진입 수수료는 진입 시 이미 차감

        self.realized_pnl += net
        self.realized_today += net
        self.realized_week += net

        trade = Trade(
            symbol=symbol,
            side=pos.side.value,
            strategy=pos.strategy,
            entry_time=pos.entry_time,
            exit_time=ts,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            quantity=pos.quantity,
            pnl=net - pos.entry_commission,   # 왕복 비용 전액 반영
            commission=pos.entry_commission + exit_fee,
            exit_reason=reason,
            bars_held=pos.bars_held,
            risk_amount=pos.risk_amount,
        )
        # 진입 수수료는 open() 에서 이미 realized 에 반영되었으므로 중복 차감하지 않는다
        self.trades.append(trade)
        return trade

    # ══════════════════════════════════════════════
    # 청산 판정
    # ══════════════════════════════════════════════
    def check_exit(self, symbol: str, bar: pd.Series) -> Optional[tuple]:
        """손절·목표 도달 여부. (체결가격_기준, 사유) 또는 None.

        같은 봉에서 손절과 목표가 모두 닿으면 **손절을 먼저** 적용한다.
        봉 내부 순서를 알 수 없으므로 보수적으로 처리한다.
        """
        pos = self.positions.get(symbol)
        if pos is None:
            return None
        low, high = float(bar["low"]), float(bar["high"])

        if pos.side is Side.LONG:
            if low <= pos.stop:
                return (pos.stop, "손절")
            if pos.target is not None and high >= pos.target:
                return (pos.target, "목표")
        else:
            if high >= pos.stop:
                return (pos.stop, "손절")
            if pos.target is not None and low <= pos.target:
                return (pos.target, "목표")
        return None

    def update_trailing(self, symbol: str, bar: pd.Series, atr: float) -> bool:
        """트레일링 스톱을 유리한 방향으로만 이동한다."""
        pos = self.positions.get(symbol)
        if pos is None or not pos.trailing or atr <= 0:
            return False
        if pos.side is Side.LONG:
            candidate = float(bar["high"]) - pos.atr_mult * atr
            if candidate > pos.stop:
                pos.stop = candidate
                return True
        else:
            candidate = float(bar["low"]) + pos.atr_mult * atr
            if candidate < pos.stop:
                pos.stop = candidate
                return True
        return False

    def close_all(
        self, prices: Mapping[str, float], ts: pd.Timestamp, reason: str = "기간종료"
    ) -> List[Trade]:
        out = []
        for sym in list(self.positions):
            price = prices.get(sym)
            if price is None:
                continue
            t = self.close(sym, price, ts, reason)
            if t:
                out.append(t)
        return out
