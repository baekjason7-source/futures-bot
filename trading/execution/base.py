"""
trading/execution/base.py — 브로커 어댑터 인터페이스

PaperBroker(STEP 8) 와 실브로커 어댑터(STEP 10)는 동일 인터페이스를 구현한다.
상위 레이어는 어떤 브로커인지 알지 못한다.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Dict, List, Optional

from trading.types import AccountState, Order, Position, Side


def make_idempotency_key(symbol: str, side: Side, strategy: str, bar_time: datetime) -> str:
    """동일 봉·동일 전략·동일 방향 주문의 중복 제출을 차단하는 키."""
    raw = f"{symbol}|{side.value}|{strategy}|{bar_time.isoformat()}"
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


class BrokerBase(ABC):
    """브로커 공통 계약."""

    name: str = "base"
    supports_short: bool = True

    @abstractmethod
    def get_price(self, symbol: str) -> float:
        """현재가 조회."""

    @abstractmethod
    def place_order(self, order: Order) -> Order:
        """주문 제출. idempotency_key 중복 시 기존 주문을 반환하고 재전송하지 않는다."""

    @abstractmethod
    def cancel_order(self, broker_order_id: str) -> bool:
        """주문 취소."""

    @abstractmethod
    def open_orders(self) -> List[Order]:
        """미체결 주문 목록. TTL 초과분 자동 취소 판단에 사용."""

    @abstractmethod
    def positions(self) -> Dict[str, Position]:
        """보유 포지션."""

    @abstractmethod
    def account(self) -> AccountState:
        """계좌 상태."""

    # ── 선택 구현 ────────────────────────────────
    def close_position(self, symbol: str) -> Optional[Order]:
        """포지션 청산. 킬스위치 작동 시 전 종목에 대해 호출된다."""
        raise NotImplementedError

    def close_all(self) -> List[Order]:
        orders: List[Order] = []
        for symbol in list(self.positions()):
            o = self.close_position(symbol)
            if o:
                orders.append(o)
        return orders
