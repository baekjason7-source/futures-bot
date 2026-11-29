"""trading/execution — 주문 집행 레이어

PaperBroker 와 실브로커 어댑터는 동일한 BrokerBase 인터페이스를 구현한다.
상위 레이어는 어느 브로커인지 알지 못한다.
"""

from trading.execution.base import BrokerBase, make_idempotency_key
from trading.execution.paper import PaperBroker
from trading.execution.runner import CycleReport, TradingSession

__all__ = [
    "BrokerBase", "make_idempotency_key", "PaperBroker",
    "TradingSession", "CycleReport",
]
