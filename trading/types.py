"""
trading/types.py — 시스템 전역 계약(Contract) 정의

모든 레이어는 이 타입만을 통해 통신한다.
전략·브로커·리스크 모듈은 서로를 직접 참조하지 않는다.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional


class Side(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    SUBMITTED = "SUBMITTED"
    FILLED = "FILLED"
    PARTIAL = "PARTIAL"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class BlockReason(str, Enum):
    """신호 차단 사유 — 일간 리포트에 집계된다."""
    NO_STOP_LOSS = "손절가 미지정"
    DAILY_LOSS_LIMIT = "일일 손실한도 도달"
    WEEKLY_LOSS_LIMIT = "주간 손실한도 도달"
    MAX_POSITIONS = "최대 포지션 수 초과"
    SECTOR_LIMIT = "섹터 포지션 한도 초과"
    CORRELATION = "상관계수 한도 초과"
    MARGIN_BUFFER = "증거금 버퍼 부족"
    KILL_SWITCH = "킬스위치 작동"
    SIZE_TOO_SMALL = "계산된 수량 0"
    SENTIMENT_BLOCK = "뉴스 센티먼트 역방향"
    DIRECTION_CONFLICT = "전략 간 방향 불일치"
    EVENT_WINDOW = "이벤트 구간 신규진입 차단"
    STALE_DATA = "데이터 지연·결측"


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ══════════════════════════════════════════════════
# 신호
# ══════════════════════════════════════════════════

@dataclass
class Signal:
    """전략이 생성하는 유일한 산출물.

    stop 이 없는 신호는 리스크 엔진에서 무효 처리된다(require_stop_loss).
    """
    symbol: str
    side: Side
    strength: float               # 0.0 ~ 1.0
    entry: float
    stop: Optional[float]
    target: Optional[float] = None
    strategy: str = ""
    reason: str = ""
    ttl_minutes: int = 30
    created_at: datetime = field(default_factory=_now)
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError(f"strength 는 0~1 범위여야 합니다: {self.strength}")
        if self.entry <= 0:
            raise ValueError(f"entry 가 0 이하입니다: {self.entry}")
        if self.stop is not None:
            if self.side is Side.LONG and self.stop >= self.entry:
                raise ValueError("LONG 신호의 손절가는 진입가보다 낮아야 합니다")
            if self.side is Side.SHORT and self.stop <= self.entry:
                raise ValueError("SHORT 신호의 손절가는 진입가보다 높아야 합니다")

    @property
    def risk_per_unit(self) -> Optional[float]:
        """1단위당 손실폭. 포지션 사이징의 분모."""
        if self.stop is None:
            return None
        return abs(self.entry - self.stop)

    @property
    def rr_ratio(self) -> Optional[float]:
        """손익비. 목표가 없으면 None."""
        r = self.risk_per_unit
        if r is None or not r or self.target is None:
            return None
        return abs(self.target - self.entry) / r

    @property
    def is_valid(self) -> bool:
        return self.stop is not None and self.strength > 0


@dataclass
class BlockedSignal:
    """차단된 신호. 폐기하지 않고 기록하여 리포트에 노출한다."""
    signal: Signal
    reason: BlockReason
    detail: str = ""
    blocked_at: datetime = field(default_factory=_now)


# ══════════════════════════════════════════════════
# 주문 · 포지션 · 계좌
# ══════════════════════════════════════════════════

@dataclass
class Order:
    symbol: str
    side: Side
    quantity: float
    order_type: str                  # market | limit
    limit_price: Optional[float]
    stop_price: Optional[float]
    idempotency_key: str             # 중복주문 차단 키
    status: OrderStatus = OrderStatus.PENDING
    filled_qty: float = 0.0
    avg_fill_price: Optional[float] = None
    broker_order_id: Optional[str] = None
    strategy: str = ""
    created_at: datetime = field(default_factory=_now)
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Position:
    symbol: str
    side: Side
    quantity: float
    avg_price: float
    stop_price: Optional[float] = None
    target_price: Optional[float] = None
    sector: str = "UNKNOWN"
    strategy: str = ""
    opened_at: datetime = field(default_factory=_now)

    def unrealized_pnl(self, last_price: float, multiplier: float = 1.0) -> float:
        direction = 1 if self.side is Side.LONG else -1
        return (last_price - self.avg_price) * self.quantity * multiplier * direction


@dataclass
class AccountState:
    equity: float
    cash: float
    margin_used: float = 0.0
    realized_pnl_today: float = 0.0
    realized_pnl_week: float = 0.0
    positions: Dict[str, Position] = field(default_factory=dict)
    updated_at: datetime = field(default_factory=_now)

    @property
    def margin_buffer_pct(self) -> float:
        if self.equity <= 0:
            return 0.0
        return (self.equity - self.margin_used) / self.equity * 100

    def pnl_pct_today(self) -> float:
        base = self.equity - self.realized_pnl_today
        return (self.realized_pnl_today / base * 100) if base else 0.0

    def pnl_pct_week(self) -> float:
        base = self.equity - self.realized_pnl_week
        return (self.realized_pnl_week / base * 100) if base else 0.0


# ══════════════════════════════════════════════════
# 전략 실행 컨텍스트
# ══════════════════════════════════════════════════

@dataclass
class Context:
    """전략에 주입되는 읽기 전용 상태."""
    now: datetime
    account: AccountState
    params: Dict[str, Any] = field(default_factory=dict)
    sentiment_score: Optional[float] = None   # 뉴스 점수 (가중치 조정 전용)
    upcoming_events: list = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)


# ══════════════════════════════════════════════════
# 멱등키
# ══════════════════════════════════════════════════

def make_idempotency_key(
    symbol: str, side: Side, strategy: str, bar_time: datetime
) -> str:
    """동일 봉·동일 전략·동일 방향 주문의 중복 제출을 차단하는 키.

    집행 레이어가 아니라 여기에 둔다. 리스크 엔진과 집행 레이어가
    모두 필요로 하므로, 한쪽에 두면 순환 의존이 생긴다.
    """
    raw = f"{symbol}|{side.value}|{strategy}|{bar_time.isoformat()}"
    return hashlib.sha256(raw.encode()).hexdigest()[:24]
