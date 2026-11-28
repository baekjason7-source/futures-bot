"""
S3(가드) — 매크로 이벤트 구간 차단·축소

FOMC·CPI·OPEC·EIA 재고 발표 전후에는 가격이 갭으로 움직여
지정한 손절가에 체결되지 않고 건너뛰어지는 일이 흔하다.
즉 '리스크 0.5%' 계산이 성립하지 않는 구간이다.

따라서 이벤트 구간에서는
  - 신규진입을 차단하고(block_new_entry)
  - 기존 포지션은 축소한다(size_reduction_pct)

이 모듈은 방향성 신호를 생성하지 않는다. 가중치를 갖는 전략이 아니라
차단·축소만 수행하는 가드로 분리한 이유다.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

from trading.signals.calendar import Event, EventCalendar


@dataclass(frozen=True)
class GuardDecision:
    block_new_entry: bool
    size_multiplier: float          # 기존·신규 포지션 사이즈 배수
    event: Optional[Event] = None
    phase: str = "none"             # none | pre | post
    reason: str = ""

    @property
    def active(self) -> bool:
        return self.event is not None


class EventGuard:
    name = "macro_event"

    def __init__(self, params: Optional[dict] = None,
                 calendar: Optional[EventCalendar] = None) -> None:
        p = params or {}
        self.pre = timedelta(hours=float(p.get("pre_event_hours", 24)))
        self.post = timedelta(hours=float(p.get("post_event_hours", 2)))
        self.reduction_pct = float(p.get("size_reduction_pct", 50))
        self.block = bool(p.get("block_new_entry", True))
        self.calendar = calendar if calendar is not None else EventCalendar.load()

        if not 0 <= self.reduction_pct <= 100:
            raise ValueError("size_reduction_pct 는 0~100 범위여야 합니다")

    # ── 판정 ─────────────────────────────────────
    def assess(self, symbol: str, now: datetime) -> GuardDecision:
        event = self.calendar.in_window(
            now, pre=self.pre, post=self.post, symbol=symbol
        )
        if event is None:
            return GuardDecision(block_new_entry=False, size_multiplier=1.0)

        phase = "pre" if event.at >= now else "post"
        mult = max(0.0, 1.0 - self.reduction_pct / 100.0)
        delta = abs((event.at - now).total_seconds()) / 3600

        if phase == "pre":
            reason = f"{event.name} {delta:.1f}시간 전 — 갭 위험 구간"
        else:
            reason = f"{event.name} {delta:.1f}시간 경과 — 진입 대기 구간"

        return GuardDecision(
            block_new_entry=self.block,
            size_multiplier=mult,
            event=event,
            phase=phase,
            reason=reason,
        )

    def __repr__(self) -> str:
        return (f"EventGuard(pre={self.pre}, post={self.post}, "
                f"축소={self.reduction_pct}%, 차단={self.block})")
