"""
trading/signals/calendar.py — 매크로 이벤트 캘린더

FOMC·CPI·OPEC·EIA 재고 등 가격이 급변하는 일정을 관리한다.
이벤트 구간에서는 손절이 건너뛰어지는(갭) 위험이 커지므로
신규진입을 차단하거나 포지션을 축소한다.

주의: 확정 일정(explicit)은 담당자가 config/events.yaml 에 직접 유지한다.
      일정을 추정해 채우면 잘못된 구간에서 진입이 차단·허용된다.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Sequence

import yaml

DEFAULT_PATH = Path("config/events.yaml")


@dataclass(frozen=True)
class Event:
    name: str
    at: datetime
    symbols: tuple = ()          # 비어 있으면 전 자산
    impact: str = "high"

    def affects(self, symbol: str) -> bool:
        return not self.symbols or symbol in self.symbols


class EventCalendar:
    """반복 일정 + 확정 일정을 합쳐 조회한다."""

    def __init__(self, events: Optional[Sequence[Event]] = None,
                 recurring: Optional[Sequence[dict]] = None) -> None:
        self._explicit: List[Event] = sorted(events or [], key=lambda e: e.at)
        self._recurring: List[dict] = list(recurring or [])

    # ── 생성 ─────────────────────────────────────
    @classmethod
    def load(cls, path: Path | str = DEFAULT_PATH) -> "EventCalendar":
        path = Path(path)
        if not path.exists():
            return cls()
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

        events = []
        for e in cfg.get("explicit") or []:
            at = e.get("at")
            if not at:
                continue
            ts = datetime.fromisoformat(str(at).replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            events.append(Event(
                name=str(e.get("name", "이벤트")),
                at=ts.astimezone(timezone.utc),
                symbols=tuple(e.get("symbols") or ()),
                impact=str(e.get("impact", "high")),
            ))
        return cls(events=events, recurring=cfg.get("recurring") or [])

    # ── 조회 ─────────────────────────────────────
    def events_between(
        self, start: datetime, end: datetime, symbol: Optional[str] = None
    ) -> List[Event]:
        """[start, end] 구간의 이벤트. 반복 일정을 전개해 포함한다."""
        if end < start:
            start, end = end, start
        out = [e for e in self._explicit if start <= e.at <= end]
        out += self._expand_recurring(start, end)
        if symbol is not None:
            out = [e for e in out if e.affects(symbol)]
        return sorted(out, key=lambda e: e.at)

    def next_event(self, now: datetime, symbol: Optional[str] = None,
                   within: timedelta = timedelta(days=14)) -> Optional[Event]:
        found = self.events_between(now, now + within, symbol)
        return found[0] if found else None

    def last_event(self, now: datetime, symbol: Optional[str] = None,
                   within: timedelta = timedelta(days=14)) -> Optional[Event]:
        found = self.events_between(now - within, now, symbol)
        return found[-1] if found else None

    def in_window(
        self,
        now: datetime,
        *,
        pre: timedelta,
        post: timedelta,
        symbol: Optional[str] = None,
    ) -> Optional[Event]:
        """현재 시각이 이벤트 전/후 구간에 있으면 그 이벤트를 반환한다."""
        for e in self.events_between(now - post, now + pre, symbol):
            if (e.at - now) <= pre and (now - e.at) <= post:
                return e
        return None

    # ── 반복 일정 전개 ───────────────────────────
    def _expand_recurring(self, start: datetime, end: datetime) -> List[Event]:
        out: List[Event] = []
        for r in self._recurring:
            weekday = r.get("weekday")
            if weekday is None:
                continue
            hour, minute = int(r.get("hour", 0)), int(r.get("minute", 0))
            day = start.astimezone(timezone.utc).date()
            last = end.astimezone(timezone.utc).date()
            while day <= last:
                if day.weekday() == int(weekday):
                    ts = datetime(day.year, day.month, day.day, hour, minute,
                                  tzinfo=timezone.utc)
                    if start <= ts <= end:
                        out.append(Event(
                            name=str(r.get("name", "반복 이벤트")),
                            at=ts,
                            symbols=tuple(r.get("symbols") or ()),
                            impact=str(r.get("impact", "high")),
                        ))
                day += timedelta(days=1)
        return out

    def __len__(self) -> int:
        return len(self._explicit)

    def __repr__(self) -> str:
        return (f"EventCalendar(확정 {len(self._explicit)}건, "
                f"반복 {len(self._recurring)}건)")
