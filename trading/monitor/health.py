"""
trading/monitor/health.py — 헬스체크

매 사이클 시작 시 '지금 거래해도 되는 상태인가'를 검사한다.
이상이 있으면 거래를 중단하거나 경고를 기록한다.

등급
  CRITICAL : 거래 중단 (사이클 자체를 수행하지 않음)
  WARNING  : 기록하고 진행
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import List, Mapping, Optional

from trading.types import AccountState, Position


class Level(str, Enum):
    CRITICAL = "CRITICAL"
    WARNING = "WARNING"


@dataclass
class Issue:
    level: Level
    code: str
    message: str

    def __str__(self) -> str:
        return f"[{self.level.value}] {self.code}: {self.message}"


@dataclass
class HealthReport:
    issues: List[Issue] = field(default_factory=list)
    checked_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def add(self, level: Level, code: str, message: str) -> None:
        self.issues.append(Issue(level, code, message))

    @property
    def critical(self) -> List[Issue]:
        return [i for i in self.issues if i.level is Level.CRITICAL]

    @property
    def warnings(self) -> List[Issue]:
        return [i for i in self.issues if i.level is Level.WARNING]

    @property
    def tradeable(self) -> bool:
        return not self.critical

    def summary(self) -> str:
        if not self.issues:
            return "헬스체크 정상 (이상 없음)"
        head = (f"헬스체크: CRITICAL {len(self.critical)} / "
                f"WARNING {len(self.warnings)}")
        return head + "\n" + "\n".join(f"  {i}" for i in self.issues)


def check(
    settings,
    account: AccountState,
    *,
    last_bar_times: Optional[Mapping[str, datetime]] = None,
    now: Optional[datetime] = None,
    max_data_age_hours: float = 72.0,
) -> HealthReport:
    now = now or datetime.now(timezone.utc)
    rep = HealthReport(checked_at=now)

    # ── 킬스위치 ─────────────────────────────────
    if Path(settings.risk.kill_switch_file).exists():
        rep.add(Level.CRITICAL, "KILL_SWITCH",
                f"킬스위치 파일 존재({settings.risk.kill_switch_file}) "
                "— 전 포지션 청산 및 신규진입 차단")

    # ── 손실 한도 ────────────────────────────────
    d, w = account.pnl_pct_today(), account.pnl_pct_week()
    if d <= -abs(settings.risk.daily_loss_limit_pct):
        rep.add(Level.CRITICAL, "DAILY_LOSS",
                f"당일 손익 {d:+.2f}% — 일일 한도 도달, 신규진입 중단")
    if w <= -abs(settings.risk.weekly_loss_limit_pct):
        rep.add(Level.CRITICAL, "WEEKLY_LOSS",
                f"주간 손익 {w:+.2f}% — 주간 한도 도달, 점검 필요")

    # ── 데이터 신선도 ────────────────────────────
    for sym, ts in (last_bar_times or {}).items():
        age = (now - ts).total_seconds() / 3600
        if age > max_data_age_hours:
            rep.add(Level.CRITICAL, "STALE_DATA",
                    f"{sym} 최신 봉이 {age:.0f}시간 경과 "
                    f"(허용 {max_data_age_hours:.0f}시간) — 과거 가격으로 주문 위험")

    # ── 손절 없는 포지션 ─────────────────────────
    for sym, p in account.positions.items():
        if p.stop_price is None:
            rep.add(Level.CRITICAL, "POSITION_NO_STOP",
                    f"{sym} 포지션에 손절가가 없음 — 손실 상한이 정의되지 않음")
        elif _stop_on_wrong_side(p):
            rep.add(Level.WARNING, "STOP_WRONG_SIDE",
                    f"{sym} 손절가({p.stop_price})가 진입가({p.avg_price}) "
                    f"기준 {p.side.value} 방향과 맞지 않음")

    # ── 증거금 버퍼 ──────────────────────────────
    buffer_pct = account.margin_buffer_pct
    if buffer_pct < settings.margin_buffer_pct:
        rep.add(Level.WARNING, "MARGIN_BUFFER",
                f"증거금 버퍼 {buffer_pct:.1f}% "
                f"(기준 {settings.margin_buffer_pct:.1f}%)")

    # ── 자본 급감 ────────────────────────────────
    if account.equity <= 0:
        rep.add(Level.CRITICAL, "EQUITY_DEPLETED", "계좌자본이 0 이하")
    elif account.equity < settings.equity * 0.7:
        rep.add(Level.WARNING, "EQUITY_DRAWDOWN",
                f"자본이 기준의 {account.equity / settings.equity * 100:.0f}% 수준")

    # ── 실거래 모드 경고 ─────────────────────────
    if settings.is_live:
        rep.add(Level.WARNING, "LIVE_MODE",
                "실거래 모드로 실행 중 — 모든 주문이 실제 체결됨")

    return rep


def _stop_on_wrong_side(p: Position) -> bool:
    from trading.types import Side
    if p.stop_price is None:
        return False
    # 트레일링으로 손절가가 진입가를 넘어서는 것은 정상(이익 확정 구간)
    if p.side is Side.LONG:
        return p.stop_price > p.avg_price * 1.5
    return p.stop_price < p.avg_price * 0.5
