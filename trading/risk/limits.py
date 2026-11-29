"""
trading/risk/limits.py — 리스크 한도 검사

각 함수는 위반 시 (차단사유, 상세) 를 반환하고, 통과 시 None 을 반환한다.
검사 순서는 engine.py 에서 '비용이 낮고 치명적인 것부터' 적용한다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Tuple

from trading.types import AccountState, BlockReason, Position

Violation = Optional[Tuple[BlockReason, str]]


def kill_switch(path: str | Path) -> Violation:
    """킬스위치 파일이 존재하면 모든 신규진입을 차단한다."""
    p = Path(path)
    if p.exists():
        return (BlockReason.KILL_SWITCH,
                f"킬스위치 파일 존재: {p} — 전 포지션 청산 및 신규진입 차단")
    return None


def daily_loss(account: AccountState, limit_pct: float) -> Violation:
    pnl = account.pnl_pct_today()
    if pnl <= -abs(limit_pct):
        return (BlockReason.DAILY_LOSS_LIMIT,
                f"당일 손익 {pnl:+.2f}% (한도 -{abs(limit_pct):.2f}%) — 당일 신규진입 중단")
    return None


def weekly_loss(account: AccountState, limit_pct: float) -> Violation:
    pnl = account.pnl_pct_week()
    if pnl <= -abs(limit_pct):
        return (BlockReason.WEEKLY_LOSS_LIMIT,
                f"주간 손익 {pnl:+.2f}% (한도 -{abs(limit_pct):.2f}%) — 주간 중단 및 점검 필요")
    return None


def max_positions(positions: Mapping[str, Position], limit: int) -> Violation:
    if len(positions) >= limit:
        return (BlockReason.MAX_POSITIONS,
                f"보유 포지션 {len(positions)}개 (한도 {limit}개)")
    return None


def sector_limit(
    positions: Mapping[str, Position], sector: str, limit: int
) -> Violation:
    n = sum(1 for p in positions.values() if p.sector == sector)
    if n >= limit:
        return (BlockReason.SECTOR_LIMIT,
                f"{sector} 섹터 포지션 {n}개 (한도 {limit}개)")
    return None


def margin_buffer(
    equity: float,
    margin_used: float,
    additional_margin: float,
    min_buffer_pct: float,
) -> Violation:
    """신규 주문 후 증거금 버퍼가 최소치를 밑돌면 차단한다."""
    if equity <= 0:
        return (BlockReason.MARGIN_BUFFER, "계좌자본 0 이하")
    projected = margin_used + additional_margin
    buffer_pct = (equity - projected) / equity * 100
    if buffer_pct < min_buffer_pct:
        return (BlockReason.MARGIN_BUFFER,
                f"주문 후 증거금 버퍼 {buffer_pct:.1f}% "
                f"(최소 {min_buffer_pct:.1f}%, 소요 {additional_margin:,.0f})")
    return None


def already_held(positions: Mapping[str, Position], symbol: str) -> Violation:
    """동일 종목 중복 진입 차단 — 피라미딩은 별도 설계가 필요하다."""
    if symbol in positions:
        p = positions[symbol]
        return (BlockReason.MAX_POSITIONS,
                f"{symbol} 포지션 보유 중 ({p.side.value} {p.quantity:g})")
    return None
