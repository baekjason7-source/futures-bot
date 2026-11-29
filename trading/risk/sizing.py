"""
trading/risk/sizing.py — 포지션 사이징

공식
    수량 = (계좌자본 × 거래당리스크%) ÷ (|진입가 - 손절가| × 계약승수)

손절가가 없으면 분모가 정의되지 않으므로 사이징이 불가능하다.
이것이 '손절 없는 신호를 무효 처리'하는 근본 이유다.

신호 강도는 사이즈에 반영하지 않는다
    강도를 사이즈에 곱하면 거래당 리스크가 0.5% 가 아니라 가변이 되어
    리스크 한도의 의미가 흐려진다. 강도는 진입 슬롯이 부족할 때
    후보 간 우선순위를 정하는 데만 사용한다.

레짐·이벤트 배수는 반영한다
    둘 다 리스크를 '줄이는' 방향으로만 작동한다(최대 1.0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from trading.features.regime import size_multiplier as regime_multiplier
from trading.types import Signal


@dataclass(frozen=True)
class SizingResult:
    quantity: float
    risk_amount: float            # 손절 도달 시 실제 손실액
    risk_pct: float               # 계좌 대비 비율
    notional: float               # 명목금액
    required_margin: float
    multipliers: dict
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.quantity > 0


def calculate(
    signal: Signal,
    *,
    equity: float,
    risk_per_trade_pct: float,
    multiplier: float = 1.0,
    margin_rate: float = 1.0,
    lot_size: float = 1.0,
    apply_regime: bool = True,
) -> SizingResult:
    """신호 1건의 주문 수량을 계산한다."""
    risk_per_unit = signal.risk_per_unit
    if risk_per_unit is None or risk_per_unit <= 0:
        return _zero("손절가 미지정 또는 손절폭 0")
    if equity <= 0:
        return _zero("계좌자본 0 이하")
    if multiplier <= 0 or lot_size <= 0:
        return _zero("계약승수·거래단위 설정 오류")

    # ── 리스크 배수 (축소 방향만) ────────────────
    regime = signal.meta.get("regime")
    m_regime = regime_multiplier(regime) if (apply_regime and regime) else 1.0
    m_event = float(signal.meta.get("event_size_multiplier", 1.0))
    m_total = max(0.0, min(1.0, m_regime)) * max(0.0, min(1.0, m_event))

    budget = equity * (risk_per_trade_pct / 100.0) * m_total
    if budget <= 0:
        return _zero(
            f"리스크 예산 0 (레짐 배수 {m_regime:.2f} × 이벤트 배수 {m_event:.2f})",
            multipliers={"regime": m_regime, "event": m_event},
        )

    raw_qty = budget / (risk_per_unit * multiplier)

    # 거래단위 내림 — 올림하면 리스크 한도를 초과한다
    qty = math.floor(raw_qty / lot_size) * lot_size
    if qty <= 0:
        return _zero(
            f"계산 수량 {raw_qty:.4f} < 최소 거래단위 {lot_size}",
            multipliers={"regime": m_regime, "event": m_event},
        )

    risk_amount = qty * risk_per_unit * multiplier
    notional = qty * signal.entry * multiplier
    return SizingResult(
        quantity=qty,
        risk_amount=risk_amount,
        risk_pct=risk_amount / equity * 100,
        notional=notional,
        required_margin=notional * margin_rate,
        multipliers={"regime": m_regime, "event": m_event, "total": m_total},
        reason=(f"예산 {budget:,.2f} ÷ (손절폭 {risk_per_unit:,.4f} × 승수 {multiplier:g}) "
                f"= {raw_qty:.4f} → {qty:g}"),
    )


def _zero(reason: str, multipliers: Optional[dict] = None) -> SizingResult:
    return SizingResult(
        quantity=0.0, risk_amount=0.0, risk_pct=0.0, notional=0.0,
        required_margin=0.0, multipliers=multipliers or {}, reason=reason,
    )


def min_equity_for_one_lot(
    risk_per_unit: float,
    *,
    risk_per_trade_pct: float,
    multiplier: float = 1.0,
    lot_size: float = 1.0,
) -> float:
    """최소 1단위를 리스크 한도 내에서 보유하기 위해 필요한 계좌자본.

    실물 선물은 계약 승수가 커서 소액 계좌로는 1계약조차 리스크 한도를
    초과한다. 자산 선택 전에 이 값을 확인해야 한다.
    """
    if risk_per_unit <= 0 or risk_per_trade_pct <= 0:
        raise ValueError("손절폭과 리스크%는 0보다 커야 합니다")
    return risk_per_unit * multiplier * lot_size / (risk_per_trade_pct / 100.0)
