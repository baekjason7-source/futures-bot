"""
trading/risk/engine.py — 리스크 엔진

신호(Signal) → 주문(Order) 변환의 유일한 경로다.
전략은 수량을 계산할 권한이 없고, 집행 레이어는 한도를 검사하지 않는다.
모든 차단은 여기서 일어나며 사유가 기록된다.

검사 순서 (치명적·저비용 우선)
  1. 킬스위치
  2. 손절가 유무
  3. 일간·주간 손실한도
  4. 동일 종목 중복
  5. 포지션 수·섹터 한도
  6. 상관관계
  7. 포지션 사이징
  8. 증거금 버퍼
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

import pandas as pd

from trading.execution.base import make_idempotency_key
from trading.risk import correlation as corr_mod
from trading.risk import limits
from trading.risk.sizing import SizingResult, calculate
from trading.types import (
    AccountState, BlockedSignal, BlockReason, Context, Order, OrderStatus,
    Position, Side, Signal,
)


@dataclass
class RiskDecision:
    signal: Signal
    order: Optional[Order] = None
    blocked: Optional[BlockedSignal] = None
    sizing: Optional[SizingResult] = None

    @property
    def approved(self) -> bool:
        return self.order is not None


@dataclass
class RiskReport:
    decisions: List[RiskDecision] = field(default_factory=list)
    kill_switch_active: bool = False

    @property
    def orders(self) -> List[Order]:
        return [d.order for d in self.decisions if d.order is not None]

    @property
    def blocked(self) -> List[BlockedSignal]:
        return [d.blocked for d in self.decisions if d.blocked is not None]

    def summary(self) -> str:
        lines = [f"승인 {len(self.orders)}건 / 차단 {len(self.blocked)}건"]
        if self.kill_switch_active:
            lines.insert(0, "킬스위치 작동 중 — 신규진입 전면 차단")
        for d in self.decisions:
            if d.order is not None:
                lines.append(
                    f"  [승인] {d.order.symbol} {d.order.side.value} "
                    f"{d.order.quantity:g} (리스크 {d.sizing.risk_pct:.2f}%)"
                )
            elif d.blocked is not None:
                lines.append(
                    f"  [차단] {d.blocked.signal.symbol} "
                    f"{d.blocked.reason.value}: {d.blocked.detail}"
                )
        return "\n".join(lines)


class RiskEngine:
    def __init__(self, settings) -> None:
        self.st = settings
        self.risk = settings.risk

    # ══════════════════════════════════════════════
    # 단일 신호
    # ══════════════════════════════════════════════
    def evaluate(
        self,
        signal: Signal,
        account: AccountState,
        ctx: Context,
        *,
        price_history: Optional[Mapping[str, pd.Series]] = None,
        extra_positions: Optional[Mapping[str, Position]] = None,
        extra_margin: float = 0.0,
    ) -> RiskDecision:
        """신호 1건을 주문으로 변환하거나 차단한다.

        extra_positions / extra_margin 은 같은 사이클에서 이미 승인된
        주문의 영향을 누적 반영하기 위한 인자다.
        """
        positions: Dict[str, Position] = {**account.positions, **(extra_positions or {})}

        # 1. 킬스위치
        v = limits.kill_switch(self.risk.kill_switch_file)
        if v:
            return self._block(signal, v)

        # 2. 손절가
        if self.risk.require_stop_loss and not signal.is_valid:
            return self._block(signal, (BlockReason.NO_STOP_LOSS,
                                        "손절가가 없어 사이징 불가"))

        # 3. 손실 한도
        for v in (limits.daily_loss(account, self.risk.daily_loss_limit_pct),
                  limits.weekly_loss(account, self.risk.weekly_loss_limit_pct)):
            if v:
                return self._block(signal, v)

        # 4. 동일 종목 중복
        v = limits.already_held(positions, signal.symbol)
        if v:
            return self._block(signal, v)

        # 5. 포지션 수·섹터
        try:
            inst = self.st.instrument(signal.symbol)
        except Exception as e:
            return self._block(signal, (BlockReason.STALE_DATA,
                                        f"자산 설정 없음: {e}"))

        for v in (limits.max_positions(positions, self.risk.max_positions_total),
                  limits.sector_limit(positions, inst.sector,
                                      self.risk.max_positions_per_sector)):
            if v:
                return self._block(signal, v)

        # 6. 상관관계
        if price_history:
            c = corr_mod.check(
                signal.symbol, signal.side, positions, price_history,
                max_correlation=self.risk.max_correlation,
                lookback=self.risk.correlation_lookback_days,
            )
            if not c.passed:
                return self._block(signal, (BlockReason.CORRELATION, c.detail))

        # 7. 사이징
        sizing = calculate(
            signal,
            equity=account.equity,
            risk_per_trade_pct=self.risk.risk_per_trade_pct,
            multiplier=inst.multiplier,
            margin_rate=inst.margin_rate,
        )
        if not sizing.ok:
            return self._block(signal, (BlockReason.SIZE_TOO_SMALL, sizing.reason),
                               sizing=sizing)

        # 8. 증거금 버퍼
        v = limits.margin_buffer(
            account.equity, account.margin_used + extra_margin,
            sizing.required_margin, self.st.margin_buffer_pct,
        )
        if v:
            return self._block(signal, v, sizing=sizing)

        return RiskDecision(signal=signal, order=self._order(signal, sizing, ctx),
                            sizing=sizing)

    # ══════════════════════════════════════════════
    # 복수 신호 (슬롯 경쟁)
    # ══════════════════════════════════════════════
    def evaluate_all(
        self,
        signals: Sequence[Signal],
        account: AccountState,
        ctx: Context,
        *,
        price_history: Optional[Mapping[str, pd.Series]] = None,
    ) -> RiskReport:
        """여러 후보를 강도 내림차순으로 처리한다.

        포지션 슬롯·증거금이 한정되어 있으므로 처리 순서가 결과를 바꾼다.
        강도가 높은 후보에 우선권을 준다(강도는 사이즈가 아니라 순위에 쓰인다).
        """
        report = RiskReport(
            kill_switch_active=limits.kill_switch(self.risk.kill_switch_file) is not None
        )
        approved: Dict[str, Position] = {}
        used_margin = 0.0

        for sig in sorted(signals, key=lambda s: s.strength, reverse=True):
            d = self.evaluate(
                sig, account, ctx,
                price_history=price_history,
                extra_positions=approved,
                extra_margin=used_margin,
            )
            report.decisions.append(d)
            if d.approved and d.sizing is not None:
                inst = self.st.instrument(sig.symbol)
                approved[sig.symbol] = Position(
                    symbol=sig.symbol, side=sig.side, quantity=d.sizing.quantity,
                    avg_price=sig.entry, stop_price=sig.stop,
                    target_price=sig.target, sector=inst.sector,
                    strategy=sig.strategy, opened_at=ctx.now,
                )
                used_margin += d.sizing.required_margin
        return report

    # ══════════════════════════════════════════════
    def _order(self, signal: Signal, sizing: SizingResult, ctx: Context) -> Order:
        ex = self.st.execution or {}
        order_type = str(ex.get("order_type", "limit"))
        offset = float(ex.get("limit_offset_pct", 0.0)) / 100.0

        limit_price = None
        if order_type == "limit":
            # 롱은 진입가보다 약간 높게, 숏은 약간 낮게 걸어 체결 확률을 높인다
            sign = 1 if signal.side is Side.LONG else -1
            limit_price = round(signal.entry * (1 + sign * offset), 6)

        return Order(
            symbol=signal.symbol,
            side=signal.side,
            quantity=sizing.quantity,
            order_type=order_type,
            limit_price=limit_price,
            stop_price=signal.stop,
            idempotency_key=make_idempotency_key(
                signal.symbol, signal.side, signal.strategy, ctx.now
            ),
            status=OrderStatus.PENDING,
            strategy=signal.strategy,
            meta={
                "risk_amount": sizing.risk_amount,
                "risk_pct": sizing.risk_pct,
                "notional": sizing.notional,
                "required_margin": sizing.required_margin,
                "multipliers": sizing.multipliers,
                "target": signal.target,
                "signal_reason": signal.reason,
                "signal_meta": dict(signal.meta),
                "ttl_minutes": int(ex.get("order_ttl_minutes", signal.ttl_minutes)),
            },
        )

    @staticmethod
    def _block(signal: Signal, violation, sizing: Optional[SizingResult] = None
               ) -> RiskDecision:
        reason, detail = violation
        return RiskDecision(
            signal=signal,
            blocked=BlockedSignal(signal=signal, reason=reason, detail=detail),
            sizing=sizing,
        )
