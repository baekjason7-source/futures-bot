"""
trading/execution/paper.py — 페이퍼 브로커

실제 주문을 전송하지 않고 체결을 모사한다. 상태는 JSON 파일에 저장되어
매일 실행되는 사이클 사이에 유지된다(컨테이너·프로세스 재시작에도 보존).

실브로커와 동일한 BrokerBase 인터페이스를 구현하므로 상위 레이어는
어느 브로커인지 알지 못한다.

체결 모델
  시장가 : 현재가 + 슬리피지
  지정가 : 지정가가 현재가보다 유리하면 현재가, 불리하면 미체결 대기(TTL)
  멱등성 : 동일 idempotency_key 재제출 시 기존 주문을 반환하고 재체결하지 않음
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Mapping, Optional

from trading.backtest.costs import CostModel
from trading.execution.base import BrokerBase
from trading.types import (
    AccountState, Order, OrderStatus, Position, Side,
)

log = logging.getLogger(__name__)

STATE_PATH = Path("data/paper_state.json")


class PaperBroker(BrokerBase):
    name = "paper"
    supports_short = True

    def __init__(
        self,
        initial_equity: float,
        *,
        cost: Optional[CostModel] = None,
        state_path: Path | str = STATE_PATH,
        prices: Optional[Mapping[str, float]] = None,
        multipliers: Optional[Mapping[str, float]] = None,
        margin_rates: Optional[Mapping[str, float]] = None,
    ) -> None:
        self.initial_equity = float(initial_equity)
        self.cost = cost or CostModel()
        self.state_path = Path(state_path)
        self._prices: Dict[str, float] = dict(prices or {})
        self.multipliers = dict(multipliers or {})
        self.margin_rates = dict(margin_rates or {})

        self.realized_pnl = 0.0
        self.realized_today = 0.0
        self.realized_week = 0.0
        self._positions: Dict[str, Position] = {}
        self._orders: Dict[str, Order] = {}     # idempotency_key → Order
        self._day: Optional[str] = None
        self._week: Optional[str] = None
        self.load()

    # ══════════════════════════════════════════════
    # 시세 주입 (사이클마다 최신가를 넣어준다)
    # ══════════════════════════════════════════════
    def set_prices(self, prices: Mapping[str, float]) -> None:
        self._prices.update({k: float(v) for k, v in prices.items()})

    def get_price(self, symbol: str) -> float:
        if symbol not in self._prices:
            raise KeyError(f"{symbol} 현재가가 주입되지 않았습니다 (set_prices 선행)")
        return self._prices[symbol]

    def _mult(self, symbol: str) -> float:
        return float(self.multipliers.get(symbol, 1.0))

    def _margin_rate(self, symbol: str) -> float:
        return float(self.margin_rates.get(symbol, 1.0))

    # ══════════════════════════════════════════════
    # 기간 경계
    # ══════════════════════════════════════════════
    def roll_period(self, now: Optional[datetime] = None) -> None:
        now = now or datetime.now(timezone.utc)
        day = now.date().isoformat()
        iso = now.isocalendar()
        week = f"{iso.year}-W{iso.week:02d}"
        if self._day is not None and day != self._day:
            self.realized_today = 0.0
        if self._week is not None and week != self._week:
            self.realized_week = 0.0
        self._day, self._week = day, week

    # ══════════════════════════════════════════════
    # 주문
    # ══════════════════════════════════════════════
    def place_order(self, order: Order) -> Order:
        existing = self._orders.get(order.idempotency_key)
        if existing is not None:
            log.info("중복 주문 차단 (멱등키 %s) — 기존 주문 반환",
                     order.idempotency_key)
            return existing

        self._orders[order.idempotency_key] = order
        order.status = OrderStatus.SUBMITTED
        order.broker_order_id = f"paper-{len(self._orders):06d}"

        price = self._prices.get(order.symbol)
        if price is None:
            log.warning("%s 현재가 없음 — 미체결 대기", order.symbol)
            return order

        if order.order_type == "limit" and order.limit_price is not None:
            favourable = (price <= order.limit_price) if order.side is Side.LONG \
                else (price >= order.limit_price)
            if not favourable:
                log.info("%s 지정가 미도달 (현재가 %.4f / 지정가 %.4f) — 대기",
                         order.symbol, price, order.limit_price)
                return order

        self._fill(order, price)
        self.save()
        return order

    def _fill(self, order: Order, reference: float) -> None:
        fill = self.cost.fill_price(reference, order.side, entering=True)
        fee = self.cost.commission(order.quantity)
        self._apply_pnl(-fee)

        self._positions[order.symbol] = Position(
            symbol=order.symbol, side=order.side, quantity=order.quantity,
            avg_price=fill, stop_price=order.stop_price,
            target_price=order.meta.get("target"),
            sector=str(order.meta.get("sector", "UNKNOWN")),
            strategy=order.strategy, opened_at=order.created_at,
        )
        order.status = OrderStatus.FILLED
        order.filled_qty = order.quantity
        order.avg_fill_price = fill
        order.meta["entry_commission"] = fee
        log.info("체결: %s %s %g @ %.4f (수수료 %.4f)",
                 order.symbol, order.side.value, order.quantity, fill, fee)

    def cancel_order(self, broker_order_id: str) -> bool:
        for o in self._orders.values():
            if o.broker_order_id == broker_order_id and \
                    o.status in (OrderStatus.SUBMITTED, OrderStatus.PENDING):
                o.status = OrderStatus.CANCELLED
                self.save()
                return True
        return False

    def open_orders(self) -> List[Order]:
        return [o for o in self._orders.values()
                if o.status in (OrderStatus.SUBMITTED, OrderStatus.PENDING)]

    def expire_orders(self, now: Optional[datetime] = None) -> List[Order]:
        """TTL 초과 미체결 주문을 취소한다."""
        now = now or datetime.now(timezone.utc)
        expired = []
        for o in self.open_orders():
            ttl = int(o.meta.get("ttl_minutes", 30))
            if now - o.created_at > timedelta(minutes=ttl):
                o.status = OrderStatus.CANCELLED
                expired.append(o)
                log.info("TTL 초과 취소: %s (%d분)", o.symbol, ttl)
        if expired:
            self.save()
        return expired

    # ══════════════════════════════════════════════
    # 포지션
    # ══════════════════════════════════════════════
    def positions(self) -> Dict[str, Position]:
        return dict(self._positions)

    def close_position(self, symbol: str, *, reason: str = "수동청산") -> Optional[Order]:
        pos = self._positions.pop(symbol, None)
        if pos is None:
            return None
        price = self._prices.get(symbol, pos.avg_price)
        exit_price = self.cost.fill_price(price, pos.side, entering=False)
        fee = self.cost.commission(pos.quantity)
        gross = pos.unrealized_pnl(exit_price, self._mult(symbol))
        self._apply_pnl(gross - fee)

        order = Order(
            symbol=symbol, side=Side.SHORT if pos.side is Side.LONG else Side.LONG,
            quantity=pos.quantity, order_type="market", limit_price=None,
            stop_price=None,
            idempotency_key=f"close-{symbol}-{datetime.now(timezone.utc).isoformat()}",
            status=OrderStatus.FILLED, filled_qty=pos.quantity,
            avg_fill_price=exit_price, strategy=pos.strategy,
            meta={"reason": reason, "pnl": gross - fee, "commission": fee,
                  "entry_price": pos.avg_price},
        )
        log.info("청산: %s @ %.4f (손익 %.2f, 사유 %s)",
                 symbol, exit_price, gross - fee, reason)
        self.save()
        return order

    def check_stops(self) -> List[Order]:
        """현재가가 손절·목표에 도달한 포지션을 청산한다."""
        closed = []
        for sym, pos in list(self._positions.items()):
            price = self._prices.get(sym)
            if price is None:
                continue
            reason = None
            if pos.stop_price is not None:
                if pos.side is Side.LONG and price <= pos.stop_price:
                    reason = "손절"
                elif pos.side is Side.SHORT and price >= pos.stop_price:
                    reason = "손절"
            if reason is None and pos.target_price is not None:
                if pos.side is Side.LONG and price >= pos.target_price:
                    reason = "목표"
                elif pos.side is Side.SHORT and price <= pos.target_price:
                    reason = "목표"
            if reason:
                o = self.close_position(sym, reason=reason)
                if o:
                    closed.append(o)
        return closed

    def update_stop(self, symbol: str, new_stop: float) -> bool:
        """트레일링 스톱 갱신 — 유리한 방향으로만 이동한다."""
        pos = self._positions.get(symbol)
        if pos is None or pos.stop_price is None:
            return False
        better = (new_stop > pos.stop_price) if pos.side is Side.LONG \
            else (new_stop < pos.stop_price)
        if better:
            pos.stop_price = new_stop
            self.save()
            return True
        return False

    # ══════════════════════════════════════════════
    # 계좌
    # ══════════════════════════════════════════════
    def account(self) -> AccountState:
        unreal = sum(
            p.unrealized_pnl(self._prices[s], self._mult(s))
            for s, p in self._positions.items() if s in self._prices
        )
        equity = self.initial_equity + self.realized_pnl + unreal
        margin = sum(
            p.quantity * self._prices.get(s, p.avg_price) * self._mult(s)
            * self._margin_rate(s)
            for s, p in self._positions.items()
        )
        return AccountState(
            equity=equity, cash=equity - margin, margin_used=margin,
            realized_pnl_today=self.realized_today,
            realized_pnl_week=self.realized_week,
            positions=self.positions(),
        )

    def _apply_pnl(self, amount: float) -> None:
        self.realized_pnl += amount
        self.realized_today += amount
        self.realized_week += amount

    # ══════════════════════════════════════════════
    # 상태 저장 (사이클 간 유지)
    # ══════════════════════════════════════════════
    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "initial_equity": self.initial_equity,
            "realized_pnl": self.realized_pnl,
            "realized_today": self.realized_today,
            "realized_week": self.realized_week,
            "day": self._day,
            "week": self._week,
            "positions": {
                s: {
                    "symbol": p.symbol, "side": p.side.value,
                    "quantity": p.quantity, "avg_price": p.avg_price,
                    "stop_price": p.stop_price, "target_price": p.target_price,
                    "sector": p.sector, "strategy": p.strategy,
                    "opened_at": p.opened_at.isoformat(),
                } for s, p in self._positions.items()
            },
            "order_keys": sorted(self._orders),
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        self.state_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def load(self) -> bool:
        if not self.state_path.exists():
            return False
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception as e:
            log.warning("페이퍼 상태 읽기 실패 (%s) — 초기 상태로 시작", e)
            return False

        self.initial_equity = float(data.get("initial_equity", self.initial_equity))
        self.realized_pnl = float(data.get("realized_pnl", 0.0))
        self.realized_today = float(data.get("realized_today", 0.0))
        self.realized_week = float(data.get("realized_week", 0.0))
        self._day, self._week = data.get("day"), data.get("week")

        self._positions = {}
        for s, p in (data.get("positions") or {}).items():
            self._positions[s] = Position(
                symbol=p["symbol"], side=Side(p["side"]),
                quantity=float(p["quantity"]), avg_price=float(p["avg_price"]),
                stop_price=p.get("stop_price"), target_price=p.get("target_price"),
                sector=p.get("sector", "UNKNOWN"), strategy=p.get("strategy", ""),
                opened_at=datetime.fromisoformat(p["opened_at"]),
            )
        # 멱등키만 복원한다(주문 본문은 사이클 종료 후 불필요)
        for key in data.get("order_keys") or []:
            self._orders.setdefault(key, Order(
                symbol="", side=Side.FLAT, quantity=0, order_type="market",
                limit_price=None, stop_price=None, idempotency_key=key,
                status=OrderStatus.FILLED,
            ))
        return True

    def reset(self) -> None:
        """상태 초기화 (페이퍼 재시작용)."""
        self.realized_pnl = self.realized_today = self.realized_week = 0.0
        self._positions.clear()
        self._orders.clear()
        self._day = self._week = None
        if self.state_path.exists():
            self.state_path.unlink()
