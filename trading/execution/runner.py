"""
trading/execution/runner.py — 거래 사이클 실행기

한 사이클의 순서
  1. 데이터 수집·품질검증
  2. 헬스체크 — CRITICAL 이면 거래 중단(킬스위치 시 전 포지션 청산)
  3. 손절·목표 도달 포지션 청산
  4. 트레일링 스톱 갱신
  5. TTL 초과 미체결 주문 취소
  6. 신호 생성 → 리스크 심사 → 주문 제출
  7. 거래일지 기록

실거래와 페이퍼는 브로커 객체만 다르다. 이 실행기는 어느 쪽인지 모른다.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Mapping, Optional

import pandas as pd

from trading.data import load_ohlcv
from trading.data.base import DataQualityError
from trading.data.quality import QualityPolicy
from trading.execution.base import BrokerBase
from trading.execution.paper import PaperBroker
from trading.features import compute_features, feature_params_from
from trading.journal import Journal
from trading.monitor import HealthReport, check as health_check
from trading.risk import RiskEngine
from trading.signals import build, evaluate
from trading.types import Context, Side

log = logging.getLogger(__name__)


@dataclass
class CycleReport:
    now: datetime
    prices: Dict[str, float] = field(default_factory=dict)
    health: Optional[HealthReport] = None
    closed: List[dict] = field(default_factory=list)
    orders: List[dict] = field(default_factory=list)
    blocked: Dict[str, int] = field(default_factory=dict)
    trailing_updates: List[str] = field(default_factory=list)
    expired_orders: int = 0
    data_errors: Dict[str, str] = field(default_factory=dict)
    halted: bool = False
    account_equity: float = 0.0

    def summary(self) -> str:
        lines = [f"사이클 {self.now:%Y-%m-%d %H:%M} UTC / 자본 {self.account_equity:,.2f}"]
        if self.health is not None:
            lines.append("  " + self.health.summary().replace("\n", "\n  "))
        if self.halted:
            lines.append("  거래 중단 — 신규진입 수행하지 않음")
        for e in self.closed:
            lines.append(f"  [청산] {e['symbol']} {e.get('reason')} "
                         f"손익 {e.get('pnl', 0):+,.2f}")
        for u in self.trailing_updates:
            lines.append(f"  [스톱] {u}")
        for o in self.orders:
            lines.append(f"  [주문] {o['symbol']} {o['side']} {o['quantity']:g} "
                         f"(리스크 {o.get('risk_pct', 0):.2f}%)")
        if self.expired_orders:
            lines.append(f"  [취소] TTL 초과 {self.expired_orders}건")
        for reason, n in self.blocked.items():
            lines.append(f"  [차단] {reason} {n}건")
        for sym, err in self.data_errors.items():
            lines.append(f"  [데이터] {sym}: {err}")
        if not (self.closed or self.orders or self.blocked):
            lines.append("  변동 없음")
        return "\n".join(lines)


class TradingSession:
    def __init__(
        self,
        settings,
        *,
        broker: Optional[BrokerBase] = None,
        journal: Optional[Journal] = None,
        provider: str = "yfinance",
    ) -> None:
        self.st = settings
        self.provider = provider
        self.signal_engine = build(settings)
        self.risk = RiskEngine(settings)
        self.journal = journal or Journal()
        self.fparams = feature_params_from(settings)

        if broker is not None:
            self.broker = broker
        else:
            if settings.is_live:
                raise RuntimeError(
                    "실거래 브로커 어댑터는 구현되지 않았습니다. "
                    "페이퍼 검증 완료 후 별도 승인 하에 추가합니다."
                )
            self.broker = PaperBroker(
                settings.equity,
                multipliers={i.symbol: i.multiplier for i in settings.universe},
                margin_rates={i.symbol: i.margin_rate for i in settings.universe},
            )

    # ══════════════════════════════════════════════
    def cycle(self, now: Optional[datetime] = None) -> CycleReport:
        now = now or datetime.now(timezone.utc)
        rep = CycleReport(now=now)
        policy = QualityPolicy(allow_stale=False)

        # ── 1. 데이터 ────────────────────────────
        feats: Dict[str, pd.DataFrame] = {}
        last_bars: Dict[str, datetime] = {}
        for inst in self.st.active_universe:
            try:
                df, qr = load_ohlcv(inst.symbol, self.st.timeframe,
                                    provider=self.provider, policy=policy,
                                    strict=True, now=now)
            except DataQualityError as e:
                rep.data_errors[inst.symbol] = str(e)[:200]
                continue
            feat = compute_features(df, self.fparams)
            feats[inst.symbol] = feat
            rep.prices[inst.symbol] = float(feat["close"].iloc[-1])
            last_bars[inst.symbol] = feat.index[-1].to_pydatetime()

        if hasattr(self.broker, "set_prices"):
            self.broker.set_prices(rep.prices)
        if hasattr(self.broker, "roll_period"):
            self.broker.roll_period(now)

        account = self.broker.account()
        rep.account_equity = account.equity

        # ── 2. 헬스체크 ──────────────────────────
        rep.health = health_check(self.st, account,
                                  last_bar_times=last_bars, now=now)
        kill = any(i.code == "KILL_SWITCH" for i in rep.health.critical)
        if kill and hasattr(self.broker, "close_all"):
            for o in self.broker.close_all():
                rep.closed.append({"symbol": o.symbol, "reason": "킬스위치 청산",
                                   "pnl": o.meta.get("pnl", 0.0)})
            self.journal.notify("킬스위치 작동",
                                "전 포지션을 청산하고 신규진입을 차단했습니다.")
        if not rep.health.tradeable:
            rep.halted = True

        # ── 3. 손절·목표 청산 ────────────────────
        if hasattr(self.broker, "check_stops"):
            for o in self.broker.check_stops():
                entry = o.meta.get("entry_price")
                rec = {"symbol": o.symbol, "reason": o.meta.get("reason"),
                       "pnl": o.meta.get("pnl", 0.0),
                       "price": o.avg_fill_price, "entry": entry}
                rep.closed.append(rec)
                self.journal.record_trade(
                    event="청산", symbol=o.symbol, side=o.side.value,
                    quantity=o.quantity, price=o.avg_fill_price,
                    strategy=o.strategy, pnl=o.meta.get("pnl"),
                    commission=o.meta.get("commission"),
                    reason=o.meta.get("reason"),
                )

        # ── 4. 트레일링 스톱 ─────────────────────
        if hasattr(self.broker, "update_stop"):
            for sym, pos in self.broker.positions().items():
                feat = feats.get(sym)
                if feat is None or pd.isna(feat["atr"].iloc[-1]):
                    continue
                atr = float(feat["atr"].iloc[-1])
                mult = float(self.fparams.get("atr_stop_mult", 2.5))
                if pos.side is Side.LONG:
                    candidate = float(feat["high"].iloc[-1]) - mult * atr
                else:
                    candidate = float(feat["low"].iloc[-1]) + mult * atr
                if self.broker.update_stop(sym, candidate):
                    rep.trailing_updates.append(f"{sym} → {candidate:,.2f}")

        # ── 5. TTL 만료 ──────────────────────────
        if hasattr(self.broker, "expire_orders"):
            rep.expired_orders = len(self.broker.expire_orders(now))

        # ── 6. 신호·주문 ─────────────────────────
        if not rep.halted and feats:
            account = self.broker.account()
            ctx = Context(now=now, account=account)
            candidates = []
            for sym, feat in feats.items():
                if sym in account.positions:
                    continue
                res = evaluate(self.signal_engine, sym, feat, ctx)
                for b in res.blocked:
                    rep.blocked[b.reason.value] = rep.blocked.get(b.reason.value, 0) + 1
                if res.signal is not None:
                    candidates.append(res.signal)

            if candidates:
                history = {s: f["close"] for s, f in feats.items()}
                risk_rep = self.risk.evaluate_all(candidates, account, ctx,
                                                  price_history=history)
                for b in risk_rep.blocked:
                    rep.blocked[b.reason.value] = rep.blocked.get(b.reason.value, 0) + 1
                for order in risk_rep.orders:
                    placed = self.broker.place_order(order)
                    rec = {"symbol": placed.symbol, "side": placed.side.value,
                           "quantity": placed.quantity,
                           "status": placed.status.value,
                           "risk_pct": placed.meta.get("risk_pct", 0.0)}
                    rep.orders.append(rec)
                    self.journal.record_trade(
                        event="진입", symbol=placed.symbol, side=placed.side.value,
                        quantity=placed.quantity, price=placed.avg_fill_price,
                        stop=placed.stop_price, target=placed.meta.get("target"),
                        strategy=placed.strategy,
                        commission=placed.meta.get("entry_commission"),
                        risk_pct=placed.meta.get("risk_pct"),
                        notional=placed.meta.get("notional"),
                        reason=placed.meta.get("signal_reason"),
                    )

        # ── 7. 기록 ──────────────────────────────
        # 거래가 없어도 상태를 저장한다. 일·주 손익 경계 추적이 유지되어야 하고,
        # 상태 파일이 없으면 자동화 환경에서 커밋할 대상도 없다.
        if hasattr(self.broker, "save"):
            self.broker.save()

        final = self.broker.account()
        rep.account_equity = final.equity
        self.journal.record_cycle({
            "equity": final.equity,
            "positions": list(final.positions),
            "orders": rep.orders,
            "closed": rep.closed,
            "blocked": rep.blocked,
            "health": [i.code for i in rep.health.issues] if rep.health else [],
            "halted": rep.halted,
            "data_errors": rep.data_errors,
        })
        if rep.health and rep.health.critical:
            self.journal.notify(
                "헬스체크 CRITICAL",
                "\n".join(str(i) for i in rep.health.critical),
            )
        return rep
