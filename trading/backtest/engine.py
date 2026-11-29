"""
trading/backtest/engine.py — 이벤트 드리븐 백테스터

전략·리스크 모듈을 실거래와 **동일한 코드로** 재사용한다.
백테스트 전용 로직을 따로 두면 두 경로가 갈라져 검증 의미가 사라진다.

봉 처리 순서 (룩어헤드 차단의 핵심)
    1. 보유 포지션 청산 판정 — '전 봉 종료 시점의 손절가' 기준
    2. 트레일링 스톱 갱신 — 현재 봉 반영 (다음 봉부터 적용)
    3. 전 봉에서 생성된 주문 체결 — 현재 봉 시가 + 슬리피지
    4. 현재 봉 종가로 신호 생성
    5. 리스크 심사 → 다음 봉 체결 대기 주문 등록
    6. 자본 기록

신호는 종가로 만들고 체결은 다음 봉 시가에 한다.
같은 봉 종가로 체결하면 '종가를 보고 그 종가에 사는' 불가능한 거래가 된다.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

import pandas as pd

from trading.backtest.costs import CostModel
from trading.backtest.metrics import Metrics, Trade, compute, monthly_table
from trading.backtest.portfolio import OpenPosition, Portfolio
from trading.features import compute_features, feature_params_from, required_bars
from trading.risk import RiskEngine
from trading.signals import SignalEngine, build, evaluate
from trading.types import AccountState, Context, Order, Side

log = logging.getLogger(__name__)


def _utc(ts) -> pd.Timestamp:
    """tz 유무와 무관하게 UTC Timestamp 로 변환한다."""
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")


@dataclass
class BacktestResult:
    metrics: Metrics
    equity: pd.Series
    trades: List[Trade]
    blocked_counts: Dict[str, int] = field(default_factory=dict)
    signals_generated: int = 0
    orders_filled: int = 0
    orders_cancelled: int = 0
    monthly: pd.DataFrame = field(default_factory=pd.DataFrame)
    params: Dict = field(default_factory=dict)

    @property
    def fill_rate(self) -> Optional[float]:
        total = self.orders_filled + self.orders_cancelled
        return self.orders_filled / total * 100 if total else None


class Backtester:
    def __init__(
        self,
        settings,
        *,
        cost: Optional[CostModel] = None,
        engine: Optional[SignalEngine] = None,
        risk: Optional[RiskEngine] = None,
    ) -> None:
        self.st = settings
        self.cost = cost or CostModel.from_settings(settings.execution or {})
        self.signal_engine = engine or build(settings)
        self.risk = risk or RiskEngine(settings)

    # ══════════════════════════════════════════════
    def run(
        self,
        data: Mapping[str, pd.DataFrame],
        *,
        start: Optional[pd.Timestamp] = None,
        end: Optional[pd.Timestamp] = None,
        warmup: Optional[int] = None,
    ) -> BacktestResult:
        fparams = feature_params_from(self.st)
        feats = {s: compute_features(df, fparams)
                 for s, df in data.items() if len(df)}
        if not feats:
            raise ValueError("백테스트할 데이터가 없습니다")

        warmup = warmup if warmup is not None else max(
            required_bars(fparams), self.signal_engine.required_bars()
        )

        timeline = sorted(set().union(*[f.index for f in feats.values()]))
        if start is not None:
            timeline = [t for t in timeline if t >= _utc(start)]
        if end is not None:
            timeline = [t for t in timeline if t <= _utc(end)]
        if not timeline:
            raise ValueError("지정 구간에 데이터가 없습니다")

        pf = Portfolio(self.st.equity, self.cost)
        pending: List[Order] = []
        equity_points: Dict[pd.Timestamp, float] = {}
        blocked: Dict[str, int] = {}
        signals_n = filled_n = cancelled_n = 0

        # 각 심볼의 위치 인덱스를 미리 구해 반복 탐색을 피한다
        positions_idx = {s: {ts: i for i, ts in enumerate(f.index)}
                         for s, f in feats.items()}

        for ts in timeline:
            pf.roll_period(ts)
            bars = {s: feats[s].loc[ts] for s in feats if ts in positions_idx[s]}
            closes = {s: float(b["close"]) for s, b in bars.items()}

            # ── 1. 청산 판정 ─────────────────────
            for sym in list(pf.positions):
                bar = bars.get(sym)
                if bar is None:
                    continue
                pf.positions[sym].bars_held += 1
                hit = pf.check_exit(sym, bar)
                if hit is not None:
                    level, reason = hit
                    pos = pf.positions[sym]
                    # 시가가 이미 손절·목표를 지나쳤으면(갭) 그 시가로 체결된다.
                    # 손절가에 체결된다고 가정하면 갭 손실을 과소평가한다.
                    open_px = float(bar["open"])
                    gapped = (
                        (pos.side is Side.LONG and open_px <= level)
                        if reason == "손절" else
                        (pos.side is Side.LONG and open_px >= level)
                    ) if pos.side is Side.LONG else (
                        (open_px >= level) if reason == "손절" else (open_px <= level)
                    )
                    ref = open_px if gapped else level
                    fill = self.cost.fill_price(ref, pos.side, entering=False)
                    pf.close(sym, fill, ts, reason + ("(갭)" if gapped else ""))

            # ── 2. 트레일링 갱신 ─────────────────
            for sym in list(pf.positions):
                bar = bars.get(sym)
                if bar is not None and pd.notna(bar.get("atr")):
                    pf.update_trailing(sym, bar, float(bar["atr"]))

            # ── 3. 대기 주문 체결 (현재 봉 시가) ─
            for order in pending:
                bar = bars.get(order.symbol)
                if bar is None or order.symbol in pf.positions:
                    cancelled_n += 1
                    continue
                fill = self.cost.fill_price(float(bar["open"]), order.side,
                                            entering=True)
                inst = self.st.instrument(order.symbol)
                stop = order.stop_price
                if stop is None or (order.side is Side.LONG and stop >= fill) or \
                   (order.side is Side.SHORT and stop <= fill):
                    # 시가 갭으로 손절가가 이미 무효 — 진입하지 않는다
                    cancelled_n += 1
                    continue
                smeta = order.meta.get("signal_meta") or {}
                pf.open(OpenPosition(
                    symbol=order.symbol, side=order.side, quantity=order.quantity,
                    entry_price=fill, entry_time=ts, stop=stop,
                    target=order.meta.get("target"), sector=inst.sector,
                    strategy=order.strategy, multiplier=inst.multiplier,
                    margin_rate=inst.margin_rate,
                    trailing=bool(smeta.get("trailing_stop", False)),
                    atr_mult=float(smeta.get("atr_stop_mult", 2.5)),
                    risk_amount=float(order.meta.get("risk_amount", 0.0)),
                ))
                filled_n += 1
            pending = []

            # ── 4~5. 신호 생성 및 리스크 심사 ────
            if len(equity_points) >= warmup:
                account = pf.account_state(closes)
                ctx = Context(now=ts.to_pydatetime(), account=account)
                candidates = []
                for sym, feat in feats.items():
                    if sym not in bars or sym in pf.positions:
                        continue
                    i = positions_idx[sym][ts]
                    if i < warmup:
                        continue
                    res = evaluate(self.signal_engine, sym, feat.iloc[: i + 1], ctx)
                    for b in res.blocked:
                        blocked[b.reason.value] = blocked.get(b.reason.value, 0) + 1
                    if res.signal is not None:
                        candidates.append(res.signal)
                        signals_n += 1

                if candidates:
                    history = {s: feats[s]["close"].iloc[: positions_idx[s][ts] + 1]
                               for s in feats if ts in positions_idx[s]}
                    report = self.risk.evaluate_all(candidates, account, ctx,
                                                    price_history=history)
                    for b in report.blocked:
                        blocked[b.reason.value] = blocked.get(b.reason.value, 0) + 1
                    pending = list(report.orders)

            # ── 6. 자본 기록 ─────────────────────
            equity_points[ts] = pf.equity(closes)

        # 기간 종료 시 잔여 포지션 청산
        last_closes = {s: float(feats[s]["close"].iloc[-1]) for s in feats}
        pf.close_all(last_closes, timeline[-1])

        equity = pd.Series(equity_points).sort_index()
        equity.index = pd.DatetimeIndex(equity.index)
        metrics = compute(equity, pf.trades, initial_equity=self.st.equity)

        return BacktestResult(
            metrics=metrics, equity=equity, trades=pf.trades,
            blocked_counts=blocked, signals_generated=signals_n,
            orders_filled=filled_n, orders_cancelled=cancelled_n,
            monthly=monthly_table(equity),
            params={
                "symbols": sorted(feats),
                "warmup": warmup,
                "feature_params": fparams,
                "slippage_pct": self.cost.slippage_pct,
                "commission_per_share": self.cost.commission_per_share,
                "risk_per_trade_pct": self.st.risk.risk_per_trade_pct,
                "strategies": {s.name: s.params
                               for s in self.signal_engine.strategies},
            },
        )
