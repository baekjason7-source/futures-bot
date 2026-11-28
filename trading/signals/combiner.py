"""
trading/signals/combiner.py — 신호 결합

여러 전략의 신호를 가중치로 합산해 최종 신호 1건을 만든다.

규칙
  1. 전략별 점수 = 가중치 × 신호 강도
  2. 양방향 신호가 동시에 나오고 점수 차이가 작으면 **거래하지 않는다**
     (전략 간 판단이 엇갈리는 구간은 기대값이 가장 낮다)
  3. 뉴스 센티먼트는 독립 신호가 아니라 강도 조정·차단에만 쓴다
  4. 이벤트 가드가 차단하면 신호를 버리고 차단 사유를 기록한다
  5. 차단된 신호는 폐기하지 않고 BlockedSignal 로 남겨 리포트에 집계한다
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import pandas as pd

from trading.signals.base import StrategyBase
from trading.signals.event_guard import EventGuard, GuardDecision
from trading.types import BlockedSignal, BlockReason, Context, Side, Signal

# 양방향 점수 차이가 이 값 미만이면 판단 불일치로 보고 거래하지 않는다
CONFLICT_MARGIN = 0.10


@dataclass
class CombineResult:
    signal: Optional[Signal] = None
    blocked: List[BlockedSignal] = field(default_factory=list)
    contributions: Dict[str, float] = field(default_factory=dict)
    guard: Optional[GuardDecision] = None
    note: str = ""

    @property
    def has_signal(self) -> bool:
        return self.signal is not None


def combine(
    symbol: str,
    df: pd.DataFrame,
    ctx: Context,
    strategies: Sequence[StrategyBase],
    weights: Dict[str, float],
    *,
    guard: Optional[EventGuard] = None,
    sentiment_cfg: Optional[dict] = None,
) -> CombineResult:
    res = CombineResult()

    # ── 1. 전략별 신호 수집 ──────────────────────
    raw: List[tuple] = []          # (score, Signal)
    for st in strategies:
        w = float(weights.get(st.name, 0.0))
        if w <= 0:
            continue
        sig = st.generate(symbol, df, ctx)
        if sig is None:
            continue
        if not sig.is_valid:
            res.blocked.append(BlockedSignal(
                sig, BlockReason.NO_STOP_LOSS,
                f"{st.name}: 손절가 없는 신호",
            ))
            continue
        score = w * sig.strength
        raw.append((score, sig))
        res.contributions[st.name] = score

    if not raw:
        res.note = "신호 없음"
        return res

    # ── 2. 방향 결정 ─────────────────────────────
    long_score = sum(s for s, sig in raw if sig.side is Side.LONG)
    short_score = sum(s for s, sig in raw if sig.side is Side.SHORT)

    if long_score > 0 and short_score > 0:
        if abs(long_score - short_score) < CONFLICT_MARGIN:
            for _, sig in raw:
                res.blocked.append(BlockedSignal(
                    sig, BlockReason.DIRECTION_CONFLICT,
                    f"전략 간 방향 불일치 (롱 {long_score:.3f} / 숏 {short_score:.3f})",
                ))
            res.note = "방향 불일치로 거래 보류"
            return res

    side = Side.LONG if long_score >= short_score else Side.SHORT
    net = abs(long_score - short_score) if (long_score and short_score) \
        else max(long_score, short_score)

    # 선택된 방향 중 점수가 가장 높은 신호를 기준으로 삼는다
    same_side = [(s, sig) for s, sig in raw if sig.side is side]
    base_score, base = max(same_side, key=lambda x: x[0])

    # 반대 방향 신호는 차단 기록으로 남긴다
    for s, sig in raw:
        if sig.side is not side:
            res.blocked.append(BlockedSignal(
                sig, BlockReason.DIRECTION_CONFLICT,
                f"반대 방향 신호 채택 (채택 {side.value}, 점수 {net:.3f})",
            ))

    strength = min(1.0, max(0.0, net))
    final = _rebuild(base, strength, extra={
        "combined_score": net,
        "contributions": dict(res.contributions),
        "base_strategy": base.strategy,
    })

    # ── 3. 센티먼트 조정 (독립 신호 아님) ────────
    final, blocked = _apply_sentiment(final, ctx, sentiment_cfg)
    if blocked is not None:
        res.blocked.append(blocked)
        res.note = "센티먼트 역방향으로 차단"
        return res

    # ── 4. 이벤트 가드 ───────────────────────────
    if guard is not None:
        decision = guard.assess(symbol, ctx.now)
        res.guard = decision
        if decision.active:
            final.meta["event_size_multiplier"] = decision.size_multiplier
            final.meta["event"] = decision.event.name
            if decision.block_new_entry:
                res.blocked.append(BlockedSignal(
                    final, BlockReason.EVENT_WINDOW, decision.reason,
                ))
                res.note = decision.reason
                return res

    res.signal = final
    return res


# ══════════════════════════════════════════════════

def _rebuild(base: Signal, strength: float, extra: dict) -> Signal:
    """강도만 바꾼 새 신호를 만든다(원본 불변)."""
    meta = {**base.meta, **extra}
    return Signal(
        symbol=base.symbol,
        side=base.side,
        strength=strength,
        entry=base.entry,
        stop=base.stop,
        target=base.target,
        strategy=base.strategy,
        reason=base.reason,
        ttl_minutes=base.ttl_minutes,
        created_at=base.created_at,
        meta=meta,
    )


def _apply_sentiment(
    sig: Signal, ctx: Context, cfg: Optional[dict]
) -> tuple[Signal, Optional[BlockedSignal]]:
    """뉴스 점수로 강도를 조정하거나 역방향 신호를 차단한다."""
    if not cfg or not cfg.get("enabled") or ctx.sentiment_score is None:
        return sig, None

    score = float(ctx.sentiment_score)
    boost = float(cfg.get("boost_threshold", 7))
    block = float(cfg.get("block_threshold", -7))
    cap = float(cfg.get("max_weight_adjust", 0.25))

    # 신호 방향과 센티먼트 방향 일치 여부
    aligned = (score >= boost and sig.side is Side.LONG) or \
              (score <= block and sig.side is Side.SHORT)
    opposed = (score <= block and sig.side is Side.LONG) or \
              (score >= boost and sig.side is Side.SHORT)

    if opposed:
        return sig, BlockedSignal(
            sig, BlockReason.SENTIMENT_BLOCK,
            f"뉴스 점수 {score:+.1f} 가 {sig.side.value} 신호와 역방향",
        )
    if aligned:
        adjusted = min(1.0, sig.strength * (1 + cap))
        return _rebuild(sig, adjusted,
                        {"sentiment_score": score, "sentiment": "강화"}), None
    return sig, None
