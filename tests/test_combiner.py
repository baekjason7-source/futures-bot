"""신호 결합 테스트"""

from datetime import datetime, timedelta, timezone
from typing import Optional

import pytest

from trading.signals.base import StrategyBase
from trading.signals.calendar import Event, EventCalendar
from trading.signals.combiner import CONFLICT_MARGIN, combine
from trading.signals.event_guard import EventGuard
from trading.types import AccountState, BlockReason, Context, Side, Signal
from tests.factories import feat_frame

UTC = timezone.utc
NOW = datetime(2026, 1, 1, tzinfo=UTC)
FOMC = Event(name="FOMC", at=datetime(2026, 1, 1, 12, 0, tzinfo=UTC))


class Stub(StrategyBase):
    """지정한 신호를 그대로 반환하는 테스트용 전략."""

    def __init__(self, name: str, signal: Optional[Signal]) -> None:
        super().__init__(params={}, weight=0.0)
        self.name = name
        self._signal = signal

    def required_bars(self) -> int:
        return 1

    def generate(self, symbol, df, ctx):
        return self._signal


def sig(side=Side.LONG, strength=1.0, strategy="s", entry=100.0, stop=None):
    if stop is None:
        stop = entry - 5 if side is Side.LONG else entry + 5
    return Signal(symbol="GLD", side=side, strength=strength,
                  entry=entry, stop=stop, strategy=strategy)


def ctx(sentiment=None):
    return Context(now=NOW, account=AccountState(equity=10000, cash=10000),
                   sentiment_score=sentiment)


DF = feat_frame()


# ── 기본 결합 ────────────────────────────────────

def test_단일신호_점수는_가중치곱강도():
    r = combine("GLD", DF, ctx(), [Stub("a", sig(strength=0.8))], {"a": 0.5})
    assert r.has_signal
    assert r.signal.strength == pytest.approx(0.4)
    assert r.contributions == {"a": pytest.approx(0.4)}


def test_같은방향_신호는_합산():
    strategies = [Stub("a", sig(strength=0.5)), Stub("b", sig(strength=0.5))]
    r = combine("GLD", DF, ctx(), strategies, {"a": 0.6, "b": 0.4})
    assert r.signal.strength == pytest.approx(0.5)      # 0.3 + 0.2


def test_강도_상한_1():
    strategies = [Stub("a", sig(strength=1.0)), Stub("b", sig(strength=1.0))]
    r = combine("GLD", DF, ctx(), strategies, {"a": 0.8, "b": 0.8})
    assert r.signal.strength == 1.0


def test_신호없으면_보류():
    r = combine("GLD", DF, ctx(), [Stub("a", None)], {"a": 1.0})
    assert not r.has_signal and r.note == "신호 없음"


def test_가중치0_전략은_제외():
    r = combine("GLD", DF, ctx(), [Stub("a", sig())], {"a": 0.0})
    assert not r.has_signal


def test_기준전략_기록():
    strategies = [Stub("weak", sig(strength=0.2)), Stub("strong", sig(strength=0.9))]
    r = combine("GLD", DF, ctx(), strategies, {"weak": 0.5, "strong": 0.5})
    assert r.signal.meta["base_strategy"] == r.signal.strategy


# ── 방향 불일치 ──────────────────────────────────

def test_방향불일치_점수차이작으면_거래보류():
    strategies = [Stub("a", sig(Side.LONG, 0.5)), Stub("b", sig(Side.SHORT, 0.5))]
    r = combine("GLD", DF, ctx(), strategies, {"a": 0.5, "b": 0.5})
    assert not r.has_signal
    assert "불일치" in r.note
    assert len(r.blocked) == 2
    assert all(b.reason is BlockReason.DIRECTION_CONFLICT for b in r.blocked)


def test_방향불일치_점수차이크면_우세방향_채택():
    strategies = [Stub("a", sig(Side.LONG, 1.0)), Stub("b", sig(Side.SHORT, 0.2))]
    r = combine("GLD", DF, ctx(), strategies, {"a": 0.8, "b": 0.2})
    assert r.has_signal and r.signal.side is Side.LONG
    assert r.signal.strength == pytest.approx(0.8 - 0.04)
    assert [b.signal.side for b in r.blocked] == [Side.SHORT]
    assert r.blocked[0].reason is BlockReason.DIRECTION_CONFLICT


def test_불일치_경계값():
    """점수 차이가 CONFLICT_MARGIN 미만이면 보류한다."""
    strategies = [Stub("a", sig(Side.LONG, 1.0)), Stub("b", sig(Side.SHORT, 1.0))]
    near = combine("GLD", DF, ctx(), strategies,
                   {"a": 0.5, "b": 0.5 - CONFLICT_MARGIN / 2})
    assert not near.has_signal
    far = combine("GLD", DF, ctx(), strategies,
                  {"a": 0.5, "b": 0.5 - CONFLICT_MARGIN * 2})
    assert far.has_signal


# ── 손절 없는 신호 ───────────────────────────────

def test_손절없는_신호는_차단기록():
    bad = Signal(symbol="GLD", side=Side.LONG, strength=1.0,
                 entry=100.0, stop=None, strategy="bad")
    r = combine("GLD", DF, ctx(), [Stub("bad", bad)], {"bad": 1.0})
    assert not r.has_signal
    assert r.blocked[0].reason is BlockReason.NO_STOP_LOSS


# ── 센티먼트 ─────────────────────────────────────

SENT = {"enabled": True, "boost_threshold": 7, "block_threshold": -7,
        "max_weight_adjust": 0.25}


def test_센티먼트_역방향이면_차단():
    r = combine("GLD", DF, ctx(sentiment=-9), [Stub("a", sig(Side.LONG))],
                {"a": 1.0}, sentiment_cfg=SENT)
    assert not r.has_signal
    assert r.blocked[-1].reason is BlockReason.SENTIMENT_BLOCK


def test_센티먼트_동방향이면_강화():
    base = combine("GLD", DF, ctx(), [Stub("a", sig(strength=0.6))], {"a": 1.0})
    boosted = combine("GLD", DF, ctx(sentiment=9), [Stub("a", sig(strength=0.6))],
                      {"a": 1.0}, sentiment_cfg=SENT)
    assert boosted.signal.strength == pytest.approx(base.signal.strength * 1.25)
    assert boosted.signal.meta["sentiment"] == "강화"


def test_센티먼트_강화도_상한1():
    r = combine("GLD", DF, ctx(sentiment=9), [Stub("a", sig(strength=1.0))],
                {"a": 1.0}, sentiment_cfg=SENT)
    assert r.signal.strength == 1.0


def test_센티먼트_중립이면_변화없음():
    r = combine("GLD", DF, ctx(sentiment=0), [Stub("a", sig(strength=0.6))],
                {"a": 1.0}, sentiment_cfg=SENT)
    assert r.signal.strength == pytest.approx(0.6)
    assert "sentiment" not in r.signal.meta


def test_센티먼트_비활성시_무시():
    r = combine("GLD", DF, ctx(sentiment=-9), [Stub("a", sig(Side.LONG))],
                {"a": 1.0}, sentiment_cfg={"enabled": False})
    assert r.has_signal


def test_숏신호는_음수점수와_동방향():
    r = combine("GLD", DF, ctx(sentiment=-9), [Stub("a", sig(Side.SHORT, 0.6))],
                {"a": 1.0}, sentiment_cfg=SENT)
    assert r.has_signal and r.signal.strength == pytest.approx(0.75)


# ── 이벤트 가드 ──────────────────────────────────

GP = {"pre_event_hours": 24, "post_event_hours": 2,
      "size_reduction_pct": 50, "block_new_entry": True}


def test_이벤트구간이면_차단():
    guard = EventGuard(GP, calendar=EventCalendar(events=[FOMC]))
    r = combine("GLD", DF, ctx(), [Stub("a", sig())], {"a": 1.0}, guard=guard)
    assert not r.has_signal
    assert r.blocked[-1].reason is BlockReason.EVENT_WINDOW
    assert r.guard.active and "FOMC" in r.note


def test_이벤트구간_차단해제시_사이즈배수_전달():
    guard = EventGuard({**GP, "block_new_entry": False},
                       calendar=EventCalendar(events=[FOMC]))
    r = combine("GLD", DF, ctx(), [Stub("a", sig())], {"a": 1.0}, guard=guard)
    assert r.has_signal
    assert r.signal.meta["event_size_multiplier"] == pytest.approx(0.5)
    assert r.signal.meta["event"] == "FOMC"


def test_이벤트_구간외에는_통과():
    far = Event(name="FOMC", at=NOW + timedelta(days=10))
    guard = EventGuard(GP, calendar=EventCalendar(events=[far]))
    r = combine("GLD", DF, ctx(), [Stub("a", sig())], {"a": 1.0}, guard=guard)
    assert r.has_signal and not r.guard.active


# ── 원본 불변 ────────────────────────────────────

def test_원본신호_불변():
    original = sig(strength=0.8)
    combine("GLD", DF, ctx(sentiment=9), [Stub("a", original)], {"a": 1.0},
            sentiment_cfg=SENT)
    assert original.strength == 0.8 and not original.meta
