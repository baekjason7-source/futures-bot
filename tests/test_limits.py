"""리스크 한도 검사 테스트"""

import pytest

from trading.risk import limits
from trading.types import AccountState, BlockReason, Position, Side


def pos(symbol="GLD", sector="PRECIOUS", side=Side.LONG):
    return Position(symbol=symbol, side=side, quantity=10, avg_price=100,
                    sector=sector)


def acct(**kw):
    base = dict(equity=10000, cash=10000)
    base.update(kw)
    return AccountState(**base)


# ── 킬스위치 ─────────────────────────────────────

def test_킬스위치_파일없으면_통과(tmp_path):
    assert limits.kill_switch(tmp_path / "KILL_SWITCH") is None


def test_킬스위치_파일있으면_차단(tmp_path):
    f = tmp_path / "KILL_SWITCH"
    f.write_text("stop")
    v = limits.kill_switch(f)
    assert v and v[0] is BlockReason.KILL_SWITCH


# ── 손실 한도 ────────────────────────────────────

def test_일일손실_한도내_통과():
    assert limits.daily_loss(acct(realized_pnl_today=-100), 2.0) is None


def test_일일손실_한도도달시_차단():
    # 기준자본 10000 기준 -2% = -200 (손실 후 자본 9800)
    a = acct(equity=9800, realized_pnl_today=-200)
    v = limits.daily_loss(a, 2.0)
    assert v and v[0] is BlockReason.DAILY_LOSS_LIMIT
    assert "당일" in v[1]


def test_주간손실_한도도달시_차단():
    a = acct(equity=9500, realized_pnl_week=-500)
    v = limits.weekly_loss(a, 5.0)
    assert v and v[0] is BlockReason.WEEKLY_LOSS_LIMIT


def test_이익중이면_통과():
    a = acct(equity=10500, realized_pnl_today=500, realized_pnl_week=500)
    assert limits.daily_loss(a, 2.0) is None
    assert limits.weekly_loss(a, 5.0) is None


# ── 포지션 수 ────────────────────────────────────

def test_포지션수_한도():
    held = {f"S{i}": pos(f"S{i}") for i in range(4)}
    assert limits.max_positions(held, 5) is None
    v = limits.max_positions(held, 4)
    assert v and v[0] is BlockReason.MAX_POSITIONS


def test_섹터_한도():
    held = {"GLD": pos("GLD", "PRECIOUS"), "SLV": pos("SLV", "PRECIOUS")}
    v = limits.sector_limit(held, "PRECIOUS", 2)
    assert v and v[0] is BlockReason.SECTOR_LIMIT
    assert limits.sector_limit(held, "ENERGY", 2) is None


def test_동일종목_중복진입_차단():
    held = {"GLD": pos("GLD")}
    v = limits.already_held(held, "GLD")
    assert v and v[0] is BlockReason.MAX_POSITIONS
    assert limits.already_held(held, "USO") is None


# ── 증거금 버퍼 ──────────────────────────────────

def test_증거금버퍼_충분하면_통과():
    assert limits.margin_buffer(10000, 2000, 1000, 30.0) is None


def test_증거금버퍼_부족시_차단():
    # 사용 6000 + 신규 2000 = 8000 → 버퍼 20% < 30%
    v = limits.margin_buffer(10000, 6000, 2000, 30.0)
    assert v and v[0] is BlockReason.MARGIN_BUFFER
    assert "20.0%" in v[1]


def test_증거금버퍼_경계값():
    assert limits.margin_buffer(10000, 5000, 2000, 30.0) is None   # 정확히 30%
    assert limits.margin_buffer(10000, 5000, 2001, 30.0) is not None


def test_자본0이면_차단():
    v = limits.margin_buffer(0, 0, 100, 30.0)
    assert v and v[0] is BlockReason.MARGIN_BUFFER
