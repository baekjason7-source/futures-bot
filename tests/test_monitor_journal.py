"""헬스체크·거래일지 테스트"""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

import config.settings as cs
from trading.journal import Journal
from trading.monitor import Level, check
from trading.types import AccountState, Position, Side

NOW = datetime(2026, 11, 28, tzinfo=timezone.utc)


def settings(tmp_path):
    st = cs.load()
    st.risk = replace(st.risk, kill_switch_file=str(tmp_path / "KILL_SWITCH"))
    return st


def acct(**kw):
    base = dict(equity=10000, cash=10000)
    base.update(kw)
    return AccountState(**base)


def pos(stop=326.0, side=Side.LONG, avg=334.0):
    return Position(symbol="GLD", side=side, quantity=6, avg_price=avg,
                    stop_price=stop, sector="PRECIOUS")


def codes(rep):
    return {i.code for i in rep.issues}


# ── 헬스체크 ─────────────────────────────────────

def test_정상이면_이상없음(tmp_path):
    rep = check(settings(tmp_path), acct(), last_bar_times={"GLD": NOW}, now=NOW)
    assert rep.tradeable and not rep.issues


def test_킬스위치_CRITICAL(tmp_path):
    (tmp_path / "KILL_SWITCH").write_text("stop")
    rep = check(settings(tmp_path), acct(), now=NOW)
    assert not rep.tradeable and "KILL_SWITCH" in codes(rep)


def test_일일손실한도_CRITICAL(tmp_path):
    a = acct(equity=9800, realized_pnl_today=-200)
    rep = check(settings(tmp_path), a, now=NOW)
    assert not rep.tradeable and "DAILY_LOSS" in codes(rep)


def test_주간손실한도_CRITICAL(tmp_path):
    a = acct(equity=9500, realized_pnl_week=-500)
    rep = check(settings(tmp_path), a, now=NOW)
    assert not rep.tradeable and "WEEKLY_LOSS" in codes(rep)


def test_데이터_지연_CRITICAL(tmp_path):
    rep = check(settings(tmp_path), acct(),
                last_bar_times={"GLD": NOW - timedelta(days=5)}, now=NOW)
    assert not rep.tradeable and "STALE_DATA" in codes(rep)


def test_손절없는_포지션_CRITICAL(tmp_path):
    a = acct(positions={"GLD": pos(stop=None)})
    rep = check(settings(tmp_path), a, now=NOW)
    assert not rep.tradeable and "POSITION_NO_STOP" in codes(rep)


def test_증거금버퍼_부족_WARNING(tmp_path):
    a = acct(margin_used=9000)
    rep = check(settings(tmp_path), a, now=NOW)
    assert rep.tradeable, "경고는 거래를 막지 않는다"
    assert "MARGIN_BUFFER" in codes(rep)


def test_자본급감_WARNING(tmp_path):
    rep = check(settings(tmp_path), acct(equity=6000), now=NOW)
    assert "EQUITY_DRAWDOWN" in codes(rep) and rep.tradeable


def test_자본소진_CRITICAL(tmp_path):
    rep = check(settings(tmp_path), acct(equity=0), now=NOW)
    assert not rep.tradeable and "EQUITY_DEPLETED" in codes(rep)


def test_실거래모드_경고(tmp_path):
    st = settings(tmp_path)
    st.mode = "live"
    rep = check(st, acct(), now=NOW)
    assert "LIVE_MODE" in codes(rep) and rep.tradeable


def test_트레일링으로_손절가가_진입가_넘는것은_정상(tmp_path):
    a = acct(positions={"GLD": pos(stop=340.0)})     # 이익 확정 구간
    rep = check(settings(tmp_path), a, now=NOW)
    assert "STOP_WRONG_SIDE" not in codes(rep)


def test_손절가_비정상_WARNING(tmp_path):
    a = acct(positions={"GLD": pos(stop=600.0)})     # 진입가의 1.8배
    rep = check(settings(tmp_path), a, now=NOW)
    assert "STOP_WRONG_SIDE" in codes(rep)


def test_요약_출력(tmp_path):
    (tmp_path / "KILL_SWITCH").write_text("stop")
    s = check(settings(tmp_path), acct(), now=NOW).summary()
    assert "CRITICAL" in s


# ── 거래일지 ─────────────────────────────────────

def test_체결기록_CSV(tmp_path):
    j = Journal(tmp_path / "j", tmp_path / "r")
    j.record_trade(event="진입", symbol="GLD", side="LONG", quantity=6,
                   price=334.0, strategy="trend_breakout")
    j.record_trade(event="청산", symbol="GLD", side="SHORT", quantity=6,
                   price=326.0, pnl=-48.0, reason="손절")
    rows = j.read_trades()
    assert len(rows) == 2
    assert rows[0]["event"] == "진입" and rows[1]["reason"] == "손절"


def test_사이클기록_JSONL(tmp_path):
    j = Journal(tmp_path / "j", tmp_path / "r")
    j.record_cycle({"equity": 10000, "orders": []})
    j.record_cycle({"equity": 10100, "orders": [{"symbol": "GLD"}]})
    assert len(j.read_cycles()) == 2


def test_사이클기록_기간필터(tmp_path):
    j = Journal(tmp_path / "j", tmp_path / "r")
    j.record_cycle({"timestamp": (NOW - timedelta(days=10)).isoformat(),
                    "equity": 1})
    j.record_cycle({"timestamp": NOW.isoformat(), "equity": 2})
    recent = j.read_cycles(since=NOW - timedelta(days=1))
    assert len(recent) == 1 and recent[0]["equity"] == 2


def test_손상된_JSONL_줄은_무시(tmp_path):
    j = Journal(tmp_path / "j", tmp_path / "r")
    j.record_cycle({"equity": 1})
    j.cycles_path.open("a", encoding="utf-8").write("{깨진\n")
    assert len(j.read_cycles()) == 1


def test_알림은_파일로_기록(tmp_path):
    j = Journal(tmp_path / "j", tmp_path / "r")
    p = j.notify("테스트 알림", "본문입니다")
    assert "테스트 알림" in p.read_text(encoding="utf-8")


def test_빈기간_리포트도_생성(tmp_path):
    j = Journal(tmp_path / "j", tmp_path / "r")
    p = j.daily_report(acct(), cycles=[], now=NOW)
    assert "기록된 사이클이 없습니다" in p.read_text(encoding="utf-8")


def test_리포트에_포지션_표시(tmp_path):
    j = Journal(tmp_path / "j", tmp_path / "r")
    a = acct(positions={"GLD": pos()})
    text = j.daily_report(a, cycles=[], now=NOW).read_text(encoding="utf-8")
    assert "보유 포지션" in text and "GLD" in text and "326.00" in text


def test_주간리포트_파일명_주차(tmp_path):
    j = Journal(tmp_path / "j", tmp_path / "r")
    p = j.weekly_report(acct(), cycles=[], now=NOW)
    assert p.name.startswith("weekly_2026W")
