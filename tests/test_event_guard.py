"""이벤트 캘린더·가드 테스트"""

from datetime import datetime, timedelta, timezone

import pytest

from trading.signals.calendar import Event, EventCalendar
from trading.signals.event_guard import EventGuard

UTC = timezone.utc
FOMC = Event(name="FOMC", at=datetime(2026, 12, 16, 19, 0, tzinfo=UTC))
OPEC = Event(name="OPEC+", at=datetime(2026, 12, 7, 10, 0, tzinfo=UTC),
             symbols=("USO",))

PARAMS = {"pre_event_hours": 24, "post_event_hours": 2,
          "size_reduction_pct": 50, "block_new_entry": True}


def cal(*events, recurring=None):
    return EventCalendar(events=events, recurring=recurring or [])


# ── 캘린더 ───────────────────────────────────────

def test_구간내_이벤트_조회():
    c = cal(FOMC, OPEC)
    got = c.events_between(datetime(2026, 12, 1, tzinfo=UTC),
                           datetime(2026, 12, 31, tzinfo=UTC))
    assert [e.name for e in got] == ["OPEC+", "FOMC"]


def test_심볼필터_적용():
    c = cal(FOMC, OPEC)
    start, end = datetime(2026, 12, 1, tzinfo=UTC), datetime(2026, 12, 31, tzinfo=UTC)
    assert [e.name for e in c.events_between(start, end, "USO")] == ["OPEC+", "FOMC"]
    assert [e.name for e in c.events_between(start, end, "GLD")] == ["FOMC"]


def test_심볼미지정_이벤트는_전자산_영향():
    assert FOMC.affects("GLD") and FOMC.affects("USO")
    assert OPEC.affects("USO") and not OPEC.affects("GLD")


def test_다음_이전_이벤트():
    c = cal(FOMC, OPEC)
    now = datetime(2026, 12, 10, tzinfo=UTC)
    assert c.next_event(now, within=timedelta(days=30)).name == "FOMC"
    assert c.last_event(now, within=timedelta(days=30)).name == "OPEC+"


def test_반복일정_전개():
    c = cal(recurring=[{"name": "EIA", "weekday": 2, "hour": 15, "minute": 30,
                        "symbols": ["USO"]}])
    got = c.events_between(datetime(2026, 12, 1, tzinfo=UTC),
                           datetime(2026, 12, 31, tzinfo=UTC), "USO")
    assert len(got) == 5                       # 2026년 12월 수요일 5회
    assert all(e.at.weekday() == 2 and e.at.hour == 15 for e in got)
    assert not c.events_between(datetime(2026, 12, 1, tzinfo=UTC),
                               datetime(2026, 12, 31, tzinfo=UTC), "GLD")


def test_파일없으면_빈캘린더(tmp_path):
    c = EventCalendar.load(tmp_path / "없음.yaml")
    assert len(c) == 0


def test_실제_설정파일_로드():
    c = EventCalendar.load("config/events.yaml")
    now = datetime(2026, 12, 2, 10, 0, tzinfo=UTC)      # 수요일
    assert c.next_event(now, "USO") is not None, "EIA 반복 일정이 설정되어 있어야 함"


# ── 가드 ─────────────────────────────────────────

def test_이벤트_전구간_차단():
    g = EventGuard(PARAMS, calendar=cal(FOMC))
    d = g.assess("GLD", FOMC.at - timedelta(hours=5))
    assert d.active and d.block_new_entry
    assert d.phase == "pre"
    assert d.size_multiplier == pytest.approx(0.5)
    assert "FOMC" in d.reason


def test_이벤트_후구간_차단():
    g = EventGuard(PARAMS, calendar=cal(FOMC))
    d = g.assess("GLD", FOMC.at + timedelta(hours=1))
    assert d.active and d.phase == "post"


def test_구간외에는_제약없음():
    g = EventGuard(PARAMS, calendar=cal(FOMC))
    d = g.assess("GLD", FOMC.at - timedelta(days=5))
    assert not d.active
    assert not d.block_new_entry
    assert d.size_multiplier == 1.0


def test_후구간_경과후_해제():
    g = EventGuard(PARAMS, calendar=cal(FOMC))
    d = g.assess("GLD", FOMC.at + timedelta(hours=3))
    assert not d.active


def test_영향없는_심볼은_제약없음():
    g = EventGuard(PARAMS, calendar=cal(OPEC))
    assert not g.assess("GLD", OPEC.at - timedelta(hours=1)).active
    assert g.assess("USO", OPEC.at - timedelta(hours=1)).active


def test_차단해제시_축소만_적용():
    g = EventGuard({**PARAMS, "block_new_entry": False}, calendar=cal(FOMC))
    d = g.assess("GLD", FOMC.at - timedelta(hours=5))
    assert d.active and not d.block_new_entry
    assert d.size_multiplier == pytest.approx(0.5)


def test_축소율_100이면_사이즈0():
    g = EventGuard({**PARAMS, "size_reduction_pct": 100}, calendar=cal(FOMC))
    assert g.assess("GLD", FOMC.at - timedelta(hours=1)).size_multiplier == 0.0


def test_축소율_범위검증():
    with pytest.raises(ValueError, match="size_reduction_pct"):
        EventGuard({**PARAMS, "size_reduction_pct": 150}, calendar=cal())
