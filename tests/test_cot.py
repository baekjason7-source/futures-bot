"""COT 데이터·지수·이벤트 스터디 테스트 — 네트워크 불필요(합성 데이터)"""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from trading.data.cot import LEGACY_NAMES, MARKET_MAP, PUBLICATION_LAG_DAYS, validate
from trading.features.cot import (
    align_to_prices, assert_no_lookahead, build_weekly, cot_index,
)
from trading.research import cot_study as cs


def weekly_frame(n=300, start="2010-01-05", seed=0):
    """화요일 기준 주간 COT 프레임."""
    idx = pd.date_range(start, periods=n, freq="7D", tz="UTC")
    rng = np.random.default_rng(seed)
    comm = np.cumsum(rng.normal(0, 5000, n)) - 100_000
    noncomm = -comm + rng.normal(0, 2000, n)
    return pd.DataFrame({
        "comm_long": np.abs(comm) + 50_000,
        "comm_short": np.abs(comm) + 50_000 - comm,
        "noncomm_long": np.abs(noncomm) + 20_000,
        "noncomm_short": np.abs(noncomm) + 20_000 - noncomm,
        "open_interest": np.abs(comm) + np.abs(noncomm) + 300_000,
        "comm_net": comm,
        "noncomm_net": noncomm,
    }, index=pd.DatetimeIndex(idx, name="report_date"))


# ══════════════════════════════════════════════════
# COT 지수
# ══════════════════════════════════════════════════

def test_지수_범위와_경계():
    net = pd.Series(range(10, 110, 10), dtype="float64")     # 10 → 100
    idx = cot_index(net, lookback_weeks=10)
    assert np.isnan(idx.iloc[8])                 # 워밍업
    assert idx.iloc[9] == pytest.approx(100.0)   # 최신값이 10주 최대


def test_지수_최저값은_0():
    net = pd.Series(range(100, 0, -10), dtype="float64")
    assert cot_index(net, 10).iloc[9] == pytest.approx(0.0)


def test_지수_중간값():
    net = pd.Series([0, 100] * 4 + [100, 50], dtype="float64")
    assert cot_index(net, 10).iloc[9] == pytest.approx(50.0)


def test_순포지션_불변이면_NaN():
    """범위가 0이면 상대 위치를 정의할 수 없다."""
    net = pd.Series([100.0] * 15)
    assert np.isnan(cot_index(net, 10).iloc[-1])


def test_지수는_절대수준에_무관():
    """상업 세력은 구조적으로 순매도다. 절대 수준이 아니라 상대 위치로 판정한다."""
    a = pd.Series([-100, -50, 0, -50, -100] * 2, dtype="float64")
    b = a - 1_000_000
    assert cot_index(a, 10).iloc[-1] == pytest.approx(cot_index(b, 10).iloc[-1])


def test_룩백_검증():
    with pytest.raises(ValueError, match="lookback_weeks"):
        cot_index(pd.Series([1.0] * 20), 5)      # 10 미만은 거부


# ══════════════════════════════════════════════════
# 공시 지연 정렬 — 최대 룩어헤드 위험
# ══════════════════════════════════════════════════

def test_유효일자는_보고일_플러스_지연():
    w = build_weekly(weekly_frame(n=200))
    delta = (w["effective_date"] - w.index).dt.days
    assert (delta == PUBLICATION_LAG_DAYS).all()


def test_정렬시_항상_지연일수_이상():
    w = build_weekly(weekly_frame(n=200))
    px = pd.bdate_range("2010-01-05", periods=1200, tz="UTC")
    a = align_to_prices(w, px)
    ages = (a.index - a["report_date"]).dt.days.dropna()
    assert ages.min() >= PUBLICATION_LAG_DAYS
    assert_no_lookahead(a)


def test_룩어헤드_검증기가_위반을_잡는다():
    w = build_weekly(weekly_frame(n=200))
    px = pd.bdate_range("2010-01-05", periods=1200, tz="UTC")
    a = align_to_prices(w, px)
    a["report_date"] = a.index          # 같은 날 데이터를 쓰는 상황을 주입
    with pytest.raises(AssertionError, match="공시 지연 위반"):
        assert_no_lookahead(a)


def test_보고일_당일에는_아직_사용불가():
    w = build_weekly(weekly_frame(n=100))
    report = w.index[50]
    px = pd.DatetimeIndex([report, report + timedelta(days=PUBLICATION_LAG_DAYS)])
    a = align_to_prices(w, px)
    assert a["report_date"].iloc[0] < report, "보고일 당일에는 그 보고서를 못 쓴다"
    assert a["report_date"].iloc[1] == report


# ══════════════════════════════════════════════════
# 이벤트 추출 — 중복 제거
# ══════════════════════════════════════════════════

def study_frame(n=600, index_value=90.0, fwd=0.05, seed=0):
    idx = pd.bdate_range("2010-01-04", periods=n, tz="UTC")
    return pd.DataFrame({
        "close": 100.0,
        "comm_index": index_value,
        "noncomm_index": index_value,
        "cot_age_days": 7,
        "vol": 0.04,
        "fwd_ret": fwd,
        "std_fwd": fwd / 0.04,
    }, index=idx)


def test_중복관측_제거():
    """신호가 매일 켜져 있어도 보유기간 간격으로만 표본을 뽑는다."""
    data = {"X": study_frame(n=600)}
    obs = cs.extract_events(data, "comm_index", +1,
                            start="2010-01-01", end="2013-12-31")
    assert len(obs) == pytest.approx(600 / cs.HORIZON_DAYS, abs=2)
    gaps = np.diff([o.date.value for o in obs])
    assert (gaps > 0).all()


def test_극단_아니면_관측없음():
    data = {"X": study_frame(index_value=50.0)}
    assert not cs.extract_events(data, "comm_index", +1,
                                 start="2010-01-01", end="2013-12-31")


def test_부호_정렬_상단():
    """sign=+1 에서 지수 높으면 롱 기대 — 수익률이 양수면 가설 적중."""
    data = {"X": study_frame(index_value=90.0, fwd=0.05)}
    obs = cs.extract_events(data, "comm_index", +1,
                            start="2010-01-01", end="2013-12-31")
    assert all(o.side == +1 and o.aligned > 0 for o in obs)


def test_부호_정렬_하단():
    """지수 낮으면 숏 기대 — 수익률이 양수면 가설 반증이므로 aligned 는 음수."""
    data = {"X": study_frame(index_value=10.0, fwd=0.05)}
    obs = cs.extract_events(data, "comm_index", +1,
                            start="2010-01-01", end="2013-12-31")
    assert all(o.side == -1 and o.aligned < 0 for o in obs)


def test_역방향_가설은_부호가_뒤집힌다():
    data = {"X": study_frame(index_value=90.0, fwd=0.05)}
    h1 = cs.extract_events(data, "comm_index", +1,
                           start="2010-01-01", end="2013-12-31")
    h2 = cs.extract_events(data, "comm_index", -1,
                           start="2010-01-01", end="2013-12-31")
    assert h1[0].aligned == pytest.approx(-h2[0].aligned)


def test_구간_필터():
    data = {"X": study_frame(n=1500)}
    early = cs.extract_events(data, "comm_index", +1,
                              start="2010-01-01", end="2011-12-31")
    late = cs.extract_events(data, "comm_index", +1,
                             start="2012-01-01", end="2015-12-31")
    assert early and late
    assert max(o.date for o in early) < min(o.date for o in late)


# ══════════════════════════════════════════════════
# 검정 · 판정
# ══════════════════════════════════════════════════

def test_검정_통계량():
    data = {"X": study_frame(n=600, index_value=90.0, fwd=0.05)}
    obs = cs.extract_events(data, "comm_index", +1,
                            start="2010-01-01", end="2013-12-31")
    r = cs.test(obs, "테스트")
    assert r.n == len(obs)
    assert r.mean == pytest.approx(1.25)        # 0.05 / 0.04
    assert r.win_rate == 100.0


def test_관측없으면_NaN():
    r = cs.test([], "빈")
    assert r.n == 0 and not np.isfinite(r.mean)


def test_판정_기준_미달시_탈락():
    ins = cs.TestResult("인샘플", 500, 0.05, 1.1, 1.0, 50.0)
    oos = cs.TestResult("홀드아웃", 500, 0.05, 1.1, 1.0, 50.0)
    v, reasons = cs.verdict(ins, oos)
    assert v == "탈락"
    assert any("미달" in r for r in reasons)


def test_판정_부호반전시_탈락():
    ins = cs.TestResult("인샘플", 500, 0.20, 1.1, 4.0, 60.0)
    oos = cs.TestResult("홀드아웃", 500, -0.20, 1.1, -4.0, 40.0)
    v, reasons = cs.verdict(ins, oos)
    assert v == "탈락"
    assert any("부호 반전" in r for r in reasons)


def test_판정_전조건_충족시_통과():
    ins = cs.TestResult("인샘플", 500, 0.20, 1.1, 4.0, 60.0)
    oos = cs.TestResult("홀드아웃", 500, 0.18, 1.1, 3.5, 58.0)
    assert cs.verdict(ins, oos)[0] == "통과"


def test_임계값은_다중검정_보정값():
    """부칙 1: 누적 검정 4개 → Bonferroni |t| = 2.50"""
    assert cs.CRITICAL_T_IS == 2.50
    assert cs.CRITICAL_T_OOS == 2.50


# ══════════════════════════════════════════════════
# 설정 정합성
# ══════════════════════════════════════════════════

def test_사전등록_파라미터_고정():
    assert cs.LOOKBACK_WEEKS == 156
    assert (cs.EXTREME_LOW, cs.EXTREME_HIGH) == (20.0, 80.0)
    assert cs.HORIZON_DAYS == 20


def test_전임명칭_대응표_정합():
    """LEGACY_NAMES 의 키는 모두 현행 대응표에 존재해야 한다."""
    current = set(MARKET_MAP.values())
    unknown = set(LEGACY_NAMES) - current
    assert not unknown, f"대응표에 없는 시장: {unknown}"


def test_주간데이터_검증기():
    good = weekly_frame(n=100)
    assert not validate(good, "정상")
    bad = good.copy()
    bad.iloc[5, bad.columns.get_loc("comm_long")] = -1
    assert any("음수" in m for m in validate(bad, "불량"))
    assert validate(good.iloc[0:0], "빈") == ["빈: 비어 있음"]


def test_캐시가_오래되면_신뢰하지_않는다(tmp_path, monkeypatch):
    """COT 캐시에 TTL 이 없으면 고정된 과거 데이터를 영구히 쓰게 된다."""
    import pandas as pd

    from trading.data import cot

    old = weekly_frame(n=50, start="2020-01-07")      # 최신 보고일이 수년 전
    path = tmp_path / "X.csv"
    old.to_csv(path)

    calls = {"n": 0}

    def fake_request(params):
        calls["n"] += 1
        return []        # 수집 시도 자체를 확인하는 것이 목적

    monkeypatch.setattr(cot, "_request", fake_request)
    monkeypatch.setattr(cot, "CACHE_DIR", tmp_path)

    with pytest.raises(cot.CotError):
        cot.fetch("X", cache_root=tmp_path)
    assert calls["n"] >= 1, "오래된 캐시를 그대로 반환하면 안 된다"


def test_최신_캐시는_재사용한다(tmp_path, monkeypatch):
    import pandas as pd

    from trading.data import cot

    fresh = weekly_frame(n=50)
    fresh.index = pd.date_range(
        end=pd.Timestamp.now(tz="UTC").normalize(), periods=50, freq="7D", tz="UTC"
    )
    fresh.index.name = "report_date"
    (tmp_path / "Y.csv").write_text(fresh.to_csv(), encoding="utf-8")

    def fail_request(params):
        raise AssertionError("최신 캐시가 있으면 수집하지 않아야 한다")

    monkeypatch.setattr(cot, "_request", fail_request)
    out = cot.fetch("Y", cache_root=tmp_path)
    assert len(out) == 50
