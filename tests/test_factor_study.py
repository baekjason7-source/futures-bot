"""주식 횡단면 팩터 검정 테스트 — 네트워크 불필요(합성 데이터)"""

import numpy as np
import pandas as pd
import pytest

from trading.research import factor_study as fs


def panel(n_days=1600, symbols=None, drifts=None, vols=None, seed=0):
    """일별 종가 패널. drifts/vols 로 종목별 추세·변동성을 지정한다."""
    symbols = symbols or [f"A{i}" for i in range(12)]
    idx = pd.bdate_range("2010-01-04", periods=n_days, tz="UTC")
    rng = np.random.default_rng(seed)
    cols = {}
    for i, s in enumerate(symbols):
        mu = (drifts or {}).get(s, 0.0)
        sd = (vols or {}).get(s, 0.01)
        cols[s] = 100 * np.exp(np.cumsum(rng.normal(mu, sd, n_days)))
    return pd.DataFrame(cols, index=idx)


# ══════════════════════════════════════════════════
# 패널 · 월말
# ══════════════════════════════════════════════════

def test_월말은_각월_마지막거래일():
    p = panel(n_days=300)
    ends = fs.month_ends(p)
    assert len(ends) >= 12
    for e in ends:
        same_month = p.index[(p.index.year == e.year) & (p.index.month == e.month)]
        assert e == same_month.max()


def test_패널_구성():
    prices = {s: pd.DataFrame({"close": panel(symbols=[s])[s]})
              for s in fs.UNIVERSE[:5]}
    out = fs.build_panel(prices)
    assert list(out.columns) == fs.UNIVERSE[:5]


def test_빈입력시_예외():
    with pytest.raises(ValueError, match="유니버스"):
        fs.build_panel({})


# ══════════════════════════════════════════════════
# 신호
# ══════════════════════════════════════════════════

def test_모멘텀은_최근1개월을_제외한다():
    """최근 1개월에만 급등한 종목은 12-1 모멘텀이 높지 않아야 한다."""
    p = panel(n_days=600, symbols=["FLAT", "SPIKE"])
    p["FLAT"] = 100.0
    p["SPIKE"] = 100.0
    p.iloc[-15:, p.columns.get_loc("SPIKE")] = 200.0   # 최근 3주만 급등
    date = fs.month_ends(p)[-1]
    sig = fs.momentum_signal(p, date)
    assert sig["SPIKE"] == pytest.approx(0.0, abs=1e-9)
    assert sig["FLAT"] == pytest.approx(0.0, abs=1e-9)


def test_모멘텀_상승종목이_높다():
    p = panel(n_days=600, symbols=["UP", "DOWN"],
              drifts={"UP": 0.002, "DOWN": -0.002}, vols={"UP": 0.001, "DOWN": 0.001})
    sig = fs.momentum_signal(p, fs.month_ends(p)[-1])
    assert sig["UP"] > 0 > sig["DOWN"]


def test_이력부족시_빈신호():
    p = panel(n_days=100)
    assert fs.momentum_signal(p, fs.month_ends(p)[-1]).empty


def test_변동성_신호():
    p = panel(n_days=600, symbols=["CALM", "WILD"],
              vols={"CALM": 0.003, "WILD": 0.03})
    sig = fs.volatility_signal(p, fs.month_ends(p)[-1])
    assert sig["CALM"] < sig["WILD"]


def test_변동성_이력부족시_빈신호():
    p = panel(n_days=100)
    assert fs.volatility_signal(p, fs.month_ends(p)[-1]).empty


# ══════════════════════════════════════════════════
# 실행 지연
# ══════════════════════════════════════════════════

def test_수익률은_형성일_다음날부터():
    """같은 종가로 신호를 만들고 그 종가에 체결할 수는 없다."""
    p = panel(n_days=600)
    ends = fs.month_ends(p)
    form, nxt = ends[-3], ends[-2]
    fwd = fs._forward_return(p, form, nxt)
    entry = p.loc[p.index > form].index[0]
    assert entry > form
    expected = p.loc[nxt, p.columns[0]] / p.loc[entry, p.columns[0]] - 1
    assert fwd[p.columns[0]] == pytest.approx(expected)


def test_형성일이_마지막이면_빈수익률():
    p = panel(n_days=600)
    last = p.index[-1]
    assert fs._forward_return(p, last, last).empty


# ══════════════════════════════════════════════════
# 팩터 실행 — 방향 검증
# ══════════════════════════════════════════════════

def monotonic_panel(n_days=1600, k=12, seed=1):
    """종목별 추세를 단조 배치한 패널 (모멘텀이 작동해야 하는 구조)."""
    syms = [f"S{i:02d}" for i in range(k)]
    drifts = {s: (i - k / 2) * 0.0006 for i, s in enumerate(syms)}
    return panel(n_days=n_days, symbols=syms, drifts=drifts,
                 vols={s: 0.004 for s in syms}, seed=seed)


def test_모멘텀_구조에서는_롱숏이_양수():
    """추세가 지속되는 합성 데이터에서 모멘텀 롱숏은 양수여야 한다.
    음수가 나오면 순위·부호 처리에 결함이 있다는 뜻이다."""
    p = monotonic_panel()
    ls, lo, holdings = fs.run_factor(p, "H3_momentum")
    assert len(ls) > 20
    assert ls.mean() > 0, f"모멘텀 롱숏 평균 {ls.mean():.4f} — 부호 처리 확인 필요"
    assert lo.mean() > 0


def test_저변동성_구조에서는_롱숏이_양수():
    """저변동 종목만 상승하는 합성 데이터에서 저변동성 롱숏은 양수여야 한다."""
    syms = [f"S{i:02d}" for i in range(12)]
    vols = {s: (0.003 if i < 6 else 0.03) for i, s in enumerate(syms)}
    drifts = {s: (0.0008 if i < 6 else -0.0008) for i, s in enumerate(syms)}
    p = panel(n_days=1600, symbols=syms, drifts=drifts, vols=vols, seed=2)
    ls, _, _ = fs.run_factor(p, "H4_low_volatility")
    assert ls.mean() > 0, f"저변동성 롱숏 평균 {ls.mean():.4f}"


def test_보유종목수는_분위비율():
    p = monotonic_panel(k=20)
    _, _, holdings = fs.run_factor(p, "H3_momentum")
    assert (holdings["k"] == round(20 * fs.QUANTILE)).all()


def test_최소종목수_미달시_건너뜀():
    p = monotonic_panel(k=5)      # MIN_ASSETS(10) 미달
    ls, _, _ = fs.run_factor(p, "H3_momentum")
    assert ls.empty


def test_거래비용이_차감된다():
    p = monotonic_panel()
    ls, _, holdings = fs.run_factor(p, "H3_momentum")
    gross = (holdings["long_ret"] - holdings["short_ret"]).to_numpy()
    assert (ls.to_numpy() <= gross + 1e-12).all(), "비용이 차감되지 않았다"


# ══════════════════════════════════════════════════
# 요약 · 판정
# ══════════════════════════════════════════════════

def test_요약통계():
    r = pd.Series([0.01] * 36, index=pd.date_range("2010-01-31", periods=36, freq="ME"))
    s = fs.summarize(r, "테스트")
    assert s.n == 36
    assert s.mean_monthly == pytest.approx(0.01)
    assert s.ann_return == pytest.approx(0.12, abs=0.01)
    assert s.win_rate == 100.0
    assert s.max_drawdown == 0.0


def test_표본부족시_NaN():
    s = fs.summarize(pd.Series([0.01]), "짧음")
    assert not np.isfinite(s.t_stat)


def test_낙폭_계산():
    r = pd.Series([0.1, -0.5, 0.1],
                  index=pd.date_range("2010-01-31", periods=3, freq="ME"))
    assert fs.summarize(r, "x").max_drawdown == pytest.approx(-0.5, abs=0.01)


def test_구간분리():
    idx = pd.date_range("2005-01-31", periods=250, freq="ME", tz="UTC")
    r = pd.Series(0.01, index=idx)
    ins, oos = fs.split(r)
    assert ins.n > 0 and oos.n > 0
    assert ins.n + oos.n <= len(r)


def test_판정_미달시_탈락():
    """효과가 작고 노이즈가 크면 t값이 임계값에 미달해 탈락한다."""
    rng = np.random.default_rng(0)
    ins = fs.summarize(pd.Series(rng.normal(0.001, 0.04, 174),
                       index=pd.date_range("2005-01-31", periods=174, freq="ME")), "i")
    oos = fs.summarize(pd.Series(rng.normal(0.001, 0.04, 143),
                       index=pd.date_range("2015-01-31", periods=143, freq="ME")), "o")
    assert abs(ins.t_stat) < fs.CRITICAL_T_IS
    assert fs.verdict(ins, oos)[0] == "탈락"


def test_변동없는구간은_t값_미정의():
    flat = pd.Series([0.001] * 50,
                     index=pd.date_range("2005-01-31", periods=50, freq="ME"))
    assert not np.isfinite(fs.summarize(flat, "x").t_stat)


def test_판정_부호반전시_탈락():
    a = fs.FactorResult("i", 174, 0.01, 0.03, 4.0, 0.12, 0.10, 1.2, 60.0, -0.1)
    b = fs.FactorResult("o", 143, -0.01, 0.03, -4.0, -0.12, 0.10, -1.2, 40.0, -0.3)
    v, reasons = fs.verdict(a, b)
    assert v == "탈락" and any("부호 반전" in r for r in reasons)


def test_판정_충족시_통과():
    a = fs.FactorResult("i", 174, 0.01, 0.03, 4.0, 0.12, 0.10, 1.2, 60.0, -0.1)
    b = fs.FactorResult("o", 143, 0.009, 0.03, 3.5, 0.11, 0.10, 1.1, 58.0, -0.1)
    assert fs.verdict(a, b)[0] == "통과"


# ══════════════════════════════════════════════════
# 사전등록 정합성
# ══════════════════════════════════════════════════

def test_사전등록_파라미터_고정():
    assert (fs.MOM_LOOKBACK_MONTHS, fs.MOM_SKIP_MONTHS) == (12, 1)
    assert fs.VOL_LOOKBACK_DAYS == 252
    assert fs.QUANTILE == 0.20
    assert fs.COST_ONE_WAY == 0.0010
    assert fs.MIN_ASSETS == 10


def test_임계값은_다중검정_보정값():
    """부칙 1: 이 가설군 누적 검정 4개 → |t| = 2.50"""
    assert fs.CRITICAL_T_IS == 2.50
    assert fs.CRITICAL_T_OOS == 2.50


def test_총수익_기준_사용():
    """배당 미반영은 배당수익률이 높은 저변동성군을 불리하게 측정한다."""
    assert fs.TOTAL_RETURN is True


def test_유니버스_중복없음():
    assert len(fs.UNIVERSE) == len(set(fs.UNIVERSE)) == 23
    assert not (set(fs.SECTORS) & set(fs.COUNTRIES))
