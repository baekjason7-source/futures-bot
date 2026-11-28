"""지표 계산 테스트 — 수기 검산값 + 룩어헤드 금지 검증"""

import numpy as np
import pandas as pd
import pytest

from trading.features import indicators as ind
from tests.test_data_quality import make_df


def series(vals):
    idx = pd.bdate_range("2026-01-01", periods=len(vals), tz="UTC")
    return pd.Series([float(v) for v in vals], index=idx)


def frame(highs, lows, closes):
    idx = pd.bdate_range("2026-01-01", periods=len(closes), tz="UTC")
    return pd.DataFrame(
        {"open": closes, "high": highs, "low": lows,
         "close": closes, "volume": [1000.0] * len(closes)},
        index=idx,
    ).astype(float)


# ══════════════════════════════════════════════════
# 평활 — 수기 검산
# ══════════════════════════════════════════════════

def test_SMA_검산():
    s = series([1, 2, 3, 4, 5])
    out = ind.sma(s, 3)
    assert np.isnan(out.iloc[1])              # 워밍업
    assert out.iloc[2] == pytest.approx(2.0)  # (1+2+3)/3
    assert out.iloc[4] == pytest.approx(4.0)  # (3+4+5)/3


def test_EMA_검산():
    s = series([1, 2, 3, 4, 5])
    out = ind.ema(s, 3)                        # alpha = 2/(3+1) = 0.5
    assert np.isnan(out.iloc[1])
    assert out.iloc[4] == pytest.approx(4.0625, abs=1e-4)


def test_Wilder_평활_검산():
    """첫 값은 period 단순평균으로 시딩, 이후 (acc*(n-1)+x)/n"""
    s = series([2, 4, 6, 8])
    out = ind.wilder(s, 2)
    assert np.isnan(out.iloc[0])
    assert out.iloc[1] == pytest.approx(3.0)   # (2+4)/2
    assert out.iloc[2] == pytest.approx(4.5)   # (3*1+6)/2
    assert out.iloc[3] == pytest.approx(6.25)  # (4.5*1+8)/2


def test_기간_검증():
    for f in (ind.sma, ind.ema, ind.wilder):
        with pytest.raises(ValueError, match="period"):
            f(series([1, 2, 3]), 1)


# ══════════════════════════════════════════════════
# 변동성 — 수기 검산
# ══════════════════════════════════════════════════

def test_TrueRange_검산():
    df = frame(highs=[10, 12, 11], lows=[9, 10, 8], closes=[9.5, 11, 10])
    tr = ind.true_range(df)
    assert tr.iloc[0] == pytest.approx(1.0)    # 고-저만 (전일종가 없음)
    assert tr.iloc[1] == pytest.approx(2.5)    # max(2, |12-9.5|=2.5, |10-9.5|=0.5)
    assert tr.iloc[2] == pytest.approx(3.0)    # max(3, |11-11|=0, |8-11|=3)


def test_ATR_검산():
    df = frame(highs=[10, 12, 11], lows=[9, 10, 8], closes=[9.5, 11, 10])
    atr = ind.atr(df, 2)
    assert atr.iloc[1] == pytest.approx(1.75)  # (1.0+2.5)/2
    assert atr.iloc[2] == pytest.approx(2.375) # (1.75*1+3.0)/2


def test_ATR비율():
    df = make_df(n=200)
    r = ind.atr_pct(df, 14).iloc[-1]
    assert 0 < r < 0.2


def test_실현변동성_연율화():
    df = make_df(n=300)
    rv = ind.realized_vol(df["close"], 20)
    assert rv.notna().iloc[-1] and 0 < rv.iloc[-1] < 2.0


def test_변동성0_구간():
    s = series([100] * 50)
    assert ind.realized_vol(s, 20).iloc[-1] == pytest.approx(0.0)


# ══════════════════════════════════════════════════
# RSI — 수기 검산 및 경계
# ══════════════════════════════════════════════════

def test_RSI_검산():
    s = series([10, 11, 10.5, 11.5, 12])
    r = ind.rsi(s, 2)
    assert r.iloc[2] == pytest.approx(200 / 3, abs=1e-6)     # rs=2
    assert r.iloc[3] == pytest.approx(600 / 7, abs=1e-6)     # rs=6
    assert r.iloc[4] == pytest.approx(1000 / 11, abs=1e-6)   # rs=10


def test_RSI_상승전용구간은_100():
    s = series(range(1, 40))
    assert ind.rsi(s, 14).iloc[-1] == pytest.approx(100.0)


def test_RSI_하락전용구간은_0():
    s = series(range(40, 1, -1))
    assert ind.rsi(s, 14).iloc[-1] == pytest.approx(0.0)


def test_RSI_무변동구간은_50():
    s = series([100] * 40)
    assert ind.rsi(s, 14).iloc[-1] == pytest.approx(50.0)


def test_RSI_범위():
    r = ind.rsi(make_df(n=400)["close"], 14).dropna()
    assert r.between(0, 100).all()


# ══════════════════════════════════════════════════
# ADX
# ══════════════════════════════════════════════════

def test_ADX_범위_및_컬럼():
    a = ind.adx(make_df(n=400), 14)
    assert list(a.columns) == ["adx", "plus_di", "minus_di"]
    d = a.dropna()
    assert d["adx"].between(0, 100).all()
    assert d["plus_di"].between(0, 100).all()


def test_ADX_강한상승추세에서_높음():
    n = 120
    closes = [100 + i * 2 for i in range(n)]
    df = frame([c + 1 for c in closes], [c - 1 for c in closes], closes)
    a = ind.adx(df, 14)
    assert a["adx"].iloc[-1] > 50
    assert a["plus_di"].iloc[-1] > a["minus_di"].iloc[-1]


def test_ADX_횡보장에서_낮음():
    n = 200
    closes = [100 + (1 if i % 2 else -1) for i in range(n)]
    df = frame([c + 0.5 for c in closes], [c - 0.5 for c in closes], closes)
    assert ind.adx(df, 14)["adx"].iloc[-1] < 30


# ══════════════════════════════════════════════════
# 볼린저 · Donchian
# ══════════════════════════════════════════════════

def test_볼린저_검산():
    s = series([1, 2, 3, 4, 5])
    bb = ind.bollinger(s, 5, 2.0)
    assert bb["bb_mid"].iloc[-1] == pytest.approx(3.0)
    sd = np.std([1, 2, 3, 4, 5])                 # ddof=0
    assert bb["bb_upper"].iloc[-1] == pytest.approx(3 + 2 * sd)
    assert bb["bb_lower"].iloc[-1] == pytest.approx(3 - 2 * sd)


def test_볼린저_위치값():
    s = series([1, 2, 3, 4, 5])
    bb = ind.bollinger(s, 5, 2.0)
    assert 0 <= bb["bb_pos"].iloc[-1] <= 1


def test_Donchian_현재봉_제외가_기본():
    """현재 봉을 포함하면 '자기 고가 돌파'가 상시 성립하는 오류가 발생한다."""
    closes = [10, 11, 12, 13, 50]                # 마지막 봉 급등
    df = frame([c for c in closes], [c - 1 for c in closes], closes)

    excl = ind.donchian(df, 3, exclude_current=True)
    incl = ind.donchian(df, 3, exclude_current=False)

    # 제외 시: 직전 3봉(11,12,13) 고가 = 13 → 50 이 돌파로 판정됨
    assert excl["dc_upper"].iloc[-1] == pytest.approx(13.0)
    assert df["close"].iloc[-1] > excl["dc_upper"].iloc[-1]

    # 포함 시: 자기 자신(50)이 상단 → 돌파 판정 불가
    assert incl["dc_upper"].iloc[-1] == pytest.approx(50.0)
    assert not df["close"].iloc[-1] > incl["dc_upper"].iloc[-1]


def test_Donchian_중앙값():
    df = make_df(n=200)
    d = ind.donchian(df, 20)
    assert d["dc_mid"].iloc[-1] == pytest.approx(
        (d["dc_upper"].iloc[-1] + d["dc_lower"].iloc[-1]) / 2
    )


# ══════════════════════════════════════════════════
# 상관
# ══════════════════════════════════════════════════

def test_동일자산_상관계수_1():
    df = make_df(n=200)
    c = ind.rolling_corr(df["close"], df["close"], 60)
    assert c.iloc[-1] == pytest.approx(1.0)


def test_역방향자산_상관계수_음수():
    df = make_df(n=300, seed=1)
    inv = df["close"].iloc[0] * 2 - df["close"]
    assert ind.rolling_corr(df["close"], inv, 60).iloc[-1] < -0.9


# ══════════════════════════════════════════════════
# 룩어헤드 금지 — 핵심 검증
# ══════════════════════════════════════════════════

CUTS = [150, 200, 280]


def test_룩어헤드_없음_단일시계열():
    """뒤 구간을 잘라내도 과거 지표값이 변하지 않아야 한다."""
    df = make_df(n=350, seed=7)
    full = {
        "sma": ind.sma(df["close"], 20),
        "ema": ind.ema(df["close"], 20),
        "wilder": ind.wilder(df["close"], 14),
        "rsi": ind.rsi(df["close"], 14),
        "rv": ind.realized_vol(df["close"], 20),
    }
    for k in CUTS:
        cut = df.iloc[:k]
        assert ind.sma(cut["close"], 20).iloc[-1] == pytest.approx(full["sma"].iloc[k - 1])
        assert ind.ema(cut["close"], 20).iloc[-1] == pytest.approx(full["ema"].iloc[k - 1])
        assert ind.wilder(cut["close"], 14).iloc[-1] == pytest.approx(full["wilder"].iloc[k - 1])
        assert ind.rsi(cut["close"], 14).iloc[-1] == pytest.approx(full["rsi"].iloc[k - 1])
        assert ind.realized_vol(cut["close"], 20).iloc[-1] == pytest.approx(full["rv"].iloc[k - 1])


def test_룩어헤드_없음_OHLC지표():
    df = make_df(n=350, seed=9)
    full_atr = ind.atr(df, 14)
    full_adx = ind.adx(df, 14)["adx"]
    full_dc = ind.donchian(df, 55)["dc_upper"]
    full_bb = ind.bollinger(df["close"], 20)["bb_upper"]
    for k in CUTS:
        cut = df.iloc[:k]
        assert ind.atr(cut, 14).iloc[-1] == pytest.approx(full_atr.iloc[k - 1])
        assert ind.adx(cut, 14)["adx"].iloc[-1] == pytest.approx(full_adx.iloc[k - 1])
        assert ind.donchian(cut, 55)["dc_upper"].iloc[-1] == pytest.approx(full_dc.iloc[k - 1])
        assert ind.bollinger(cut["close"], 20)["bb_upper"].iloc[-1] == pytest.approx(
            full_bb.iloc[k - 1]
        )


def test_워밍업구간은_NaN():
    df = make_df(n=200)
    assert ind.atr(df, 14).iloc[:13].isna().all()
    assert ind.donchian(df, 55)["dc_upper"].iloc[:55].isna().all()
    assert ind.sma(df["close"], 20).iloc[:19].isna().all()
