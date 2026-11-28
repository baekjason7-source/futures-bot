"""데이터 품질 검증 테스트 — 네트워크 불필요(합성 데이터)"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from trading.data.base import DataQualityError
from trading.data.quality import QualityPolicy, Severity, assert_ok, validate

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def make_df(n=300, end=NOW, freq="B", seed=0, start_price=200.0):
    """정상 OHLCV 생성."""
    idx = pd.bdate_range(end=end, periods=n, tz="UTC") if freq == "B" \
        else pd.date_range(end=end, periods=n, freq=freq, tz="UTC")
    rng = np.random.default_rng(seed)
    close = start_price + np.cumsum(rng.normal(0, 1, n))
    close = np.maximum(close, 1.0)
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 1000.0,
        },
        index=idx,
    )


def codes(rep):
    return {f.code for f in rep.findings}


# ── 정상 케이스 ──────────────────────────────────

def test_정상데이터_통과():
    rep = validate(make_df(), "GLD", "1d", now=NOW)
    assert rep.ok, rep.summary()
    assert rep.rows == 300


# ── ERROR 케이스 ─────────────────────────────────

def test_빈데이터_에러():
    rep = validate(pd.DataFrame(), "GLD", "1d", now=NOW)
    assert not rep.ok and "EMPTY" in codes(rep)


def test_필수컬럼_누락_에러():
    df = make_df().drop(columns=["volume"])
    rep = validate(df, "GLD", "1d", now=NOW)
    assert not rep.ok and "MISSING_COLUMNS" in codes(rep)


def test_봉개수_부족_에러():
    rep = validate(make_df(n=50), "GLD", "1d", now=NOW)
    assert not rep.ok and "INSUFFICIENT_BARS" in codes(rep)


def test_시간대없는_인덱스_에러():
    df = make_df()
    df.index = df.index.tz_localize(None)
    rep = validate(df, "GLD", "1d", now=NOW)
    assert not rep.ok and "INDEX_TZ" in codes(rep)


def test_역순_인덱스_에러():
    df = make_df().iloc[::-1]
    rep = validate(df, "GLD", "1d", now=NOW)
    assert not rep.ok and "INDEX_ORDER" in codes(rep)


def test_중복_인덱스_에러():
    df = make_df()
    df = pd.concat([df, df.iloc[[-1]]])
    rep = validate(df, "GLD", "1d", now=NOW)
    assert not rep.ok and "INDEX_DUPLICATE" in codes(rep)


def test_고가_저가_역전_에러():
    df = make_df()
    df.iloc[10, df.columns.get_loc("high")] = df["low"].iloc[10] - 5
    rep = validate(df, "GLD", "1d", now=NOW)
    assert not rep.ok
    assert {"OHLC_HIGH_LOW", "OHLC_HIGH"} & codes(rep)


def test_고가가_종가보다_낮으면_에러():
    df = make_df()
    df.iloc[20, df.columns.get_loc("high")] = df["close"].iloc[20] - 0.5
    rep = validate(df, "GLD", "1d", now=NOW)
    assert not rep.ok and "OHLC_HIGH" in codes(rep)


def test_음수_가격_에러():
    df = make_df()
    df.iloc[30, df.columns.get_loc("low")] = -1.0
    rep = validate(df, "GLD", "1d", now=NOW)
    assert not rep.ok and "NON_POSITIVE_PRICE" in codes(rep)


def test_결측률_초과_에러():
    df = make_df()
    df.iloc[:30, df.columns.get_loc("close")] = np.nan
    rep = validate(df, "GLD", "1d", now=NOW)
    assert not rep.ok and "NAN_RATIO" in codes(rep)


def test_데이터지연_에러():
    df = make_df(end=NOW - timedelta(days=10))
    rep = validate(df, "GLD", "1d", now=NOW)
    assert not rep.ok and "STALE_DATA" in codes(rep)


def test_백테스트모드는_지연_허용():
    df = make_df(end=NOW - timedelta(days=400))
    rep = validate(df, "GLD", "1d", now=NOW, policy=QualityPolicy(allow_stale=True))
    assert rep.ok, rep.summary()
    assert "STALE_DATA" in codes(rep)


def test_이상치_다수면_에러():
    df = make_df()
    loc = df.columns.get_loc("close")
    for i in (100, 150, 200, 250):   # 4건 > max_outlier_count(3)
        df.iloc[i, loc] = df["close"].iloc[i - 1] * 2.0
        df.iloc[i, df.columns.get_loc("high")] = df["close"].iloc[i] + 1
        df.iloc[i, df.columns.get_loc("open")] = df["close"].iloc[i]
        df.iloc[i, df.columns.get_loc("low")] = df["close"].iloc[i] - 1
    rep = validate(df, "GLD", "1d", now=NOW)
    assert not rep.ok and "RETURN_OUTLIER" in codes(rep)


# ── WARN 케이스 (진행은 허용) ────────────────────

def test_거래량0_비율높으면_경고():
    df = make_df()
    df.iloc[:100, df.columns.get_loc("volume")] = 0.0
    rep = validate(df, "GLD", "1d", now=NOW)
    assert rep.ok, rep.summary()
    assert "ZERO_VOLUME" in codes(rep)


def test_가격동결_경고():
    df = make_df()
    loc = df.columns.get_loc("close")
    frozen = df["close"].iloc[100]
    for i in range(100, 112):
        df.iloc[i, loc] = frozen
        df.iloc[i, df.columns.get_loc("open")] = frozen
        df.iloc[i, df.columns.get_loc("high")] = frozen + 1
        df.iloc[i, df.columns.get_loc("low")] = frozen - 1
    rep = validate(df, "GLD", "1d", now=NOW)
    assert "FROZEN_PRICE" in codes(rep)
    assert rep.ok, "가격동결은 경고이며 진행을 막지 않는다"


def test_봉누락_경고():
    df = make_df(n=300)
    df = df.iloc[::2]          # 절반 삭제 → 누락률 50%
    rep = validate(df, "GLD", "1d", now=NOW, policy=QualityPolicy(min_bars=100))
    assert "MISSING_BARS" in codes(rep)


def test_단일이상치는_경고():
    df = make_df()
    loc = df.columns.get_loc("close")
    i = 150
    df.iloc[i, loc] = df["close"].iloc[i - 1] * 1.8
    df.iloc[i, df.columns.get_loc("open")] = df["close"].iloc[i]
    df.iloc[i, df.columns.get_loc("high")] = df["close"].iloc[i] + 1
    df.iloc[i, df.columns.get_loc("low")] = df["close"].iloc[i] - 1
    rep = validate(df, "GLD", "1d", now=NOW)
    assert "RETURN_OUTLIER" in codes(rep)
    assert [f.severity for f in rep.findings if f.code == "RETURN_OUTLIER"] == [Severity.WARN]


# ── 파이프라인 관문 ──────────────────────────────

def test_assert_ok_는_에러시_예외():
    rep = validate(make_df(n=10), "GLD", "1d", now=NOW)
    with pytest.raises(DataQualityError):
        assert_ok(rep)


def test_assert_ok_는_정상시_통과():
    assert_ok(validate(make_df(), "GLD", "1d", now=NOW))


def test_리포트_요약_출력():
    rep = validate(make_df(n=10), "GLD", "1d", now=NOW)
    s = rep.summary()
    assert "GLD" in s and "실패" in s
