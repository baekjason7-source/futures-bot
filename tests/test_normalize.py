"""OHLCV 정규화 테스트"""

import numpy as np
import pandas as pd

from trading.data.normalize import REQUIRED_COLUMNS, normalize


def test_컬럼명_표준화():
    raw = pd.DataFrame({
        "Date": ["2026-01-01"], "Open": [1.0], "High": [2.0],
        "Low": [0.5], "Close": [1.5], "Volume": [100],
    })
    df = normalize(raw)
    assert list(df.columns) == REQUIRED_COLUMNS


def test_조정종가_기본_무시():
    raw = pd.DataFrame({
        "Date": ["2026-01-01"], "Open": [1.0], "High": [2.0], "Low": [0.5],
        "Close": [1.5], "Adj Close": [99.0], "Volume": [100],
    })
    assert normalize(raw)["close"].iloc[0] == 1.5


def test_조정종가_선택시_사용():
    raw = pd.DataFrame({
        "Date": ["2026-01-01"], "Open": [1.0], "High": [2.0], "Low": [0.5],
        "Adj Close": [99.0], "Volume": [100],
    })
    assert normalize(raw, prefer_adjusted=True)["close"].iloc[0] == 99.0


def test_시간대_UTC_변환():
    raw = pd.DataFrame({"Date": ["2026-01-01 09:00:00+09:00"], "Close": [1.5]})
    df = normalize(raw)
    assert str(df.index.tz) == "UTC"
    assert df.index[0].hour == 0


def test_정렬및_중복제거_최신값유지():
    raw = pd.DataFrame({
        "Date": ["2026-01-02", "2026-01-01", "2026-01-02"],
        "Close": [2.5, 1.5, 2.6], "Open": [2, 1, 2.1],
        "High": [3, 2, 3.1], "Low": [1, 0.5, 1.1], "Volume": [1, 2, 3],
    })
    df = normalize(raw)
    assert len(df) == 2
    assert df.index.is_monotonic_increasing
    assert df["close"].iloc[-1] == 2.6        # 마지막(수정치) 유지


def test_멀티인덱스_컬럼_평탄화():
    raw = pd.DataFrame(
        [[1.0, 2.0, 0.5, 1.5, 100]],
        index=pd.DatetimeIndex(["2026-01-01"]),
        columns=pd.MultiIndex.from_tuples([
            ("Open", "GLD"), ("High", "GLD"), ("Low", "GLD"),
            ("Close", "GLD"), ("Volume", "GLD"),
        ]),
    )
    df = normalize(raw)
    assert list(df.columns) == REQUIRED_COLUMNS
    assert df["close"].iloc[0] == 1.5


def test_거래량없는_공급자_보강():
    raw = pd.DataFrame({
        "Date": ["2026-01-01"], "open": [1.0], "high": [2.0],
        "low": [0.5], "close": [1.5],
    })
    df = normalize(raw)
    assert "volume" in df.columns and df["volume"].iloc[0] == 0.0


def test_빈데이터_규격유지():
    df = normalize(pd.DataFrame())
    assert list(df.columns) == REQUIRED_COLUMNS and df.empty


def test_휴장일_플레이스홀더_제거():
    raw = pd.DataFrame({
        "Date": ["2026-01-01", "2026-01-02"],
        "open": [1.0, np.nan], "high": [2.0, np.nan],
        "low": [0.5, np.nan], "close": [1.5, np.nan], "volume": [100, 0],
    })
    assert len(normalize(raw)) == 1


def test_문자열_수치변환():
    raw = pd.DataFrame({
        "Date": ["2026-01-01"], "open": ["1.0"], "high": ["2.0"],
        "low": ["0.5"], "close": ["1.5"], "volume": ["100"],
    })
    df = normalize(raw)
    assert df["close"].dtype == "float64" and df["close"].iloc[0] == 1.5


def test_CSV왕복_인덱스_복원():
    """DatetimeIndex 가 'Unnamed: 0' 으로 저장된 CSV 를 복원한다."""
    import io

    idx = pd.date_range("2026-01-01", periods=3, freq="D", tz="UTC")
    src = pd.DataFrame({
        "open": [1.0, 2, 3], "high": [2.0, 3, 4], "low": [0.5, 1, 2],
        "close": [1.5, 2.5, 3.5], "volume": [10.0, 20, 30],
    }, index=idx)
    buf = io.StringIO()
    src.to_csv(buf)
    buf.seek(0)
    df = normalize(pd.read_csv(buf))
    assert df.index[0] == idx[0]
    assert df.index[-1].year == 2026
    assert len(df) == 3
