"""공급자·캐시 테스트 — 네트워크 불필요"""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from trading.data import cache, get_provider, load_ohlcv
from trading.data.base import DataQualityError
from trading.data.csv_provider import CsvProvider
from trading.data.quality import QualityPolicy
from trading.data.yfinance_provider import YFinanceProvider
from tests.test_data_quality import make_df

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


# ── 팩토리 ───────────────────────────────────────

def test_팩토리_공급자_반환():
    assert get_provider("yfinance").name == "yfinance"
    assert get_provider("csv").name == "csv"


def test_미지원_공급자_예외():
    with pytest.raises(DataQualityError, match="지원하지 않는"):
        get_provider("bloomberg")


# ── CSV 공급자 ───────────────────────────────────

def test_CSV_공급자_읽기(tmp_path):
    df = make_df(n=130)
    df.to_csv(tmp_path / "GLD_1d.csv")
    p = CsvProvider(root=tmp_path)
    out = p.ohlcv("GLD", "1d")
    assert len(out) == 130
    assert p.last_price("GLD") == pytest.approx(df["close"].iloc[-1])


def test_CSV_기간필터(tmp_path):
    df = make_df(n=200)
    df.to_csv(tmp_path / "GLD_1d.csv")
    cut = df.index[100]
    out = CsvProvider(root=tmp_path).ohlcv("GLD", "1d", start=cut)
    assert out.index[0] == cut


def test_CSV_파일없으면_예외(tmp_path):
    with pytest.raises(DataQualityError, match="CSV 파일이 없습니다"):
        CsvProvider(root=tmp_path).ohlcv("NOPE", "1d")


# ── 캐시 ─────────────────────────────────────────

def test_캐시_쓰고_읽기(tmp_path):
    df = make_df(n=130)
    cache.write("GLD", "1d", df, root=tmp_path)
    got = cache.read("GLD", "1d", root=tmp_path, now=NOW, ignore_ttl=True)
    assert got is not None and len(got) == 130
    assert str(got.index.tz) == "UTC"


def test_캐시_TTL_만료시_None(tmp_path):
    cache.write("GLD", "1d", make_df(n=5), root=tmp_path)
    future = datetime.now(timezone.utc) + timedelta(days=2)
    assert cache.read("GLD", "1d", root=tmp_path, now=future) is None


def test_캐시_없으면_None(tmp_path):
    assert cache.read("NOPE", "1d", root=tmp_path) is None


def test_캐시_손상시_None(tmp_path):
    (tmp_path / "GLD_1d.csv").write_text("깨진,데이터\n\x00\x00")
    assert cache.read("GLD", "1d", root=tmp_path, ignore_ttl=True) is None


def test_캐시_삭제(tmp_path):
    cache.write("GLD", "1d", make_df(n=5), root=tmp_path)
    cache.write("USO", "1d", make_df(n=5), root=tmp_path)
    assert cache.clear("GLD", root=tmp_path) == 1
    assert cache.clear(root=tmp_path) == 1


# ── 리샘플링 ─────────────────────────────────────

def test_1시간봉_4시간봉_리샘플링():
    idx = pd.date_range("2026-01-01", periods=8, freq="1h", tz="UTC")
    df = pd.DataFrame({
        "open": range(8), "high": range(1, 9), "low": range(-1, 7),
        "close": range(8), "volume": [10] * 8,
    }, index=idx).astype(float)
    out = YFinanceProvider.resample(df, "4h")
    assert len(out) <= 3
    assert out["volume"].sum() == 80
    assert out["high"].max() == 8


# ── 파이프라인 통합 ──────────────────────────────

def test_load_ohlcv_정상_파이프라인(tmp_path):
    make_df(n=200).to_csv(tmp_path / "GLD_1d.csv")
    df, rep = load_ohlcv(
        "GLD", "1d",
        provider=CsvProvider(root=tmp_path),
        policy=QualityPolicy(allow_stale=True),
        now=NOW,
    )
    assert rep.ok and len(df) == 200


def test_load_ohlcv_strict는_품질불량시_예외(tmp_path):
    make_df(n=30).to_csv(tmp_path / "GLD_1d.csv")   # 봉 부족
    with pytest.raises(DataQualityError):
        load_ohlcv("GLD", "1d", provider=CsvProvider(root=tmp_path), now=NOW)


def test_load_ohlcv_비strict는_리포트만_반환(tmp_path):
    make_df(n=30).to_csv(tmp_path / "GLD_1d.csv")
    df, rep = load_ohlcv(
        "GLD", "1d", provider=CsvProvider(root=tmp_path), strict=False, now=NOW,
    )
    assert not rep.ok and len(df) == 30
