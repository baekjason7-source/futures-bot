"""상관관계 검사 모듈 테스트"""

import numpy as np
import pandas as pd
import pytest

from trading.risk.correlation import check, effective_correlation, pairwise
from trading.types import Position, Side

IDX = pd.bdate_range("2025-01-01", periods=200, tz="UTC")


def walk(seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    return pd.Series(100 + np.cumsum(rng.normal(0, scale, len(IDX))), index=IDX)


def test_유효상관_방향반영():
    assert effective_correlation(0.8, Side.LONG, Side.LONG) == pytest.approx(0.8)
    assert effective_correlation(0.8, Side.LONG, Side.SHORT) == pytest.approx(-0.8)
    assert effective_correlation(-0.8, Side.LONG, Side.SHORT) == pytest.approx(0.8)


def test_동일시계열_상관1():
    s = walk()
    assert pairwise(s, s, 60) == pytest.approx(1.0)


def test_표본부족시_None():
    short = walk().head(10)
    assert pairwise(short, short, 60) is None


def test_무변동_시계열은_None():
    flat = pd.Series([100.0] * len(IDX), index=IDX)
    assert pairwise(walk(), flat, 60) is None


def test_포지션없으면_통과():
    c = check("GLD", Side.LONG, {}, {"GLD": walk()}, max_correlation=0.7)
    assert c.passed and "기존 포지션 없음" in c.detail


def test_후보_이력부족시_생략():
    pos = {"USO": Position(symbol="USO", side=Side.LONG, quantity=1, avg_price=100)}
    c = check("GLD", Side.LONG, pos, {"GLD": walk().head(5)}, max_correlation=0.7)
    assert c.passed and "이력 부족" in c.detail


def test_비교대상_이력없으면_생략사실_기록():
    pos = {"USO": Position(symbol="USO", side=Side.LONG, quantity=1, avg_price=100)}
    c = check("GLD", Side.LONG, pos, {"GLD": walk()}, max_correlation=0.7)
    assert c.passed and "USO" in c.detail


def test_최악값_보고():
    base = walk(0)
    pos = {
        "A": Position(symbol="A", side=Side.LONG, quantity=1, avg_price=100),
        "B": Position(symbol="B", side=Side.LONG, quantity=1, avg_price=100),
    }
    hist = {"GLD": base, "A": walk(99), "B": base + 0.01}   # B 가 거의 동일
    c = check("GLD", Side.LONG, pos, hist, max_correlation=0.7)
    assert not c.passed and c.worst_symbol == "B"
    assert c.worst_value > 0.9


def test_자기자신은_비교제외():
    s = walk()
    pos = {"GLD": Position(symbol="GLD", side=Side.LONG, quantity=1, avg_price=100)}
    c = check("GLD", Side.LONG, pos, {"GLD": s}, max_correlation=0.7)
    assert c.passed
