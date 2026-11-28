"""
trading/features/indicators.py — 기술지표 계산

설계 원칙
  1. 룩어헤드 금지 — 모든 지표는 해당 시점까지의 데이터만 사용한다.
     (뒤 구간을 잘라내도 과거 값이 변하지 않아야 한다. 테스트로 강제)
  2. 워밍업 구간은 NaN 으로 둔다 — 임의 보간은 가짜 신호를 만든다.
  3. 외부 지표 라이브러리에 의존하지 않는다 — 계산식을 검증 가능하게 유지.

평활 방식은 Wilder(1978) 원식을 따른다(ATR·ADX·RSI).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "sma", "ema", "wilder", "true_range", "atr", "rsi", "adx",
    "bollinger", "donchian", "log_return", "realized_vol",
    "atr_pct", "rolling_corr",
]


# ══════════════════════════════════════════════════
# 평활
# ══════════════════════════════════════════════════

def sma(s: pd.Series, period: int) -> pd.Series:
    _check(period)
    return s.rolling(period, min_periods=period).mean()


def ema(s: pd.Series, period: int) -> pd.Series:
    """지수이동평균. 초기 period 구간은 NaN(워밍업)."""
    _check(period)
    out = s.ewm(span=period, adjust=False, min_periods=period).mean()
    return out


def wilder(s: pd.Series, period: int) -> pd.Series:
    """Wilder 평활 = alpha 1/period 지수평활.

    첫 값은 period 구간 단순평균으로 시딩한다(Wilder 원식).
    """
    _check(period)
    s = s.astype("float64")
    vals = np.asarray(s.to_numpy(), dtype="float64")
    n = len(vals)
    res = np.full(n, np.nan, dtype="float64")
    if n < period:
        return pd.Series(res, index=s.index, dtype="float64")

    # 시딩 지점 탐색 (앞쪽 NaN 허용)
    first = 0
    while first < n and np.isnan(vals[first]):
        first += 1
    if first + period > n:
        return pd.Series(res, index=s.index, dtype="float64")

    seed_idx = first + period - 1
    acc = float(np.mean(vals[first:seed_idx + 1]))
    res[seed_idx] = acc
    for i in range(seed_idx + 1, n):
        v = vals[i]
        if np.isnan(v):
            res[i] = acc
            continue
        acc = (acc * (period - 1) + v) / period
        res[i] = acc
    return pd.Series(res, index=s.index, dtype="float64")


# ══════════════════════════════════════════════════
# 변동성
# ══════════════════════════════════════════════════

def true_range(df: pd.DataFrame) -> pd.Series:
    """TR = max(고-저, |고-전일종가|, |저-전일종가|)"""
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range. 손절폭·포지션 사이징의 기준."""
    return wilder(true_range(df), period)


def atr_pct(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR 을 종가 대비 비율로 환산 — 자산 간 변동성 비교에 사용."""
    return atr(df, period) / df["close"]


def realized_vol(close: pd.Series, period: int = 20, annualize: int = 252) -> pd.Series:
    """실현변동성(연율화). 변동성 레짐 판정 입력."""
    _check(period)
    r = log_return(close)
    return r.rolling(period, min_periods=period).std() * np.sqrt(annualize)


def log_return(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1))


# ══════════════════════════════════════════════════
# 모멘텀 · 추세
# ══════════════════════════════════════════════════

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder RSI. 0~100."""
    _check(period)
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = wilder(gain, period)
    avg_loss = wilder(loss, period)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    # 손실이 0인 구간은 RSI 100 (상승 전용 구간)
    out = out.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)
    out = out.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)
    return out


def adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """ADX / +DI / -DI.

    ADX 는 추세의 '강도'만 나타내며 방향은 알려주지 않는다.
    추세추종 전략의 진입 필터로 사용한다(ADX > 25).
    """
    _check(period)
    up = df["high"].diff()
    down = -df["low"].diff()

    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)

    tr_s = wilder(true_range(df), period)
    plus_di = 100 * wilder(plus_dm, period) / tr_s.replace(0, np.nan)
    minus_di = 100 * wilder(minus_dm, period) / tr_s.replace(0, np.nan)

    denom = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / denom
    return pd.DataFrame(
        {"adx": wilder(dx, period), "plus_di": plus_di, "minus_di": minus_di}
    )


# ══════════════════════════════════════════════════
# 채널
# ══════════════════════════════════════════════════

def bollinger(close: pd.Series, period: int = 20, std: float = 2.0) -> pd.DataFrame:
    """볼린저 밴드. ddof=0(모표준편차) 기준."""
    _check(period)
    mid = close.rolling(period, min_periods=period).mean()
    sd = close.rolling(period, min_periods=period).std(ddof=0)
    upper, lower = mid + std * sd, mid - std * sd
    width = (upper - lower) / mid.replace(0, np.nan)
    pos = (close - lower) / (upper - lower).replace(0, np.nan)  # %b
    return pd.DataFrame(
        {"bb_mid": mid, "bb_upper": upper, "bb_lower": lower,
         "bb_width": width, "bb_pos": pos}
    )


def donchian(
    df: pd.DataFrame, period: int = 55, *, exclude_current: bool = True
) -> pd.DataFrame:
    """Donchian 채널.

    exclude_current=True (기본)
        현재 봉을 제외한 과거 N봉의 고·저를 사용한다.
        현재 봉을 포함하면 '자기 자신의 고가를 돌파'하는 구조가 되어
        돌파 신호가 상시 성립하는 오류가 발생한다.
    """
    _check(period)
    high, low = df["high"], df["low"]
    if exclude_current:
        high, low = high.shift(1), low.shift(1)
    upper = high.rolling(period, min_periods=period).max()
    lower = low.rolling(period, min_periods=period).min()
    mid = (upper + lower) / 2
    return pd.DataFrame({"dc_upper": upper, "dc_lower": lower, "dc_mid": mid})


# ══════════════════════════════════════════════════
# 상관
# ══════════════════════════════════════════════════

def rolling_corr(a: pd.Series, b: pd.Series, period: int = 60) -> pd.Series:
    """두 자산 수익률의 롤링 상관계수 — 동시 진입 제한 판정에 사용."""
    _check(period)
    ra, rb = log_return(a), log_return(b)
    joined = pd.concat([ra, rb], axis=1, join="inner").dropna()
    if joined.empty:
        return pd.Series(dtype="float64")
    return joined.iloc[:, 0].rolling(period, min_periods=period).corr(joined.iloc[:, 1])


# ══════════════════════════════════════════════════

def _check(period: int) -> None:
    if not isinstance(period, (int, np.integer)) or period < 2:
        raise ValueError(f"period 는 2 이상의 정수여야 합니다: {period}")
