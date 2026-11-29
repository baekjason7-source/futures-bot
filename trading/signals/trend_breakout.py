"""
S1 — 추세추종 (Donchian 돌파 + ADX 필터)

논리
  진입 : 직전 N봉 고가 돌파 + 추세 강도 확인(+DI/-DI 방향 일치)
  손절 : 진입가 ± ATR × 배수 (변동성 기반 — 가격이 아닌 노이즈 크기에 맞춤)
  목표 : 없음. 추세추종은 목표가로 끊지 않고 트레일링 스톱으로 끌고 간다.

ADX 필터의 역할
  Donchian 돌파만 쓰면 횡보장에서 상단·하단을 반복 돌파하는 '휩소'에
  반복 진입한다. ADX 는 추세의 강도만 측정하므로 방향 판정에는 +DI/-DI 를
  함께 사용한다.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from trading.signals.base import StrategyBase, StrategyRegistry
from trading.types import Context, Side, Signal

REQUIRED = ["close", "atr", "adx", "plus_di", "minus_di", "dc_upper", "dc_lower"]

# ADX 가 임계값보다 이만큼 높으면 강도 1.0 (파라미터가 아닌 고정 상수)
ADX_FULL_STRENGTH_SPAN = 25.0
MIN_STRENGTH = 0.2


@StrategyRegistry.register("trend_breakout")
class TrendBreakout(StrategyBase):
    name = "trend_breakout"

    def required_bars(self) -> int:
        return max(int(self.p("donchian_period", 55)) + 1,
                   int(self.p("adx_period", 14)) * 3)

    def generate(self, symbol: str, df: pd.DataFrame, ctx: Context) -> Optional[Signal]:
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            raise KeyError(f"{self.name}: 피처 컬럼 누락 {missing} — compute_features 선행 필요")
        if len(df) < self.required_bars():
            return None

        row = df.iloc[-1]
        if row[REQUIRED].isna().any():
            return None                     # 워밍업 구간

        adx_min = float(self.p("adx_min", 25))
        if row["adx"] < adx_min:
            return None                     # 추세 미형성 — 휩소 구간

        atr = float(row["atr"])
        if atr <= 0:
            return None

        close = float(row["close"])
        mult = float(self.p("atr_stop_mult", 2.5))

        if close > row["dc_upper"] and row["plus_di"] > row["minus_di"]:
            side, stop = Side.LONG, close - mult * atr
            level, label = float(row["dc_upper"]), "상단"
        elif (self.allow_short and close < row["dc_lower"]
              and row["minus_di"] > row["plus_di"]):
            side, stop = Side.SHORT, close + mult * atr
            level, label = float(row["dc_lower"]), "하단"
        else:
            return None

        if stop <= 0:
            return None                     # 비정상 손절가

        strength = float(np.clip(
            (row["adx"] - adx_min) / ADX_FULL_STRENGTH_SPAN, MIN_STRENGTH, 1.0
        ))

        return Signal(
            symbol=symbol,
            side=side,
            strength=strength,
            entry=close,
            stop=round(stop, 6),
            target=None,                    # 트레일링 스톱으로 운용
            strategy=self.name,
            reason=(f"Donchian {label} {level:,.2f} 돌파 / "
                    f"ADX {row['adx']:.1f}(≥{adx_min:.0f}) / "
                    f"손절 ATR×{mult}"),
            meta={
                "adx": float(row["adx"]),
                "atr": atr,
                "channel_level": level,
                "trailing_stop": True,
                "atr_stop_mult": mult,
                "regime": row.get("regime"),
            },
        )
