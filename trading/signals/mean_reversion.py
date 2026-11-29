"""
S2 — 평균회귀 (볼린저 밴드 + RSI)

논리
  진입 : 밴드 이탈 + RSI 과매도/과매수 동시 충족
  손절 : 진입가 ± ATR × 2.0
  목표 : 볼린저 중심선 (평균 회귀 지점)

적용 제한 — 저변동성 레짐 한정
  고변동성 구간에서 밴드 하단 매수는 추세 분출의 초입에 역방향 진입하는
  것과 같다. STEP 3 실측에서 USO 고변동 구간의 익일 평균수익률은 -0.042%,
  표준편차 3.159% 로 전 구간 중 최악이었다.
  따라서 레짐이 LOW 일 때만 신호를 생성한다(UNKNOWN 포함 차단).

최소 손익비
  손절폭 대비 목표폭이 1.0 미만이면 승률이 높아도 기대값이 음수가 되기
  쉬우므로 신호를 버린다.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from trading.features.regime import allows_mean_reversion
from trading.signals.base import StrategyBase, StrategyRegistry
from trading.types import Context, Side, Signal

REQUIRED = ["close", "atr", "rsi", "bb_lower", "bb_upper", "bb_mid", "regime"]

STOP_ATR_MULT = 2.0     # 고정 상수 (파라미터 4개 제한 준수)
MIN_RR = 1.0            # 최소 손익비
MIN_STRENGTH = 0.2


@StrategyRegistry.register("mean_reversion")
class MeanReversion(StrategyBase):
    name = "mean_reversion"

    def required_bars(self) -> int:
        return max(int(self.p("bb_period", 20)) * 2,
                   int(self.p("rsi_period", 14)) * 3,
                   60)

    def generate(self, symbol: str, df: pd.DataFrame, ctx: Context) -> Optional[Signal]:
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            raise KeyError(f"{self.name}: 피처 컬럼 누락 {missing} — compute_features 선행 필요")
        if len(df) < self.required_bars():
            return None

        row = df.iloc[-1]
        numeric = [c for c in REQUIRED if c != "regime"]
        if row[numeric].isna().any():
            return None

        if not allows_mean_reversion(row["regime"]):
            return None                     # 저변동성 레짐에서만 허용

        atr = float(row["atr"])
        if atr <= 0:
            return None

        close = float(row["close"])
        mid = float(row["bb_mid"])
        rsi = float(row["rsi"])
        rsi_os = float(self.p("rsi_oversold", 30))
        rsi_ob = 100.0 - rsi_os

        if close <= row["bb_lower"] and rsi < rsi_os:
            side = Side.LONG
            stop = close - STOP_ATR_MULT * atr
            distance = (rsi_os - rsi) / max(rsi_os, 1e-9)
        elif self.allow_short and close >= row["bb_upper"] and rsi > rsi_ob:
            side = Side.SHORT
            stop = close + STOP_ATR_MULT * atr
            distance = (rsi - rsi_ob) / max(100.0 - rsi_ob, 1e-9)
        else:
            return None

        if stop <= 0:
            return None

        # 목표는 중심선. 방향이 맞지 않으면(이미 중심선을 넘어섰으면) 버린다.
        if side is Side.LONG and mid <= close:
            return None
        if side is Side.SHORT and mid >= close:
            return None

        risk = abs(close - stop)
        reward = abs(mid - close)
        if risk <= 0 or reward / risk < MIN_RR:
            return None                     # 손익비 미달

        strength = float(np.clip(distance, MIN_STRENGTH, 1.0))

        return Signal(
            symbol=symbol,
            side=side,
            strength=strength,
            entry=close,
            stop=round(stop, 6),
            target=round(mid, 6),
            strategy=self.name,
            reason=(f"볼린저 {'하단' if side is Side.LONG else '상단'} 이탈 / "
                    f"RSI {rsi:.1f} / 레짐 {row['regime']} / "
                    f"손익비 {reward / risk:.2f}"),
            meta={
                "rsi": rsi,
                "atr": atr,
                "bb_mid": mid,
                "rr": reward / risk,
                "regime": row["regime"],
                "trailing_stop": False,   # 목표가로 청산하므로 추적하지 않는다
            },
        )
