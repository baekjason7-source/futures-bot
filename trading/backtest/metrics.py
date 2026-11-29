"""
trading/backtest/metrics.py — 성과지표

모든 지표는 자본곡선(일별)과 체결 내역(trades)에서 계산한다.
수치를 임의로 보정하지 않으며, 표본이 부족하면 None 을 반환한다.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class Trade:
    symbol: str
    side: str
    strategy: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    quantity: float
    pnl: float                  # 수수료·슬리피지 반영 후
    commission: float
    exit_reason: str
    bars_held: int
    risk_amount: float = 0.0    # 진입 시점 계획 손실액

    @property
    def is_win(self) -> bool:
        return self.pnl > 0

    @property
    def r_multiple(self) -> Optional[float]:
        """계획 리스크(1R) 대비 실현 손익."""
        if self.risk_amount <= 0:
            return None
        return self.pnl / self.risk_amount


@dataclass
class Metrics:
    # 자본
    initial_equity: float = 0.0
    final_equity: float = 0.0
    total_return_pct: float = 0.0
    cagr_pct: Optional[float] = None
    max_drawdown_pct: float = 0.0
    max_drawdown_duration_days: int = 0
    # 위험조정
    sharpe: Optional[float] = None
    sortino: Optional[float] = None
    calmar: Optional[float] = None
    annual_vol_pct: Optional[float] = None
    # 거래
    trades: int = 0
    win_rate_pct: Optional[float] = None
    profit_factor: Optional[float] = None
    avg_win: Optional[float] = None
    avg_loss: Optional[float] = None
    payoff_ratio: Optional[float] = None
    expectancy: Optional[float] = None          # 거래당 기대 손익(금액)
    expectancy_r: Optional[float] = None        # 거래당 기대 R
    max_consecutive_losses: int = 0
    max_consecutive_wins: int = 0
    avg_bars_held: Optional[float] = None
    total_commission: float = 0.0
    # 기간
    start: Optional[pd.Timestamp] = None
    end: Optional[pd.Timestamp] = None
    years: Optional[float] = None
    by_strategy: Dict[str, dict] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ══════════════════════════════════════════════════

def drawdown_series(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return (equity - peak) / peak * 100


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    return float(drawdown_series(equity).min())


def max_drawdown_duration(equity: pd.Series) -> int:
    """최고점 회복까지 걸린 최장 일수."""
    if equity.empty:
        return 0
    peak = equity.cummax()
    under = equity < peak
    best = run = 0
    for flag in under.to_numpy():
        run = run + 1 if flag else 0
        best = max(best, run)
    return int(best)


def max_consecutive(flags: Sequence[bool]) -> int:
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return int(best)


def compute(
    equity: pd.Series,
    trades: Sequence[Trade],
    *,
    initial_equity: float,
    risk_free_rate: float = 0.0,
) -> Metrics:
    m = Metrics(initial_equity=initial_equity)
    if equity.empty:
        return m

    equity = equity.astype("float64").dropna()
    m.final_equity = float(equity.iloc[-1])
    m.start, m.end = equity.index[0], equity.index[-1]
    m.total_return_pct = (m.final_equity / initial_equity - 1) * 100

    days = max((m.end - m.start).days, 1)
    m.years = days / 365.25
    if m.years >= 0.5 and m.final_equity > 0:
        m.cagr_pct = ((m.final_equity / initial_equity) ** (1 / m.years) - 1) * 100

    m.max_drawdown_pct = max_drawdown(equity)
    m.max_drawdown_duration_days = max_drawdown_duration(equity)

    # ── 위험조정 지표 ────────────────────────────
    ret = equity.pct_change().dropna()
    if len(ret) > 20:
        sd = float(ret.std())
        m.annual_vol_pct = sd * np.sqrt(TRADING_DAYS) * 100
        excess = ret - risk_free_rate / TRADING_DAYS
        if sd > 0:
            m.sharpe = float(excess.mean() / sd * np.sqrt(TRADING_DAYS))
        downside = ret[ret < 0]
        dsd = float(downside.std()) if len(downside) > 1 else 0.0
        if dsd > 0:
            m.sortino = float(excess.mean() / dsd * np.sqrt(TRADING_DAYS))
    if m.cagr_pct is not None and m.max_drawdown_pct < 0:
        m.calmar = m.cagr_pct / abs(m.max_drawdown_pct)

    # ── 거래 지표 ────────────────────────────────
    m.trades = len(trades)
    if not trades:
        return m

    pnls = np.array([t.pnl for t in trades], dtype="float64")
    wins, losses = pnls[pnls > 0], pnls[pnls <= 0]
    m.win_rate_pct = len(wins) / len(pnls) * 100
    gross_profit, gross_loss = float(wins.sum()), float(-losses.sum())
    m.profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else None
    m.avg_win = float(wins.mean()) if len(wins) else None
    m.avg_loss = float(losses.mean()) if len(losses) else None
    if m.avg_win is not None and m.avg_loss not in (None, 0):
        m.payoff_ratio = abs(m.avg_win / m.avg_loss)
    m.expectancy = float(pnls.mean())

    r_vals = [t.r_multiple for t in trades if t.r_multiple is not None]
    if r_vals:
        m.expectancy_r = float(np.mean(r_vals))

    m.max_consecutive_losses = max_consecutive([not t.is_win for t in trades])
    m.max_consecutive_wins = max_consecutive([t.is_win for t in trades])
    m.avg_bars_held = float(np.mean([t.bars_held for t in trades]))
    m.total_commission = float(sum(t.commission for t in trades))

    # ── 전략별 ───────────────────────────────────
    for name in sorted({t.strategy for t in trades}):
        subset = [t for t in trades if t.strategy == name]
        p = np.array([t.pnl for t in subset])
        gp, gl = float(p[p > 0].sum()), float(-p[p <= 0].sum())
        m.by_strategy[name] = {
            "trades": len(subset),
            "win_rate_pct": float((p > 0).mean() * 100),
            "pnl": float(p.sum()),
            "profit_factor": (gp / gl) if gl > 0 else None,
            "expectancy": float(p.mean()),
        }
    return m


def monthly_table(equity: pd.Series) -> pd.DataFrame:
    """월별 수익률(%) 피벗 표."""
    if equity.empty:
        return pd.DataFrame()
    monthly = equity.resample("ME").last().pct_change().dropna() * 100
    if monthly.empty:
        return pd.DataFrame()
    frame = monthly.to_frame("ret")
    frame["year"] = frame.index.year
    frame["month"] = frame.index.month
    return frame.pivot(index="year", columns="month", values="ret")
