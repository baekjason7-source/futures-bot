"""
trading/backtest/report.py — 백테스트 리포트 생성

출력: 콘솔 텍스트 + reports/ 디렉터리의 마크다운·CSV
수치를 임의로 보정하거나 유리한 구간만 발췌하지 않는다.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from trading.backtest.engine import BacktestResult
from trading.backtest.validate import ValidationReport

REPORT_DIR = Path("reports")


def _fmt(v, spec="{:.2f}", none="—"):
    return none if v is None else spec.format(v)


def metrics_block(r: BacktestResult) -> str:
    m = r.metrics
    rows = [
        ("기간", f"{m.start.date()} ~ {m.end.date()} ({_fmt(m.years, '{:.1f}')}년)"),
        ("초기자본", f"{m.initial_equity:,.0f}"),
        ("최종자본", f"{m.final_equity:,.0f}"),
        ("총수익률", f"{m.total_return_pct:+.2f}%"),
        ("CAGR", f"{_fmt(m.cagr_pct, '{:+.2f}')}%"),
        ("최대낙폭(MDD)", f"{m.max_drawdown_pct:.2f}%"),
        ("낙폭 최장기간", f"{m.max_drawdown_duration_days}일"),
        ("연율화 변동성", f"{_fmt(m.annual_vol_pct)}%"),
        ("Sharpe", _fmt(m.sharpe)),
        ("Sortino", _fmt(m.sortino)),
        ("Calmar", _fmt(m.calmar)),
        ("거래수", f"{m.trades}건"),
        ("승률", f"{_fmt(m.win_rate_pct)}%"),
        ("Profit Factor", _fmt(m.profit_factor)),
        ("평균이익", _fmt(m.avg_win)),
        ("평균손실", _fmt(m.avg_loss)),
        ("손익비", _fmt(m.payoff_ratio)),
        ("거래당 기대손익", _fmt(m.expectancy)),
        ("거래당 기대 R", _fmt(m.expectancy_r, "{:+.3f}")),
        ("최대 연속손실", f"{m.max_consecutive_losses}건"),
        ("최대 연속이익", f"{m.max_consecutive_wins}건"),
        ("평균 보유봉", _fmt(m.avg_bars_held, "{:.1f}")),
        ("총 수수료", _fmt(m.total_commission)),
        ("신호 / 체결", f"{r.signals_generated} / {r.orders_filled} "
                        f"(취소 {r.orders_cancelled})"),
    ]
    width = max(len(k) for k, _ in rows)
    return "\n".join(f"  {k:<{width}} : {v}" for k, v in rows)


def strategy_block(r: BacktestResult) -> str:
    if not r.metrics.by_strategy:
        return "  (전략별 데이터 없음)"
    head = f"  {'전략':<18}{'거래':>6}{'승률':>8}{'PF':>8}{'손익':>12}{'기대값':>10}"
    lines = [head]
    for name, s in r.metrics.by_strategy.items():
        lines.append(
            f"  {name:<18}{s['trades']:>6}{s['win_rate_pct']:>7.1f}%"
            f"{_fmt(s['profit_factor'], '{:>8.2f}')}"
            f"{s['pnl']:>12,.0f}{s['expectancy']:>10.2f}"
        )
    return "\n".join(lines)


def blocked_block(r: BacktestResult) -> str:
    if not r.blocked_counts:
        return "  (차단 없음)"
    total = sum(r.blocked_counts.values())
    lines = []
    for k, v in sorted(r.blocked_counts.items(), key=lambda x: -x[1]):
        lines.append(f"  {k:<28}{v:>6}건 ({v / total * 100:>5.1f}%)")
    return "\n".join(lines)


def validation_block(rep: ValidationReport) -> str:
    lines = []
    if rep.in_sample and rep.out_of_sample:
        lines.append(f"  {'구간':<10}{'기간':<26}{'거래':>6}{'PF':>8}"
                     f"{'CAGR':>9}{'MDD':>9}")
        for s in (rep.in_sample, rep.out_of_sample):
            lines.append(
                f"  {s.label:<10}{str(s.start.date()) + '~' + str(s.end.date()):<26}"
                f"{s.trades:>6}{_fmt(s.pf, '{:>8.2f}')}"
                f"{_fmt(s.cagr, '{:>8.2f}')}%{s.mdd:>8.2f}%"
            )
        lines.append(f"\n  OOS 재현율: {_fmt(rep.oos_ratio, '{:.2f}')} "
                     f"(기준 {rep.criteria.get('min_oos_ratio', 0.6)})")
    if rep.folds:
        lines.append(f"\n  워크포워드 {len(rep.folds)}구간")
        lines.append(f"  {'구간':<8}{'기간':<26}{'거래':>6}{'PF':>8}{'MDD':>9}")
        for f in rep.folds:
            lines.append(
                f"  {f.label:<8}{str(f.start.date()) + '~' + str(f.end.date()):<26}"
                f"{f.trades:>6}{_fmt(f.pf, '{:>8.2f}')}{f.mdd:>8.2f}%"
            )
    return "\n".join(lines) or "  (검증 데이터 없음)"


def sensitivity_block(rep: ValidationReport) -> str:
    if not rep.sensitivity:
        return "  (민감도 분석 미수행)"
    lines = []
    for key, rows in rep.sensitivity.items():
        lines.append(f"\n  {key}")
        lines.append(f"  {'값':>10}{'거래':>7}{'PF':>8}{'CAGR':>9}{'MDD':>9}{'기대R':>9}")
        for row in rows:
            if "error" in row:
                lines.append(f"  {str(row['value']):>10}  오류: {row['error']}")
                continue
            lines.append(
                f"  {str(row['value']):>10}{row['trades']:>7}"
                f"{_fmt(row['pf'], '{:>8.2f}')}"
                f"{_fmt(row['cagr_pct'], '{:>8.2f}')}%"
                f"{row['mdd_pct']:>8.2f}%"
                f"{_fmt(row['expectancy_r'], '{:>9.3f}')}"
            )
    return "\n".join(lines)


def verdict_block(rep: ValidationReport) -> str:
    lines = [f"  판정: {rep.verdict}"]
    for r in rep.reasons:
        mark = "○" if ("충족" in r or "이내" in r or "PF>1" in r) else "×"
        lines.append(f"    {mark} {r}")
    return "\n".join(lines)


def console(r: BacktestResult, rep: Optional[ValidationReport] = None) -> str:
    bar = "=" * 78
    parts = [
        bar, " 백테스트 결과", bar,
        metrics_block(r),
        "\n 전략별 성과", "-" * 78, strategy_block(r),
        "\n 신호 차단 집계", "-" * 78, blocked_block(r),
    ]
    if rep is not None:
        parts += ["\n 검증 (인샘플/OOS · 워크포워드)", "-" * 78,
                  validation_block(rep)]
        if rep.sensitivity:
            parts += ["\n 파라미터 민감도", "-" * 78, sensitivity_block(rep)]
        parts += ["\n" + bar, " 판정", bar, verdict_block(rep), bar]
    else:
        parts.append(bar)
    return "\n".join(parts)


def save(
    r: BacktestResult,
    rep: Optional[ValidationReport] = None,
    *,
    out_dir: Path | str = REPORT_DIR,
    tag: Optional[str] = None,
) -> dict:
    """리포트·자본곡선·체결내역을 파일로 저장한다."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = tag or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    paths = {}
    md = out / f"backtest_{stamp}.md"
    body = [
        f"# 백테스트 리포트 ({stamp})", "",
        "## 설정", "```",
        "\n".join(f"{k}: {v}" for k, v in r.params.items()),
        "```", "",
        "## 성과지표", "```", metrics_block(r), "```", "",
        "## 전략별", "```", strategy_block(r), "```", "",
        "## 차단 집계", "```", blocked_block(r), "```", "",
    ]
    if rep is not None:
        body += ["## 검증", "```", validation_block(rep), "```", "",
                 "## 판정", "```", verdict_block(rep), "```", ""]
        if rep.sensitivity:
            body += ["## 파라미터 민감도", "```", sensitivity_block(rep), "```", ""]
    if not r.monthly.empty:
        body += ["## 월별 수익률 (%)", "",
                 r.monthly.round(2).to_markdown(), ""]
    md.write_text("\n".join(body), encoding="utf-8")
    paths["report"] = md

    eq = out / f"equity_{stamp}.csv"
    r.equity.to_frame("equity").to_csv(eq)
    paths["equity"] = eq

    if r.trades:
        tr = out / f"trades_{stamp}.csv"
        pd.DataFrame([{
            "symbol": t.symbol, "side": t.side, "strategy": t.strategy,
            "entry_time": t.entry_time, "exit_time": t.exit_time,
            "entry_price": t.entry_price, "exit_price": t.exit_price,
            "quantity": t.quantity, "pnl": t.pnl, "commission": t.commission,
            "exit_reason": t.exit_reason, "bars_held": t.bars_held,
            "r_multiple": t.r_multiple,
        } for t in r.trades]).to_csv(tr, index=False)
        paths["trades"] = tr
    return paths
