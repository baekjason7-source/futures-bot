"""
trading/backtest/cli.py — 백테스트 실행

사용법
    python -m trading.backtest.cli                      # 전 구간 + 검증 + 판정
    python -m trading.backtest.cli --start 2015-01-01
    python -m trading.backtest.cli --sensitivity         # 민감도 포함(느림)
    python -m trading.backtest.cli --no-save
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Dict

import pandas as pd

from trading.backtest import report as report_mod
from trading.backtest.engine import Backtester
from trading.backtest.validate import full_validation
from trading.data import load_ohlcv
from trading.data.base import DataQualityError
from trading.data.quality import QualityPolicy

SENSITIVITY_GRID = {
    "trend_breakout": {
        "donchian_period": [20, 35, 55, 80, 120],
        "adx_min": [15, 20, 25, 30, 35],
        "atr_stop_mult": [1.5, 2.0, 2.5, 3.0, 4.0],
    },
    "mean_reversion": {
        "rsi_oversold": [20, 25, 30, 35],
        "bb_std": [1.5, 2.0, 2.5],
    },
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="백테스트 및 과최적화 검증")
    ap.add_argument("symbols", nargs="*")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--provider", default="yfinance")
    ap.add_argument("--sensitivity", action="store_true", help="파라미터 민감도 포함")
    ap.add_argument("--no-validate", action="store_true", help="분리검증 생략")
    ap.add_argument("--no-save", action="store_true", help="파일 저장 생략")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(message)s")

    import config.settings as cs
    try:
        st = cs.load()
    except cs.ConfigError as e:
        print(f"설정 오류: {e}", file=sys.stderr)
        return 2

    symbols = args.symbols or [i.symbol for i in st.active_universe]
    policy = QualityPolicy(allow_stale=True)

    data: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        try:
            df, rep = load_ohlcv(sym, st.timeframe, provider=args.provider,
                                 policy=policy, strict=False)
            data[sym] = df
            print(f"{sym}: {len(df)}봉 ({df.index[0].date()} ~ {df.index[-1].date()})"
                  f" ERROR {len(rep.errors)} / WARN {len(rep.warnings)}")
        except DataQualityError as e:
            print(f"{sym}: 수집 실패 — {e}", file=sys.stderr)

    if not data:
        print("백테스트할 데이터가 없습니다", file=sys.stderr)
        return 1

    if args.start or args.end or args.no_validate:
        result = Backtester(st).run(data, start=args.start, end=args.end)
        validation = None
    else:
        grid = SENSITIVITY_GRID if args.sensitivity else None
        result, validation = full_validation(st, data, grid=grid)

    print(report_mod.console(result, validation))

    if not args.no_save:
        paths = report_mod.save(result, validation)
        print("\n저장된 파일")
        for k, v in paths.items():
            print(f"  {k:<8} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
