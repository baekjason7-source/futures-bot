"""
trading/features/cli.py — 피처 점검 CLI

사용법
    python -m trading.features.cli                # config 활성 자산
    python -m trading.features.cli GLD USO
    python -m trading.features.cli --regime-table # 레짐 분포·구간별 수익률
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone

import numpy as np

from trading.data import load_ohlcv
from trading.data.base import DataQualityError
from trading.data.quality import QualityPolicy
from trading.features import compute_features, required_bars
from trading.features.regime import Regime


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="지표·레짐 점검")
    ap.add_argument("symbols", nargs="*")
    ap.add_argument("--timeframe", default=None)
    ap.add_argument("--provider", default="yfinance")
    ap.add_argument("--regime-table", action="store_true", help="레짐별 수익률 분포 출력")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(message)s")

    import config.settings as cs
    try:
        st = cs.load()
    except cs.ConfigError as e:
        print(f"설정 오류: {e}", file=sys.stderr)
        return 2

    symbols = args.symbols or [i.symbol for i in st.active_universe]
    timeframe = args.timeframe or st.timeframe
    policy = QualityPolicy(allow_stale=True)

    print(f"최소 필요 봉수: {required_bars()}")
    print("=" * 92)
    print(f"{'심볼':<6}{'봉수':>7}{'종가':>10}{'ATR':>8}{'ATR%':>7}"
          f"{'ADX':>7}{'RSI':>7}{'%b':>7}{'DC상단':>10}{'레짐':>9}")

    results = []
    for sym in symbols:
        try:
            df, _ = load_ohlcv(sym, timeframe, provider=args.provider,
                               policy=policy, strict=False,
                               now=datetime.now(timezone.utc))
            f = compute_features(df)
            last = f.iloc[-1]
            print(f"{sym:<6}{len(f):>7}{last['close']:>10.2f}{last['atr']:>8.2f}"
                  f"{last['atr_pct']*100:>6.2f}%{last['adx']:>7.1f}{last['rsi']:>7.1f}"
                  f"{last['bb_pos']:>7.2f}{last['dc_upper']:>10.2f}{last['regime']:>9}")
            results.append((sym, f))
        except DataQualityError as e:
            print(f"{sym:<6} 실패: {e}")

    if args.regime_table:
        for sym, f in results:
            print("\n" + "=" * 92)
            print(f"{sym} — 레짐별 분포 및 익일 수익률")
            print(f"{'레짐':<10}{'봉수':>7}{'비율':>8}{'평균수익률':>12}"
                  f"{'표준편차':>11}{'연율화변동성':>13}")
            nxt = f["close"].pct_change().shift(-1)
            total = len(f)
            for r in (Regime.LOW, Regime.NORMAL, Regime.HIGH, Regime.UNKNOWN):
                m = f["regime"] == r.value
                n = int(m.sum())
                if not n:
                    continue
                sub = nxt[m].dropna()
                mean = sub.mean() * 100 if len(sub) else np.nan
                sd = sub.std() * 100 if len(sub) else np.nan
                ann = f.loc[m, "realized_vol"].mean() * 100
                print(f"{r.value:<10}{n:>7}{n/total*100:>7.1f}%"
                      f"{mean:>11.3f}%{sd:>10.3f}%{ann:>12.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
