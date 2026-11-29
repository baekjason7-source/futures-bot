"""
trading/signals/cli.py — 신호 발생 점검 CLI

과거 전 구간을 봉 단위로 순회하며 신호 발생 빈도를 집계한다.
수익성 평가가 아니라 '신호가 과도하거나 전무하지 않은지' 확인하는 용도다.
(성과 판정은 STEP 6~7 백테스터에서 수행한다)

사용법
    python -m trading.signals.cli
    python -m trading.signals.cli GLD --by-year
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

from trading.data import load_ohlcv
from trading.data.base import DataQualityError
from trading.data.quality import QualityPolicy
from trading.features import compute_features, feature_params_from, feature_params_from, required_bars
from trading.signals import build, evaluate
from trading.types import AccountState, Context


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="신호 발생 빈도 점검")
    ap.add_argument("symbols", nargs="*")
    ap.add_argument("--timeframe", default=None)
    ap.add_argument("--provider", default="yfinance")
    ap.add_argument("--by-year", action="store_true", help="연도별 집계 출력")
    ap.add_argument("--no-guard", action="store_true", help="이벤트 가드 비활성")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(message)s")

    import config.settings as cs
    try:
        st = cs.load()
    except cs.ConfigError as e:
        print(f"설정 오류: {e}", file=sys.stderr)
        return 2

    engine = build(st)
    fparams = feature_params_from(st)
    if args.no_guard:
        engine.guard = None

    symbols = args.symbols or [i.symbol for i in st.active_universe]
    timeframe = args.timeframe or st.timeframe
    policy = QualityPolicy(allow_stale=True)
    account = AccountState(equity=st.equity, cash=st.equity)
    warmup = max(required_bars(fparams), engine.required_bars())

    print(f"전략: {', '.join(s.name for s in engine.strategies)} / "
          f"가드: {'없음' if engine.guard is None else 'macro_event'}")
    print(f"워밍업: {warmup}봉")
    print("=" * 86)

    for sym in symbols:
        try:
            df, _ = load_ohlcv(sym, timeframe, provider=args.provider,
                               policy=policy, strict=False,
                               now=datetime.now(timezone.utc))
        except DataQualityError as e:
            print(f"{sym}: 수집 실패 — {e}")
            continue

        feat = compute_features(df, fparams)
        n = len(feat)
        if n <= warmup:
            print(f"{sym}: 봉 부족 ({n} ≤ {warmup})")
            continue

        by_strategy: Counter = Counter()
        by_side: Counter = Counter()
        blocked: Counter = Counter()
        by_year: defaultdict = defaultdict(Counter)
        rr_values = []

        for i in range(warmup, n):
            window = feat.iloc[: i + 1]
            ts = window.index[-1].to_pydatetime()
            ctx = Context(now=ts, account=account)
            res = evaluate(engine, sym, window, ctx)

            for b in res.blocked:
                blocked[b.reason.value] += 1
            if res.signal is None:
                continue
            s = res.signal
            by_strategy[s.strategy] += 1
            by_side[s.side.value] += 1
            by_year[ts.year][s.side.value] += 1
            if s.rr_ratio:
                rr_values.append(s.rr_ratio)

        total = sum(by_side.values())
        bars = n - warmup
        print(f"\n{sym} — 평가 {bars}봉 / 신호 {total}건 "
              f"(발생률 {total / bars * 100:.1f}%)")
        print(f"  전략별 : " + (", ".join(f"{k} {v}건" for k, v in by_strategy.items())
                              or "없음"))
        print(f"  방향별 : " + (", ".join(f"{k} {v}건" for k, v in by_side.items())
                              or "없음"))
        if rr_values:
            print(f"  손익비 : 평균 {sum(rr_values) / len(rr_values):.2f} "
                  f"(목표가 있는 신호 {len(rr_values)}건)")
        print(f"  차단   : " + (", ".join(f"{k} {v}건" for k, v in blocked.most_common())
                              or "없음"))

        if args.by_year and by_year:
            print(f"  {'연도':<8}{'롱':>6}{'숏':>6}{'합계':>7}")
            for year in sorted(by_year):
                c = by_year[year]
                print(f"  {year:<8}{c.get('LONG', 0):>6}{c.get('SHORT', 0):>6}"
                      f"{sum(c.values()):>7}")
        print("-" * 86)
    return 0


if __name__ == "__main__":
    sys.exit(main())
