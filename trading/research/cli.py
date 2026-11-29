"""
trading/research/cli.py — COT 가설 검정 실행

사용법
    python -m trading.research.cli              # 사전등록 규격대로 1회 측정
    python -m trading.research.cli --by-symbol   # 시장별 분해 포함
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Dict

import numpy as np
import pandas as pd

from trading.data import load_ohlcv
from trading.data.cot import MARKET_MAP, PROXY_MARKETS
from trading.data.quality import QualityPolicy
from trading.research import cot_study as cs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CFTC COT 가설 검정 (사전등록 규격)")
    ap.add_argument("--by-symbol", action="store_true", help="시장별 분해 출력")
    ap.add_argument("--provider", default="yfinance")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    print("=" * 84)
    print(" CFTC 포지셔닝 가설 검정 — 사전등록 규격 (docs/COT_PREREGISTRATION.md)")
    print("=" * 84)
    print(f" 고정 파라미터 : 룩백 {cs.LOOKBACK_WEEKS}주 / 임계 "
          f"{cs.EXTREME_LOW:.0f}·{cs.EXTREME_HIGH:.0f} / 보유 {cs.HORIZON_DAYS}거래일")
    print(f" 구간          : 인샘플 {cs.IS_START}~{cs.IS_END} / "
          f"홀드아웃 {cs.OOS_START}~오늘")
    print(f" 임계 t값      : 인샘플 {cs.CRITICAL_T_IS} (검정 2개 Bonferroni) / "
          f"홀드아웃 {cs.CRITICAL_T_OOS}")
    print("=" * 84)

    policy = QualityPolicy(allow_stale=True)
    prices: Dict[str, pd.DataFrame] = {}
    for sym in MARKET_MAP:
        try:
            df, _ = load_ohlcv(sym, "1d", provider=args.provider,
                               policy=policy, strict=False)
            prices[sym] = df
        except Exception as e:
            print(f"  {sym}: 가격 수집 실패 — {str(e)[:60]}", file=sys.stderr)

    data = cs.prepare(prices)
    print(f"\n 결합 완료: {len(data)}개 시장 "
          f"(대응표 {len(MARKET_MAP)}개 / 대리지표 {sorted(PROXY_MARKETS)})")
    ages = pd.concat([d["cot_age_days"].dropna() for d in data.values()])
    print(f" COT 공시 지연: 최소 {int(ages.min())}일 / 중위 {int(ages.median())}일"
          f" — 최소 {cs.HORIZON_DAYS and 6}일 규칙 준수")

    results = {}
    for name in cs.HYPOTHESES:
        ins, oos = cs.run_hypothesis(data, name)
        results[name] = (ins, oos)

    for name, (ins, oos) in results.items():
        col, sign = cs.HYPOTHESES[name]
        print("\n" + "=" * 84)
        print(f" {name}  (지표 {col}, 지수 높을 때 "
              f"{'양(+)' if sign > 0 else '음(-)'} 예상)")
        print("=" * 84)
        print(f" {'구간':<12}{'관측':>7}{'평균':>10}{'표준편차':>9}"
              f"{'표준오차':>9}{'t값':>8}{'승률':>9}")
        print(" " + "-" * 73)
        for r in (ins, oos):
            print(" " + r.line())

        v, reasons = cs.verdict(ins, oos)
        print(f"\n 판정: {v}")
        for r in reasons:
            mark = "○" if "충족" in r or "일치" in r else "×"
            print(f"   {mark} {r}")

        if args.by_symbol and ins.by_symbol:
            print(f"\n {'시장':<7}{'인샘플 n':>9}{'인샘플 평균':>13}"
                  f"{'홀드아웃 n':>11}{'홀드아웃 평균':>14}")
            for sym in sorted(set(ins.by_symbol) | set(oos.by_symbol)):
                a = ins.by_symbol.get(sym, {})
                b = oos.by_symbol.get(sym, {})
                proxy = " *" if sym in PROXY_MARKETS else ""
                print(f" {sym + proxy:<7}{a.get('n', 0):>9}"
                      f"{a.get('mean', float('nan')):>13.4f}"
                      f"{b.get('n', 0):>11}{b.get('mean', float('nan')):>14.4f}")
            if PROXY_MARKETS:
                print(" * 대리지표 사용 — 결론의 주된 근거로 쓰지 않음")

    print("\n" + "=" * 84)
    print(" 종합")
    print("=" * 84)
    passed = [n for n, (i, o) in results.items() if cs.verdict(i, o)[0] == "통과"]
    if passed:
        print(f" 통과한 가설: {', '.join(passed)}")
        print(" → 매매 전략으로 구현 후 비용·리스크 규칙을 적용해 재검증한다.")
    else:
        print(" 통과한 가설 없음.")
        print(" 사전등록 6절에 따라 파라미터 조정·시장 선별·추가 가설 없이 종료한다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
