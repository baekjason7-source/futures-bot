"""
trading/research/factor_cli.py — 주식 횡단면 팩터 검정 실행

사용법
    python -m trading.research.factor_cli
    python -m trading.research.factor_cli --holdings   # 최근 보유 내역 포함
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Dict

import numpy as np
import pandas as pd

from trading.data import get_provider, load_ohlcv
from trading.data.quality import QualityPolicy
from trading.research import factor_study as fs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="주식 횡단면 팩터 검정 (사전등록 규격)")
    ap.add_argument("--provider", default="yfinance")
    ap.add_argument("--holdings", action="store_true", help="최근 보유 내역 출력")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(message)s")

    print("=" * 92)
    print(" 주식 횡단면 팩터 검정 — 사전등록 규격")
    print(" (docs/EQUITY_FACTOR_PREREGISTRATION.md / 양성 대조군)")
    print("=" * 92)
    print(f" 유니버스 : ETF {len(fs.UNIVERSE)}개 (섹터 {len(fs.SECTORS)} + "
          f"국가 {len(fs.COUNTRIES)})")
    print(f" 파라미터 : 모멘텀 {fs.MOM_LOOKBACK_MONTHS}-{fs.MOM_SKIP_MONTHS} / "
          f"변동성 {fs.VOL_LOOKBACK_DAYS}일 / 분위 {fs.QUANTILE:.0%} / "
          f"편도비용 {fs.COST_ONE_WAY:.2%}")
    print(f" 가격기준 : {'총수익(배당 반영)' if fs.TOTAL_RETURN else '가격만'}")
    print(f" 구간     : 인샘플 {fs.IS_START}~{fs.IS_END} / "
          f"홀드아웃 {fs.OOS_START}~오늘")
    print(f" 임계 t값 : 인샘플 {fs.CRITICAL_T_IS} / 홀드아웃 {fs.CRITICAL_T_OOS}")
    print("=" * 92)

    policy = QualityPolicy(allow_stale=True)
    provider = (get_provider(args.provider, total_return=fs.TOTAL_RETURN)
                if args.provider == "yfinance" else args.provider)
    prices: Dict[str, pd.DataFrame] = {}
    for sym in fs.UNIVERSE:
        try:
            df, _ = load_ohlcv(sym, "1d", provider=provider,
                               policy=policy, strict=False)
            prices[sym] = df
        except Exception as e:
            print(f"  {sym}: 수집 실패 — {str(e)[:50]}", file=sys.stderr)

    panel = fs.build_panel(prices)
    print(f"\n 패널 구성: {panel.shape[1]}종목 × {panel.shape[0]:,}일 "
          f"({panel.index[0].date()} ~ {panel.index[-1].date()})")

    results = {}
    for name in fs.SIGNALS:
        ls, lo, holdings = fs.run_factor(panel, name)
        results[name] = (ls, lo, holdings)

    header = (f" {'구간':<12}{'개월':>6}{'월평균':>10}{'t값':>8}"
              f"{'연수익':>9}{'연변동':>8}{'Sharpe':>8}{'승률':>8}{'MDD':>9}")

    for name, (ls, lo, holdings) in results.items():
        print("\n" + "=" * 92)
        print(f" {name}")
        print("=" * 92)
        ins, oos = fs.split(ls)
        print(" [롱숏] 상위분위 - 하위분위 - 거래비용")
        print(header)
        print(" " + "-" * 82)
        for r in (ins, oos):
            print(" " + r.line())

        lins, loos = fs.split(lo)
        print("\n [롱온리] 상위분위 - 동일가중 전체 (참고, 판정 근거 아님)")
        print(header)
        print(" " + "-" * 82)
        for r in (lins, loos):
            print(" " + r.line())

        v, reasons = fs.verdict(ins, oos)
        print(f"\n 판정: {v}")
        for r in reasons:
            mark = "○" if ("충족" in r or "일치" in r) else "×"
            print(f"   {mark} {r}")

        if args.holdings and not holdings.empty:
            print(f"\n 최근 보유 내역 (최근 3개월)")
            for _, row in holdings.tail(3).iterrows():
                print(f"   {str(row['date'].date())}  롱 {row['long']}")
                print(f"               숏 {row['short']}")

    print("\n" + "=" * 92)
    print(" 종합")
    print("=" * 92)
    passed = [n for n, (ls, _, _) in results.items()
              if fs.verdict(*fs.split(ls))[0] == "통과"]
    if len(passed) == len(results):
        print(f" 통과: {', '.join(passed)} (전부)")
        print(" → 파이프라인이 알려진 효과를 탐지한다. 앞선 음성 결과의 신뢰도가 올라간다.")
    elif passed:
        print(f" 통과: {', '.join(passed)} / 탈락: "
              f"{', '.join(n for n in results if n not in passed)}")
        print(" → 부분 검증. 통과한 쪽의 효과 크기로 실용성을 판단한다.")
    else:
        print(" 통과한 가설 없음.")
        print(" → 사전등록 7절에 따라, 파이프라인 탐지력 또는 유니버스에 문제가")
        print("    있을 가능성을 함께 검토해야 한다. 앞선 음성 결과를 '우위 없음'으로")
        print("    단정하기 어려워진다.")
    print(f"\n 세션 누적 검정 수: 6개 (돌파전략 계열 + COT 4 + 본 연구 2)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
