"""
trading/execution/cli.py — 페이퍼 거래 사이클 실행

사용법
    python -m trading.execution.cli                 # 1회 사이클
    python -m trading.execution.cli --report         # 사이클 후 일간 리포트
    python -m trading.execution.cli --weekly         # 주간 리포트
    python -m trading.execution.cli --status         # 현재 상태만 조회
    python -m trading.execution.cli --reset          # 페이퍼 상태 초기화
"""

from __future__ import annotations

import argparse
import logging
import sys

from trading.execution.runner import TradingSession


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="페이퍼 거래 사이클")
    ap.add_argument("--provider", default="yfinance")
    ap.add_argument("--report", action="store_true", help="일간 리포트 생성")
    ap.add_argument("--weekly", action="store_true", help="주간 리포트 생성")
    ap.add_argument("--status", action="store_true", help="상태만 조회(거래 없음)")
    ap.add_argument("--reset", action="store_true", help="페이퍼 상태 초기화")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    import config.settings as cs
    try:
        st = cs.load()
    except cs.ConfigError as e:
        print(f"설정 오류: {e}", file=sys.stderr)
        return 2

    session = TradingSession(st, provider=args.provider)

    if args.reset:
        if hasattr(session.broker, "reset"):
            session.broker.reset()
            print("페이퍼 상태를 초기화했습니다.")
        return 0

    if args.status:
        a = session.broker.account()
        print(f"브로커 : {session.broker.name}")
        print(f"자본   : {a.equity:,.2f} {st.base_currency}")
        print(f"현금   : {a.cash:,.2f} / 증거금 {a.margin_used:,.2f} "
              f"(버퍼 {a.margin_buffer_pct:.1f}%)")
        print(f"당일   : {a.realized_pnl_today:+,.2f} ({a.pnl_pct_today():+.2f}%)")
        print(f"주간   : {a.realized_pnl_week:+,.2f} ({a.pnl_pct_week():+.2f}%)")
        if a.positions:
            print("포지션 :")
            for s, p in a.positions.items():
                print(f"  {s} {p.side.value} {p.quantity:g} @ {p.avg_price:,.2f} "
                      f"손절 {p.stop_price:,.2f} ({p.strategy})")
        else:
            print("포지션 : 없음")
        return 0

    rep = session.cycle()
    print(rep.summary())

    if args.report:
        p = session.journal.daily_report(session.broker.account())
        print(f"\n일간 리포트: {p}")
    if args.weekly:
        p = session.journal.weekly_report(session.broker.account())
        print(f"주간 리포트: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
