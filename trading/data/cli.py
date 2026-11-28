"""
trading/data/cli.py — 데이터 점검 CLI

사용법
    python -m trading.data.cli                 # config 의 활성 자산 전체 점검
    python -m trading.data.cli GLD USO         # 특정 심볼만
    python -m trading.data.cli --timeframe 1h
    python -m trading.data.cli --provider csv --no-strict
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone

from trading.data import get_provider, load_ohlcv
from trading.data.base import DataQualityError
from trading.data.quality import QualityPolicy


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="시세 데이터 수집 및 품질 점검")
    ap.add_argument("symbols", nargs="*", help="점검할 심볼 (미지정 시 config 활성 자산)")
    ap.add_argument("--timeframe", default=None, help="1m|5m|15m|1h|4h|1d")
    ap.add_argument("--provider", default=None, help="yfinance|csv")
    ap.add_argument("--no-strict", action="store_true", help="ERROR 에도 중단하지 않음")
    ap.add_argument("--allow-stale", action="store_true", help="데이터 지연 허용(백테스트)")
    ap.add_argument("--no-cache", action="store_true", help="캐시 무시")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )

    import config.settings as cs

    try:
        st = cs.load()
    except cs.ConfigError as e:
        print(f"설정 오류: {e}", file=sys.stderr)
        return 2

    symbols = args.symbols or [i.symbol for i in st.active_universe]
    timeframe = args.timeframe or st.timeframe
    provider_name = args.provider or st.secret("DATA_PROVIDER") or "yfinance"

    kwargs = {"use_cache": not args.no_cache} if provider_name == "yfinance" else {}
    provider = get_provider(provider_name, **kwargs)
    policy = QualityPolicy(allow_stale=args.allow_stale)
    now = datetime.now(timezone.utc)

    print(f"공급자: {provider.name} / 타임프레임: {timeframe} / 대상: {', '.join(symbols)}")
    print("=" * 78)

    rows, failed = [], 0
    for sym in symbols:
        try:
            df, rep = load_ohlcv(
                sym, timeframe, provider=provider, policy=policy,
                strict=not args.no_strict, now=now,
            )
            rows.append((sym, len(df), rep.first, rep.last,
                         len(rep.errors), len(rep.warnings),
                         "통과" if rep.ok else "실패"))
            if not rep.ok:
                failed += 1
            print(rep.summary())
        except DataQualityError as e:
            failed += 1
            rows.append((sym, 0, None, None, 1, 0, "실패"))
            print(f"{sym}: 수집·검증 실패\n  {e}")
        print("-" * 78)

    # ── 요약표 ───────────────────────────────────
    print(f"{'심볼':<8}{'봉수':>7}{'시작':>13}{'종료':>13}{'ERR':>5}{'WARN':>6}{'판정':>7}")
    for sym, n, first, last, ne, nw, verdict in rows:
        f = first.date().isoformat() if first is not None else "-"
        l = last.date().isoformat() if last is not None else "-"
        print(f"{sym:<8}{n:>7}{f:>13}{l:>13}{ne:>5}{nw:>6}{verdict:>7}")
    print(f"\n총 {len(rows)}개 중 {len(rows) - failed}개 통과 / {failed}개 실패")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
