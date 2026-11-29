"""
trading/risk/cli.py — 전체 파이프라인 드라이런

데이터 → 피처 → 신호 → 리스크 심사까지 최신 봉 기준으로 실행하고
승인 주문과 차단 사유를 출력한다. 주문은 전송하지 않는다.

사용법
    python -m trading.risk.cli
    python -m trading.risk.cli --equity 50000
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone

from trading.data import load_ohlcv
from trading.data.base import DataQualityError
from trading.data.quality import QualityPolicy
from trading.features import compute_features, feature_params_from
from trading.risk import RiskEngine, min_equity_for_one_lot
from trading.signals import build, evaluate
from trading.types import AccountState, Context


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="신호·리스크 드라이런 (주문 미전송)")
    ap.add_argument("symbols", nargs="*")
    ap.add_argument("--equity", type=float, default=None)
    ap.add_argument("--provider", default="yfinance")
    ap.add_argument("--allow-stale", action="store_true", default=True)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(message)s")

    import config.settings as cs
    try:
        st = cs.load()
    except cs.ConfigError as e:
        print(f"설정 오류: {e}", file=sys.stderr)
        return 2

    equity = args.equity or st.equity
    symbols = args.symbols or [i.symbol for i in st.active_universe]
    engine = build(st)
    fparams = feature_params_from(st)
    risk = RiskEngine(st)
    account = AccountState(equity=equity, cash=equity)
    now = datetime.now(timezone.utc)
    ctx = Context(now=now, account=account)
    policy = QualityPolicy(allow_stale=args.allow_stale)

    print(f"모드 {st.mode} / 자본 {equity:,.0f} {st.base_currency} / "
          f"거래당 리스크 {st.risk.risk_per_trade_pct}%")
    print("=" * 84)

    signals, history = [], {}
    for sym in symbols:
        try:
            df, _ = load_ohlcv(sym, st.timeframe, provider=args.provider,
                               policy=policy, strict=False, now=now)
        except DataQualityError as e:
            print(f"{sym}: 수집 실패 — {e}")
            continue
        history[sym] = df["close"]
        feat = compute_features(df, fparams)
        res = evaluate(engine, sym, feat, ctx)
        last = feat.iloc[-1]
        state = "신호" if res.signal else (res.note or "신호 없음")
        print(f"{sym:<6} 종가 {last['close']:>9.2f}  레짐 {last['regime']:<8}"
              f"ADX {last['adx']:>5.1f}  RSI {last['rsi']:>5.1f}  → {state}")
        for b in res.blocked:
            print(f"        차단: {b.reason.value} — {b.detail}")
        if res.signal:
            s = res.signal
            print(f"        {s.side.value} 진입 {s.entry:,.2f} / 손절 {s.stop:,.2f}"
                  f" / 강도 {s.strength:.2f}")
            print(f"        근거: {s.reason}")
            signals.append(s)

    print("=" * 84)
    if not signals:
        print("리스크 심사 대상 신호 없음")
        return 0

    report = risk.evaluate_all(signals, account, ctx, price_history=history)
    print(report.summary())

    print("\n참고 — 1단위 보유에 필요한 최소 자본 (현재 손절폭 기준)")
    for s in signals:
        inst = st.instrument(s.symbol)
        need = min_equity_for_one_lot(
            s.risk_per_unit, risk_per_trade_pct=st.risk.risk_per_trade_pct,
            multiplier=inst.multiplier,
        )
        mark = "충족" if equity >= need else "부족"
        print(f"  {s.symbol:<6} {need:>12,.0f} {st.base_currency}  ({mark})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
