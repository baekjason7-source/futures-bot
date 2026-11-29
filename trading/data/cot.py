"""
trading/data/cot.py — CFTC 포지셔닝(COT) 데이터

출처: CFTC Legacy Futures-Only 보고서 (Socrata 데이터셋 6dca-aqww)
주기: 주간, 화요일 장 마감 기준

공시 지연
    보고서는 화요일 기준 포지션을 금요일 15:30 ET 에 공시한다.
    화요일 데이터를 화요일에 쓰면 3일간의 미래 정보를 쓰는 것이 된다.
    PUBLICATION_LAG_DAYS 로 기준일 + 6일(다음 월요일) 이후부터만 사용한다.
    (사전등록 문서 1-2 절)
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

log = logging.getLogger(__name__)

ENDPOINT = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"
CACHE_DIR = Path("data/cot")
PUBLICATION_LAG_DAYS = 6          # 보고 기준일(화) → 다음 월요일
MAX_CACHE_AGE_DAYS = 14           # 캐시 최신 보고일 허용 경과일 (주간 보고 2회분)
PAGE = 5000
RETRY = 3
BACKOFF_SEC = 2

FIELDS = [
    "report_date_as_yyyy_mm_dd",
    "market_and_exchange_names",
    "comm_positions_long_all",
    "comm_positions_short_all",
    "noncomm_positions_long_all",
    "noncomm_positions_short_all",
    "open_interest_all",
]

# 사전등록 문서 1-4 절의 대응표 (ETF → CFTC 시장명)
MARKET_MAP: Dict[str, str] = {
    "GLD":  "GOLD - COMMODITY EXCHANGE INC.",
    "SLV":  "SILVER - COMMODITY EXCHANGE INC.",
    "PPLT": "PLATINUM - NEW YORK MERCANTILE EXCHANGE",
    "PALL": "PALLADIUM - NEW YORK MERCANTILE EXCHANGE",
    "USO":  "WTI-PHYSICAL - NEW YORK MERCANTILE EXCHANGE",
    "BNO":  "BRENT LAST DAY - NEW YORK MERCANTILE EXCHANGE",
    "UNG":  "HENRY HUB - NEW YORK MERCANTILE EXCHANGE",
    "UGA":  "GASOLINE RBOB - NEW YORK MERCANTILE EXCHANGE",
    "DBB":  "COPPER- #1 - COMMODITY EXCHANGE INC.",      # 바스켓 → 구리 대리지표
    "CORN": "CORN - CHICAGO BOARD OF TRADE",
    "WEAT": "WHEAT-SRW - CHICAGO BOARD OF TRADE",
    "SOYB": "SOYBEANS - CHICAGO BOARD OF TRADE",
    "CANE": "SUGAR NO. 11 - ICE FUTURES U.S.",
    "TLT":  "UST BOND - CHICAGO BOARD OF TRADE",
    "IEF":  "UST 10Y NOTE - CHICAGO BOARD OF TRADE",
    "UUP":  "USD INDEX - ICE FUTURES U.S.",
    "FXE":  "EURO FX - CHICAGO MERCANTILE EXCHANGE",
    "FXY":  "JAPANESE YEN - CHICAGO MERCANTILE EXCHANGE",
}

PROXY_MARKETS = {"DBB"}     # 대리지표 사용 — 결론의 주된 근거로 쓰지 않는다

# CFTC 는 2022-02-08 자로 시장명을 일괄 변경했다.
# 전임 명칭은 2022-02-01 에 끝나고 후임 명칭이 2022-02-08 에 시작하므로
# 동일 계약의 개명으로 보고 시계열을 연결한다(부칙 1, 3절).
# 연결 없이 후임 명칭만 쓰면 2022년 이전 이력이 통째로 누락된다.
LEGACY_NAMES: Dict[str, List[str]] = {
    "WTI-PHYSICAL - NEW YORK MERCANTILE EXCHANGE":
        ["CRUDE OIL, LIGHT SWEET - NEW YORK MERCANTILE EXCHANGE"],
    "BRENT LAST DAY - NEW YORK MERCANTILE EXCHANGE":
        ["BRENT CRUDE OIL LAST DAY - NEW YORK MERCANTILE EXCHANGE"],
    "HENRY HUB - NEW YORK MERCANTILE EXCHANGE":
        ["NATURAL GAS - NEW YORK MERCANTILE EXCHANGE"],
    "GASOLINE RBOB - NEW YORK MERCANTILE EXCHANGE":
        ["GASOLINE BLENDSTOCK (RBOB) - NEW YORK MERCANTILE EXCHANGE"],
    "COPPER- #1 - COMMODITY EXCHANGE INC.":
        ["COPPER-GRADE #1 - COMMODITY EXCHANGE INC."],
    "WHEAT-SRW - CHICAGO BOARD OF TRADE":
        ["WHEAT - CHICAGO BOARD OF TRADE"],
    "SUGAR NO. 11 - ICE FUTURES U.S.":
        ["SUGAR NO. 11 - NEW YORK BOARD OF TRADE"],
    "UST BOND - CHICAGO BOARD OF TRADE":
        ["U.S. TREASURY BONDS - CHICAGO BOARD OF TRADE"],
    "UST 10Y NOTE - CHICAGO BOARD OF TRADE":
        ["10-YEAR U.S. TREASURY NOTES - CHICAGO BOARD OF TRADE"],
    "USD INDEX - ICE FUTURES U.S.":
        ["U.S. DOLLAR INDEX - ICE FUTURES U.S.",
         "U.S. DOLLAR INDEX - NEW YORK BOARD OF TRADE"],
}

# 전임·후임 계열이 한동안 공존해 단순 개명으로 보기 어려운 시장
SPLICE_CAVEAT = {"UNG"}


class CotError(Exception):
    """COT 데이터 수집·검증 실패"""


# ══════════════════════════════════════════════════
# 수집
# ══════════════════════════════════════════════════

def _request(params: dict) -> list:
    url = ENDPOINT + "?" + urllib.parse.urlencode(params)
    last: Optional[Exception] = None
    for attempt in range(1, RETRY + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last = e
            log.warning("COT 요청 실패 (%d/%d): %s", attempt, RETRY, e)
            if attempt < RETRY:
                time.sleep(BACKOFF_SEC ** attempt)
    raise CotError(f"COT 수집 실패: {last}")


def fetch(
    market: str,
    *,
    start: str = "2000-01-01",
    use_cache: bool = True,
    cache_root: Optional[Path] = None,
    splice_legacy: bool = True,
) -> pd.DataFrame:
    """단일 시장의 주간 포지셔닝을 수집한다.

    splice_legacy=True 이면 LEGACY_NAMES 의 전임 명칭 이력을 앞에 연결한다.
    반환: index=report_date(UTC), columns=[comm_net, noncomm_net, open_interest, ...]
    """
    root = Path(cache_root or CACHE_DIR)
    safe = "".join(c if c.isalnum() else "_" for c in market)[:60]
    path = root / f"{safe}.csv"

    if use_cache and path.exists():
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index, utc=True)
        if not df.empty:
            # 주간 보고이므로 최신 보고일이 MAX_CACHE_AGE_DAYS 를 넘으면
            # 캐시를 신뢰하지 않는다. TTL 이 없으면 고정된 과거 데이터를
            # 영구히 쓰게 된다.
            age = (pd.Timestamp.now(tz="UTC") - df.index[-1]).days
            if age <= MAX_CACHE_AGE_DAYS:
                return df
            log.info("COT 캐시가 %d일 경과 (%s) — 다시 수집합니다",
                     age, df.index[-1].date())

    rows: List[dict] = []
    offset = 0
    while True:
        batch = _request({
            "$select": ",".join(FIELDS),
            "$where": (f"market_and_exchange_names='{market}' "
                       f"AND report_date_as_yyyy_mm_dd > '{start}'"),
            "$order": "report_date_as_yyyy_mm_dd ASC",
            "$limit": PAGE,
            "$offset": offset,
        })
        rows.extend(batch)
        if len(batch) < PAGE:
            break
        offset += PAGE

    if not rows:
        raise CotError(f"COT 데이터 없음: {market}")

    df = pd.DataFrame(rows)
    df["report_date"] = pd.to_datetime(
        df["report_date_as_yyyy_mm_dd"], utc=True, errors="coerce"
    )
    num = ["comm_positions_long_all", "comm_positions_short_all",
           "noncomm_positions_long_all", "noncomm_positions_short_all",
           "open_interest_all"]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # 주의: dict of Series 에 다른 index 를 지정하면 재색인되어 전부 NaN 이 된다.
    # 값만 넘기고 인덱스는 별도로 지정한다.
    out = pd.DataFrame({
        "comm_long": df["comm_positions_long_all"].to_numpy(),
        "comm_short": df["comm_positions_short_all"].to_numpy(),
        "noncomm_long": df["noncomm_positions_long_all"].to_numpy(),
        "noncomm_short": df["noncomm_positions_short_all"].to_numpy(),
        "open_interest": df["open_interest_all"].to_numpy(),
    }, index=pd.DatetimeIndex(df["report_date"], name="report_date")).sort_index()
    out = out[~out.index.duplicated(keep="last")].dropna(how="all")

    out["comm_net"] = out["comm_long"] - out["comm_short"]
    out["noncomm_net"] = out["noncomm_long"] - out["noncomm_short"]

    # ── 전임 명칭 연결 ───────────────────────────
    if splice_legacy and market in LEGACY_NAMES:
        parts = [out]
        for legacy in LEGACY_NAMES[market]:
            try:
                old = fetch(legacy, start=start, use_cache=use_cache,
                            cache_root=cache_root, splice_legacy=False)
            except CotError:
                log.warning("전임 명칭 수집 실패: %s", legacy)
                continue
            parts.append(old)
        merged = pd.concat(parts).sort_index()
        # 겹치는 기간은 후임(현행) 명칭을 우선한다
        merged = merged[~merged.index.duplicated(keep="first")].sort_index()
        out = merged

    if use_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path)
    return out


def fetch_all(
    symbols: Optional[List[str]] = None, **kw
) -> Dict[str, pd.DataFrame]:
    """대응표의 전 시장을 수집한다. 실패 시장은 건너뛰고 기록한다."""
    out: Dict[str, pd.DataFrame] = {}
    for sym in (symbols or list(MARKET_MAP)):
        market = MARKET_MAP.get(sym)
        if market is None:
            log.warning("%s: 대응 CFTC 시장 없음 — 제외", sym)
            continue
        try:
            out[sym] = fetch(market, **kw)
        except CotError as e:
            log.warning("%s (%s): %s", sym, market, e)
    return out


# ══════════════════════════════════════════════════
# 검증
# ══════════════════════════════════════════════════

def validate(df: pd.DataFrame, label: str = "") -> List[str]:
    """주간 보고 데이터의 정합성을 점검한다. 문제 목록을 반환한다."""
    issues: List[str] = []
    if df.empty:
        return [f"{label}: 비어 있음"]
    if df.index.tz is None:
        issues.append(f"{label}: 시간대 정보 없음")
    if not df.index.is_monotonic_increasing:
        issues.append(f"{label}: 인덱스 오름차순 아님")

    gaps = df.index.to_series().diff().dt.days.dropna()
    if not gaps.empty:
        odd = int(((gaps < 6) | (gaps > 10)).sum())
        if odd > len(gaps) * 0.05:
            issues.append(f"{label}: 비정상 보고 간격 {odd}건 (주간 보고 기준 7일)")

    for col in ("comm_long", "comm_short", "noncomm_long", "noncomm_short",
                "open_interest"):
        if (df[col] < 0).any():
            issues.append(f"{label}: {col} 음수 존재")
    over = int((df[["comm_long", "noncomm_long"]].sum(axis=1)
                > df["open_interest"] * 1.01).sum())
    if over:
        issues.append(f"{label}: 롱 포지션 합이 미결제약정 초과 {over}건")
    return issues
