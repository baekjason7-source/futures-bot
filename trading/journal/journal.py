"""
trading/journal/journal.py — 거래일지 및 리포트

알림 채널은 파일 로그다(사용자 결정). 텔레그램 전환이 필요하면
`notify()` 구현만 교체하면 되도록 분리해 두었다.

산출물
  journal/trades.csv        체결·청산 내역 누적
  journal/cycles.jsonl      사이클 단위 전체 기록(차단 사유 포함)
  reports/daily_*.md        일간 리포트
  reports/weekly_*.md       주간 리포트
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

log = logging.getLogger(__name__)

JOURNAL_DIR = Path("journal")
REPORT_DIR = Path("reports")

TRADE_FIELDS = [
    "timestamp", "event", "symbol", "side", "quantity", "price",
    "stop", "target", "strategy", "pnl", "commission", "reason",
    "risk_pct", "notional",
]


class Journal:
    def __init__(
        self,
        journal_dir: Path | str = JOURNAL_DIR,
        report_dir: Path | str = REPORT_DIR,
    ) -> None:
        self.journal_dir = Path(journal_dir)
        self.report_dir = Path(report_dir)
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.trades_path = self.journal_dir / "trades.csv"
        self.cycles_path = self.journal_dir / "cycles.jsonl"

    # ══════════════════════════════════════════════
    # 기록
    # ══════════════════════════════════════════════
    def record_trade(self, **row) -> None:
        row.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        new = not self.trades_path.exists()
        with self.trades_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=TRADE_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)

    def record_cycle(self, payload: Mapping[str, Any]) -> None:
        data = dict(payload)
        data.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        with self.cycles_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False, default=str) + "\n")

    def read_cycles(self, since: Optional[datetime] = None) -> List[dict]:
        if not self.cycles_path.exists():
            return []
        out = []
        for line in self.cycles_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if since is not None:
                try:
                    ts = datetime.fromisoformat(d["timestamp"])
                except Exception:
                    continue
                if ts < since:
                    continue
            out.append(d)
        return out

    def read_trades(self) -> List[dict]:
        if not self.trades_path.exists():
            return []
        with self.trades_path.open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    # ══════════════════════════════════════════════
    # 알림 (파일 로그)
    # ══════════════════════════════════════════════
    def notify(self, title: str, body: str) -> Path:
        """알림을 파일로 남긴다. 텔레그램 전환 시 이 메서드만 교체한다."""
        path = self.journal_dir / "alerts.log"
        stamp = datetime.now(timezone.utc).isoformat()
        with path.open("a", encoding="utf-8") as f:
            f.write(f"[{stamp}] {title}\n{body}\n{'-' * 60}\n")
        log.info("알림 기록: %s", title)
        return path

    # ══════════════════════════════════════════════
    # 리포트
    # ══════════════════════════════════════════════
    def daily_report(
        self, account, cycles: Optional[Iterable[dict]] = None,
        *, now: Optional[datetime] = None,
    ) -> Path:
        now = now or datetime.now(timezone.utc)
        since = now - timedelta(days=1)
        cycles = list(cycles) if cycles is not None else self.read_cycles(since)
        body = self._render("일간", account, cycles, now)
        path = self.report_dir / f"daily_{now:%Y%m%d}.md"
        path.write_text(body, encoding="utf-8")
        return path

    def weekly_report(
        self, account, cycles: Optional[Iterable[dict]] = None,
        *, now: Optional[datetime] = None,
    ) -> Path:
        now = now or datetime.now(timezone.utc)
        since = now - timedelta(days=7)
        cycles = list(cycles) if cycles is not None else self.read_cycles(since)
        body = self._render("주간", account, cycles, now)
        iso = now.isocalendar()
        path = self.report_dir / f"weekly_{iso.year}W{iso.week:02d}.md"
        path.write_text(body, encoding="utf-8")
        return path

    # ── 렌더링 ───────────────────────────────────
    def _render(self, kind: str, account, cycles: List[dict],
                now: datetime) -> str:
        placed = sum(len(c.get("orders", [])) for c in cycles)
        closed = sum(len(c.get("closed", [])) for c in cycles)
        blocked: Dict[str, int] = {}
        for c in cycles:
            for reason, n in (c.get("blocked") or {}).items():
                blocked[reason] = blocked.get(reason, 0) + n
        issues: Dict[str, int] = {}
        for c in cycles:
            for code in (c.get("health") or []):
                issues[code] = issues.get(code, 0) + 1

        lines = [
            f"# {kind} 리포트 ({now:%Y-%m-%d %H:%M} UTC)", "",
            "## 계좌 현황", "",
            "| 항목 | 값 |", "|---|---|",
            f"| 자본 | {account.equity:,.2f} |",
            f"| 현금 | {account.cash:,.2f} |",
            f"| 증거금 사용 | {account.margin_used:,.2f} |",
            f"| 증거금 버퍼 | {account.margin_buffer_pct:.1f}% |",
            f"| 당일 실현손익 | {account.realized_pnl_today:+,.2f} "
            f"({account.pnl_pct_today():+.2f}%) |",
            f"| 주간 실현손익 | {account.realized_pnl_week:+,.2f} "
            f"({account.pnl_pct_week():+.2f}%) |",
            f"| 보유 포지션 | {len(account.positions)}건 |", "",
        ]

        if account.positions:
            lines += ["## 보유 포지션", "",
                      "| 종목 | 방향 | 수량 | 평균가 | 손절 | 목표 | 전략 |",
                      "|---|---|---|---|---|---|---|"]
            for s, p in account.positions.items():
                lines.append(
                    f"| {s} | {p.side.value} | {p.quantity:g} | {p.avg_price:,.2f} | "
                    f"{'—' if p.stop_price is None else f'{p.stop_price:,.2f}'} | "
                    f"{'—' if p.target_price is None else f'{p.target_price:,.2f}'} | "
                    f"{p.strategy} |"
                )
            lines.append("")

        lines += [f"## 활동 요약 ({len(cycles)} 사이클)", "",
                  "| 항목 | 건수 |", "|---|---|",
                  f"| 주문 제출 | {placed} |",
                  f"| 포지션 청산 | {closed} |", ""]

        if blocked:
            lines += ["## 차단된 신호", "",
                      "차단 사유를 보지 못하면 전략이 멈춘 원인을 알 수 없다.", "",
                      "| 사유 | 건수 |", "|---|---|"]
            for k, v in sorted(blocked.items(), key=lambda x: -x[1]):
                lines.append(f"| {k} | {v} |")
            lines.append("")

        if issues:
            lines += ["## 헬스체크 이상", "", "| 코드 | 발생 |", "|---|---|"]
            for k, v in sorted(issues.items(), key=lambda x: -x[1]):
                lines.append(f"| {k} | {v} |")
            lines.append("")

        if not cycles:
            lines += ["> 해당 기간에 기록된 사이클이 없습니다.", ""]
        return "\n".join(lines)
