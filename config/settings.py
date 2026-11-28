"""
config/settings.py — 설정 로더 및 검증

config.yaml + .env 를 읽어 타입 검증된 설정 객체로 변환한다.
리스크 한도는 로드 시점에 상한 검증을 수행하며, 위반 시 즉시 예외를 발생시킨다.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # dotenv 미설치 환경 허용
    pass

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "config.yaml"

VALID_MODES = {"backtest", "paper", "live"}


class ConfigError(Exception):
    """설정 파일 오류"""


# ══════════════════════════════════════════════════
# 데이터 클래스
# ══════════════════════════════════════════════════

@dataclass(frozen=True)
class Instrument:
    symbol: str
    name: str
    sector: str
    multiplier: float
    tick_size: float
    enabled: bool = True


@dataclass(frozen=True)
class RiskLimits:
    risk_per_trade_pct: float
    max_risk_per_trade_pct: float
    daily_loss_limit_pct: float
    weekly_loss_limit_pct: float
    max_positions_total: int
    max_positions_per_sector: int
    max_correlation: float
    correlation_lookback_days: int
    require_stop_loss: bool
    kill_switch_file: str

    def validate(self) -> None:
        if self.risk_per_trade_pct <= 0:
            raise ConfigError("risk_per_trade_pct 는 0보다 커야 합니다")
        if self.risk_per_trade_pct > self.max_risk_per_trade_pct:
            raise ConfigError(
                f"risk_per_trade_pct({self.risk_per_trade_pct}) 가 "
                f"상한({self.max_risk_per_trade_pct}) 을 초과했습니다"
            )
        if self.max_risk_per_trade_pct > 2.0:
            raise ConfigError("거래당 리스크 상한은 2.0% 를 넘길 수 없습니다")
        if self.daily_loss_limit_pct >= self.weekly_loss_limit_pct:
            raise ConfigError("일일 손실한도는 주간 손실한도보다 작아야 합니다")
        if not 0 < self.max_correlation <= 1:
            raise ConfigError("max_correlation 은 0~1 범위여야 합니다")
        if not self.require_stop_loss:
            raise ConfigError("require_stop_loss 는 비활성화할 수 없습니다")


@dataclass(frozen=True)
class StrategyConfig:
    name: str
    enabled: bool
    weight: float
    params: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if len(self.params) > 4:
            raise ConfigError(
                f"전략 '{self.name}' 파라미터 {len(self.params)}개 — "
                "과최적화 방지를 위해 4개 이하로 제한합니다"
            )


@dataclass(frozen=True)
class PassCriteria:
    min_profit_factor: float
    max_drawdown_pct: float
    min_oos_ratio: float


@dataclass
class Settings:
    mode: str
    timeframe: str
    schedule_cron: str
    equity: float
    base_currency: str
    margin_buffer_pct: float
    universe: List[Instrument]
    risk: RiskLimits
    strategies: Dict[str, StrategyConfig]
    sentiment: Dict[str, Any]
    execution: Dict[str, Any]
    backtest: Dict[str, Any]
    pass_criteria: PassCriteria
    reporting: Dict[str, Any]
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    # ── 조회 헬퍼 ────────────────────────────────
    @property
    def active_universe(self) -> List[Instrument]:
        return [i for i in self.universe if i.enabled]

    @property
    def active_strategies(self) -> List[StrategyConfig]:
        return [s for s in self.strategies.values() if s.enabled]

    @property
    def is_live(self) -> bool:
        return self.mode == "live"

    def instrument(self, symbol: str) -> Instrument:
        for i in self.universe:
            if i.symbol == symbol:
                return i
        raise ConfigError(f"universe 에 없는 심볼: {symbol}")

    def secret(self, key: str, required: bool = False) -> Optional[str]:
        """환경변수 조회. 값은 로그에 남기지 않는다."""
        val = os.getenv(key)
        if required and not val:
            raise ConfigError(f"환경변수 {key} 가 설정되지 않았습니다")
        return val


# ══════════════════════════════════════════════════
# 로더
# ══════════════════════════════════════════════════

def load(path: Path | str = DEFAULT_CONFIG) -> Settings:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"설정 파일을 찾을 수 없습니다: {path}")

    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    run = cfg.get("run", {})
    mode = (os.getenv("RUN_MODE") or run.get("mode", "paper")).lower()
    if mode not in VALID_MODES:
        raise ConfigError(f"run.mode 는 {VALID_MODES} 중 하나여야 합니다 (현재: {mode})")

    account = cfg.get("account", {})
    equity = float(os.getenv("ACCOUNT_EQUITY") or account.get("equity", 0))
    if equity <= 0:
        raise ConfigError("account.equity 가 0 이하입니다")

    universe = [
        Instrument(
            symbol=str(u["symbol"]),
            name=str(u.get("name", u["symbol"])),
            sector=str(u.get("sector", "UNKNOWN")),
            multiplier=float(u.get("multiplier", 1)),
            tick_size=float(u.get("tick_size", 0.01)),
            enabled=bool(u.get("enabled", True)),
        )
        for u in cfg.get("universe", [])
    ]
    if not any(i.enabled for i in universe):
        raise ConfigError("활성화된 거래 대상이 없습니다 (universe 전체 enabled: false)")

    risk = RiskLimits(**cfg["risk"])
    risk.validate()

    strategies: Dict[str, StrategyConfig] = {}
    for name, s in (cfg.get("strategies") or {}).items():
        sc = StrategyConfig(
            name=name,
            enabled=bool(s.get("enabled", False)),
            weight=float(s.get("weight", 0)),
            params=dict(s.get("params") or {}),
        )
        sc.validate()
        strategies[name] = sc

    enabled = [s for s in strategies.values() if s.enabled]
    if not enabled:
        raise ConfigError("활성화된 전략이 없습니다")
    total_w = sum(s.weight for s in enabled)
    if abs(total_w - 1.0) > 0.01:
        raise ConfigError(f"활성 전략 가중치 합이 1.0 이 아닙니다 (현재: {total_w:.2f})")

    bt = cfg.get("backtest", {})
    pc = PassCriteria(**bt.get("pass_criteria", {}))

    settings = Settings(
        mode=mode,
        timeframe=str(run.get("timeframe", "1d")),
        schedule_cron=str(run.get("schedule_cron", "")),
        equity=equity,
        base_currency=str(account.get("base_currency", "USD")),
        margin_buffer_pct=float(account.get("margin_buffer_pct", 30)),
        universe=universe,
        risk=risk,
        strategies=strategies,
        sentiment=dict(cfg.get("sentiment_filter") or {}),
        execution=dict(cfg.get("execution") or {}),
        backtest={k: v for k, v in bt.items() if k != "pass_criteria"},
        pass_criteria=pc,
        reporting=dict(cfg.get("reporting") or {}),
        raw=cfg,
    )

    # live 모드 추가 관문 — STEP 10 승인 전 차단
    if settings.is_live and os.getenv("LIVE_TRADING_APPROVED") != "YES":
        raise ConfigError(
            "live 모드는 LIVE_TRADING_APPROVED=YES 환경변수 없이 실행할 수 없습니다. "
            "백테스트·페이퍼 검증을 먼저 완료하십시오."
        )

    return settings


if __name__ == "__main__":
    s = load()
    print(f"모드        : {s.mode}")
    print(f"타임프레임  : {s.timeframe}")
    print(f"기준자본    : {s.equity:,.0f} {s.base_currency}")
    print(f"거래대상    : {', '.join(i.symbol for i in s.active_universe)}")
    print(f"활성전략    : {', '.join(x.name for x in s.active_strategies)}")
    print(f"거래당리스크: {s.risk.risk_per_trade_pct}%")
