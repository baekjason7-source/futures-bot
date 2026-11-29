"""설정 로더 및 리스크 한도 검증 테스트"""

import copy
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config.settings as cs  # noqa: E402
from config.settings import ConfigError  # noqa: E402

BASE = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))


def write(tmp_path, cfg):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return p


def test_기본설정_로드(tmp_path):
    s = cs.load(write(tmp_path, BASE))
    assert s.mode in cs.VALID_MODES
    assert len(s.active_universe) >= 2
    assert {"GLD", "USO"} <= {i.symbol for i in s.active_universe}
    assert [x.name for x in s.active_strategies] == ["trend_breakout"]
    assert s.guard("macro_event") is not None


def test_유니버스_섹터_분산(tmp_path):
    """추세추종은 다수 섹터 분산이 구조적 요건이다."""
    s = cs.load(write(tmp_path, BASE))
    sectors = {i.sector for i in s.active_universe}
    assert len(sectors) >= 4, f"섹터가 {len(sectors)}개뿐: {sectors}"
    assert len(s.active_universe) >= 10


def test_포지션슬롯이_유니버스를_과도하게_제약하지_않음(tmp_path):
    s = cs.load(write(tmp_path, BASE))
    assert s.risk.max_positions_total >= 4


def test_거래당리스크_상한초과시_예외(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["risk"]["risk_per_trade_pct"] = 5.0
    with pytest.raises(ConfigError, match="상한"):
        cs.load(write(tmp_path, cfg))


def test_절대상한_2퍼센트_초과시_예외(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["risk"]["max_risk_per_trade_pct"] = 3.0
    with pytest.raises(ConfigError, match="2.0"):
        cs.load(write(tmp_path, cfg))


def test_손절강제_해제불가(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["risk"]["require_stop_loss"] = False
    with pytest.raises(ConfigError, match="require_stop_loss"):
        cs.load(write(tmp_path, cfg))


def test_일일한도가_주간한도보다_크면_예외(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["risk"]["daily_loss_limit_pct"] = 9.0
    with pytest.raises(ConfigError, match="일일 손실한도"):
        cs.load(write(tmp_path, cfg))


def test_전략_파라미터_5개이상이면_과최적화_차단(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["strategies"]["trend_breakout"]["params"]["extra_param"] = 1
    with pytest.raises(ConfigError, match="과최적화"):
        cs.load(write(tmp_path, cfg))


def test_가중치합_1아니면_예외(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["strategies"]["trend_breakout"]["weight"] = 0.5
    with pytest.raises(ConfigError, match="가중치"):
        cs.load(write(tmp_path, cfg))


def test_활성전략_없으면_예외(tmp_path):
    cfg = copy.deepcopy(BASE)
    for s in cfg["strategies"].values():
        s["enabled"] = False
    with pytest.raises(ConfigError, match="활성화된 전략"):
        cs.load(write(tmp_path, cfg))


def test_활성자산_없으면_예외(tmp_path):
    cfg = copy.deepcopy(BASE)
    for u in cfg["universe"]:
        u["enabled"] = False
    with pytest.raises(ConfigError, match="거래 대상"):
        cs.load(write(tmp_path, cfg))


def test_live모드_승인없이_차단(tmp_path, monkeypatch):
    cfg = copy.deepcopy(BASE)
    cfg["run"]["mode"] = "live"
    monkeypatch.delenv("RUN_MODE", raising=False)
    monkeypatch.delenv("LIVE_TRADING_APPROVED", raising=False)
    with pytest.raises(ConfigError, match="LIVE_TRADING_APPROVED"):
        cs.load(write(tmp_path, cfg))


# ── 가드 · 자산별 가중치 ─────────────────────────

def test_가드_파라미터_4개초과시_예외(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["guards"]["macro_event"]["params"]["extra"] = 1
    with pytest.raises(ConfigError, match="가드"):
        cs.load(write(tmp_path, cfg))


def test_가드_비활성시_None(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["guards"]["macro_event"]["enabled"] = False
    assert cs.load(write(tmp_path, cfg)).guard("macro_event") is None


def test_자산별_가중치_적용(tmp_path):
    """자산별 가중치가 전략 기본값보다 우선한다."""
    cfg = copy.deepcopy(BASE)
    cfg["strategies"]["mean_reversion"].update({"enabled": True, "weight": 0.4})
    cfg["strategies"]["trend_breakout"]["weight"] = 0.6
    first, second = cfg["universe"][0]["symbol"], cfg["universe"][1]["symbol"]
    cfg["universe"][0]["strategy_weights"] = {"trend_breakout": 0.6,
                                              "mean_reversion": 0.4}
    cfg["universe"][1]["strategy_weights"] = {"trend_breakout": 0.8,
                                              "mean_reversion": 0.2}
    s = cs.load(write(tmp_path, cfg))
    assert s.weights_for(first) == {"trend_breakout": 0.6, "mean_reversion": 0.4}
    assert s.weights_for(second) == {"trend_breakout": 0.8, "mean_reversion": 0.2}


def test_비활성전략은_가중치조회에서_제외(tmp_path):
    s = cs.load(write(tmp_path, BASE))
    assert s.weights_for(s.active_universe[0].symbol) == {"trend_breakout": 1.0}


def test_자산별_가중치_없으면_전략기본값(tmp_path):
    cfg = copy.deepcopy(BASE)
    for u in cfg["universe"]:
        u.pop("strategy_weights", None)
    s = cs.load(write(tmp_path, cfg))
    assert s.weights_for("GLD") == {"trend_breakout": 1.0}


def test_자산별_가중치합_1아니면_예외(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["universe"][0]["strategy_weights"] = {"trend_breakout": 0.9}
    cfg["strategies"]["mean_reversion"].update({"enabled": True, "weight": 0.4})
    cfg["strategies"]["trend_breakout"]["weight"] = 0.6
    with pytest.raises(ConfigError, match="가중치 합"):
        cs.load(write(tmp_path, cfg))


def test_알수없는_전략_가중치는_예외(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["universe"][0]["strategy_weights"] = {"없는전략": 1.0}
    with pytest.raises(ConfigError, match="알 수 없는 전략"):
        cs.load(write(tmp_path, cfg))
