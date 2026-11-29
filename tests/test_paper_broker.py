"""페이퍼 브로커 테스트"""

from datetime import datetime, timedelta, timezone

import pytest

from trading.backtest.costs import CostModel
from trading.execution.paper import PaperBroker
from trading.types import Order, OrderStatus, Side

NOW = datetime(2026, 11, 28, tzinfo=timezone.utc)


def broker(tmp_path, **kw):
    kw.setdefault("prices", {"GLD": 334.0, "USO": 137.0})
    return PaperBroker(10000, cost=CostModel(), state_path=tmp_path / "s.json", **kw)


def order(symbol="GLD", side=Side.LONG, qty=6, otype="market",
          limit=None, stop=326.0, key="k1", **meta):
    return Order(symbol=symbol, side=side, quantity=qty, order_type=otype,
                 limit_price=limit, stop_price=stop, idempotency_key=key,
                 strategy="trend_breakout", created_at=NOW, meta=meta)


# ── 체결 ─────────────────────────────────────────

def test_시장가_즉시체결(tmp_path):
    b = broker(tmp_path)
    o = b.place_order(order())
    assert o.status is OrderStatus.FILLED
    assert o.avg_fill_price == pytest.approx(334.0 * 1.0005)   # 슬리피지
    assert b.positions()["GLD"].quantity == 6


def test_슬리피지는_불리한방향(tmp_path):
    b = broker(tmp_path)
    long_o = b.place_order(order(key="a"))
    short_o = b.place_order(order(symbol="USO", side=Side.SHORT, stop=142.0, key="b"))
    assert long_o.avg_fill_price > 334.0, "매수는 비싸게"
    assert short_o.avg_fill_price < 137.0, "매도는 싸게"


def test_지정가_미도달시_대기(tmp_path):
    b = broker(tmp_path)
    o = b.place_order(order(otype="limit", limit=330.0))   # 현재가 334 > 330
    assert o.status is OrderStatus.SUBMITTED
    assert not b.positions()
    assert len(b.open_orders()) == 1


def test_지정가_도달시_체결(tmp_path):
    b = broker(tmp_path)
    o = b.place_order(order(otype="limit", limit=340.0))
    assert o.status is OrderStatus.FILLED


def test_현재가_없으면_대기(tmp_path):
    b = broker(tmp_path, prices={})
    o = b.place_order(order())
    assert o.status is OrderStatus.SUBMITTED and not b.positions()


def test_현재가_미주입시_조회예외(tmp_path):
    with pytest.raises(KeyError, match="현재가"):
        broker(tmp_path, prices={}).get_price("GLD")


# ── 멱등성 ───────────────────────────────────────

def test_동일멱등키_재제출시_재체결없음(tmp_path):
    b = broker(tmp_path)
    first = b.place_order(order(key="same"))
    second = b.place_order(order(key="same"))
    assert second is first
    assert b.positions()["GLD"].quantity == 6       # 중복 진입 없음


# ── 청산 ─────────────────────────────────────────

def test_손절도달시_청산(tmp_path):
    b = broker(tmp_path)
    b.place_order(order())
    b.set_prices({"GLD": 320.0})
    closed = b.check_stops()
    assert [o.meta["reason"] for o in closed] == ["손절"]
    assert not b.positions()
    assert b.realized_pnl < 0


def test_목표도달시_청산(tmp_path):
    b = broker(tmp_path)
    b.place_order(order(target=350.0))
    b.set_prices({"GLD": 355.0})
    assert [o.meta["reason"] for o in b.check_stops()] == ["목표"]
    assert b.realized_pnl > 0


def test_숏포지션_손절(tmp_path):
    b = broker(tmp_path)
    b.place_order(order(symbol="USO", side=Side.SHORT, stop=142.0))
    b.set_prices({"USO": 145.0})
    assert [o.meta["reason"] for o in b.check_stops()] == ["손절"]


def test_미도달시_유지(tmp_path):
    b = broker(tmp_path)
    b.place_order(order())
    b.set_prices({"GLD": 330.0})
    assert not b.check_stops() and "GLD" in b.positions()


def test_전체청산(tmp_path):
    b = broker(tmp_path)
    b.place_order(order(key="a"))
    b.place_order(order(symbol="USO", side=Side.SHORT, stop=142.0, key="b"))
    assert len(b.close_all()) == 2
    assert not b.positions()


# ── 트레일링 스톱 ────────────────────────────────

def test_트레일링은_유리한방향만(tmp_path):
    b = broker(tmp_path)
    b.place_order(order())
    assert b.update_stop("GLD", 330.0) is True
    assert b.positions()["GLD"].stop_price == 330.0
    assert b.update_stop("GLD", 325.0) is False, "불리한 방향 이동 불가"
    assert b.positions()["GLD"].stop_price == 330.0


def test_숏_트레일링은_하향만(tmp_path):
    b = broker(tmp_path)
    b.place_order(order(symbol="USO", side=Side.SHORT, stop=142.0))
    assert b.update_stop("USO", 140.0) is True
    assert b.update_stop("USO", 145.0) is False


# ── TTL ──────────────────────────────────────────

def test_TTL_초과주문_취소(tmp_path):
    b = broker(tmp_path)
    b.place_order(order(otype="limit", limit=300.0, ttl_minutes=30))
    expired = b.expire_orders(NOW + timedelta(minutes=31))
    assert len(expired) == 1
    assert expired[0].status is OrderStatus.CANCELLED


def test_TTL_이내는_유지(tmp_path):
    b = broker(tmp_path)
    b.place_order(order(otype="limit", limit=300.0, ttl_minutes=30))
    assert not b.expire_orders(NOW + timedelta(minutes=20))


# ── 계좌 ─────────────────────────────────────────

def test_계좌_미실현반영(tmp_path):
    b = broker(tmp_path)
    b.place_order(order())
    base = b.account().equity
    b.set_prices({"GLD": 350.0})
    assert b.account().equity > base


def test_증거금_집계(tmp_path):
    b = broker(tmp_path, margin_rates={"GLD": 0.5})
    b.place_order(order())
    a = b.account()
    assert a.margin_used == pytest.approx(6 * 334.0 * 0.5)
    assert a.margin_buffer_pct < 100


def test_선물승수_반영(tmp_path):
    b = broker(tmp_path, multipliers={"GLD": 10})
    b.place_order(order())
    b.set_prices({"GLD": 344.0})
    # (344 - 334.167) × 6 × 10 ≈ 590
    assert b.account().equity - 10000 > 400


# ── 기간 경계 ────────────────────────────────────

def test_일자변경시_당일손익_초기화(tmp_path):
    b = broker(tmp_path)
    b.roll_period(NOW)
    b.place_order(order())
    b.set_prices({"GLD": 320.0})
    b.check_stops()
    assert b.realized_today < 0
    b.roll_period(NOW + timedelta(days=1))
    assert b.realized_today == 0.0
    assert b.realized_pnl < 0, "누적 실현손익은 유지"


def test_주차변경시_주간손익_초기화(tmp_path):
    b = broker(tmp_path)
    b.roll_period(NOW)
    b.place_order(order())
    b.set_prices({"GLD": 320.0})
    b.check_stops()
    b.roll_period(NOW + timedelta(days=8))
    assert b.realized_week == 0.0


# ── 상태 저장 ────────────────────────────────────

def test_상태_저장_복원(tmp_path):
    b = broker(tmp_path)
    b.place_order(order())
    b.save()
    b2 = PaperBroker(10000, state_path=tmp_path / "s.json",
                     prices={"GLD": 334.0})
    assert "GLD" in b2.positions()
    assert b2.positions()["GLD"].quantity == 6
    assert b2.realized_pnl == pytest.approx(b.realized_pnl)


def test_복원후_멱등키_유지(tmp_path):
    b = broker(tmp_path)
    b.place_order(order(key="dup"))
    b.save()
    b2 = PaperBroker(10000, state_path=tmp_path / "s.json",
                     prices={"GLD": 334.0})
    b2.place_order(order(key="dup", qty=99))
    assert b2.positions()["GLD"].quantity == 6, "재시작 후에도 중복 체결 차단"


def test_손상상태는_초기화(tmp_path):
    (tmp_path / "s.json").write_text("{깨진 json")
    b = PaperBroker(10000, state_path=tmp_path / "s.json")
    assert not b.positions() and b.realized_pnl == 0.0


def test_리셋(tmp_path):
    b = broker(tmp_path)
    b.place_order(order())
    b.reset()
    assert not b.positions() and not (tmp_path / "s.json").exists()
