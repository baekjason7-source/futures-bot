# futures-bot

금·원유 등 상품 선물 규칙 기반 자동매매 시스템.

> **검증 단계입니다. 실거래에 사용하지 마십시오.**
> 선물·레버리지 상품은 원금을 초과하는 손실이 발생할 수 있습니다.
> 본 저장소는 백테스트·페이퍼 검증을 목적으로 하며, 수익을 보장하지 않습니다.

## 설계 목표

고승률이 아니라 **기대값 > 0 + 최대낙폭 통제**. 자본보존 > 기대값 > 거래빈도 순.

## 구조

| 디렉터리 | 역할 |
|---|---|
| `trading/data` | 시세 수집·정규화·품질검증 |
| `trading/features` | 지표 계산 (ATR, ADX, RSI, 볼린저, 변동성 레짐) |
| `trading/signals` | 전략별 신호 생성 (전략 1개 = 파일 1개) |
| `trading/risk` | 포지션 사이징, 손실한도, 상관관계 제한, 킬스위치 |
| `trading/execution` | 브로커 어댑터 (paper / ibkr) |
| `trading/backtest` | 이벤트 드리븐 백테스터 + 성과지표 |
| `trading/journal` | 거래일지, 일간·주간 리포트 |
| `trading/monitor` | 헬스체크, 이상징후 알림 |

상세 설계: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
백테스트 판정: [`docs/BACKTEST_ANALYSIS.md`](docs/BACKTEST_ANALYSIS.md)
연구 종합: [`docs/RESEARCH_SYNTHESIS.md`](docs/RESEARCH_SYNTHESIS.md)
운영 가이드: [`docs/OPERATIONS.md`](docs/OPERATIONS.md)
실거래 체크리스트: [`docs/LIVE_CHECKLIST.md`](docs/LIVE_CHECKLIST.md)
구축 프롬프트: [`docs/TRADING_SYSTEM_PROMPT.md`](docs/TRADING_SYSTEM_PROMPT.md)

## 시작하기

```bash
pip install -r requirements.txt
cp .env.example .env          # 값 입력
python -m config.settings     # 설정 검증
pytest -q                     # 테스트

python -m trading.data.cli            # 데이터 품질 점검
python -m trading.risk.cli            # 신호·리스크 드라이런(주문 미전송)
python -m trading.backtest.cli        # 백테스트 + 검증 + 판정
python -m trading.execution.cli --report   # 페이퍼 사이클 1회
```

긴급 정지: `touch KILL_SWITCH` (다음 사이클에서 전 포지션 청산)

## 실거래 차단 구조

실거래 모드는 아래 **두 조건 모두** 충족 시에만 기동합니다.

1. `config/config.yaml` → `run.mode: live`
2. 환경변수 `LIVE_TRADING_APPROVED=YES`

하나라도 없으면 설정 로드 단계에서 예외가 발생합니다.

## 현재 판정

| 구성 | 거래 | PF | 거래당 기대R | t값 | 판정 |
|---|---|---|---|---|---|
| 2자산 (GLD·USO) | 231 | 1.62 | +0.200 | 2.28 | 통과 (거짓 양성) |
| **20자산 6섹터** | **1,250** | **1.05** | **+0.027** | **0.80** | **탈락** |

표본을 5.4배로 늘린 20자산 측정에서 **거래당 기대값이 0과 구별되지 않는다**
(t=0.80). 2자산의 통과는 표본 부족과 파라미터 선택 효과가 겹친 거짓 양성이었다.

**실거래 자금 투입 비권고.**

### 연구 종합 — 검정 6개 전부 음성, 그리고 그 이유

| 연구 | 가설 | 결과 | 탐지 하한 | 실측 효과 |
|---|---|---|---|---|
| 돌파 전략 | 추세추종·평균회귀 | 탈락 | 0.067R | +0.027R |
| CFTC 포지셔닝 | 상업세력 정보우위 / 투기 쏠림 역방향 | 탈락 | 0.086σ | -0.058σ / -0.045σ |
| 주식 횡단면 | 모멘텀 / 저변동성 | 탈락 | 연 10~11% | 연 -4.4% / -2.6% |

**모든 경우 실측 효과가 탐지 하한보다 작았다.** 연 3% 의 우위를 통계적으로
확인하려면 156년의 데이터가 필요하다. 즉 "우위가 없다"가 아니라
**"있어도 이 데이터로는 구별할 수 없다"** 가 정확하다.

그러나 실무적 결론은 더 단호하다 — 통계적으로 확인할 수 없는 우위는
운용 중에 '망가졌는지' 판정할 방법도 없다.

바꿔야 할 것은 파라미터가 아니라 **폭(breadth)** 이다.
상세: [`docs/RESEARCH_SYNTHESIS.md`](docs/RESEARCH_SYNTHESIS.md)

## 진행 현황

- [x] STEP 1 — 아키텍처 설계 + 스켈레톤 + config 스키마
- [x] STEP 2 — 데이터 레이어 (수집·정규화·품질검증 11종)
- [x] STEP 3 — 지표 레이어 (지표 11종 + 변동성 레짐, 룩어헤드 검증)
- [x] STEP 4 — 전략 S1·S2 + 이벤트 가드 + 신호 결합기
- [x] STEP 5 — 리스크 엔진 (사이징·한도 8종·상관·킬스위치)
- [x] STEP 6 — 백테스터 (이벤트 드리븐 + 검증 3종)
- [x] STEP 7 — 백테스트 판정 ([분석서](docs/BACKTEST_ANALYSIS.md))
- [x] STEP 8 — PaperBroker + 거래 사이클 실행기
- [x] STEP 9 — 헬스체크·거래일지·리포트 (파일 로그)
- [x] STEP 10 — 실거래 전환 체크리스트 ([문서](docs/LIVE_CHECKLIST.md)) — **전환 비권고**
- [x] STEP 11 — 유니버스 20개 확대 및 재판정 — **탈락 (우위 없음)**
