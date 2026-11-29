# 운영 가이드 (STEP 8~9)

## 1. 페이퍼 거래 실행

```bash
pip install -r requirements.txt
cp .env.example .env            # 값 입력 (실거래 키는 불필요)

python -m config.settings                    # 설정 검증
python -m trading.data.cli                   # 데이터 품질 점검
python -m trading.features.cli --regime-table # 지표·레짐 점검
python -m trading.risk.cli                   # 신호·리스크 드라이런(주문 미전송)

python -m trading.execution.cli --reset      # 페이퍼 상태 초기화
python -m trading.execution.cli --report     # 사이클 1회 + 일간 리포트
python -m trading.execution.cli --status     # 현재 상태 조회
```

## 2. 사이클 처리 순서

```
1. 데이터 수집·품질검증        실패 종목은 제외하고 나머지 진행
2. 헬스체크                  CRITICAL 이면 신규진입 중단
   └ 킬스위치 감지 시          전 포지션 청산
3. 손절·목표 도달 포지션 청산
4. 트레일링 스톱 갱신          유리한 방향으로만 이동
5. TTL 초과 미체결 주문 취소
6. 신호 생성 → 리스크 심사 → 주문 제출
7. 거래일지·리포트 기록
```

실거래와 페이퍼는 **브로커 객체만 다르다.** 실행기는 어느 쪽인지 모른다.

## 3. 헬스체크 항목

| 등급 | 코드 | 조건 | 동작 |
|---|---|---|---|
| CRITICAL | KILL_SWITCH | `KILL_SWITCH` 파일 존재 | 전 포지션 청산 + 진입 차단 |
| CRITICAL | DAILY_LOSS | 당일 -2% 도달 | 신규진입 중단 |
| CRITICAL | WEEKLY_LOSS | 주간 -5% 도달 | 신규진입 중단 |
| CRITICAL | STALE_DATA | 최신 봉 72시간 경과 | 거래 중단 |
| CRITICAL | POSITION_NO_STOP | 손절가 없는 포지션 | 거래 중단 |
| CRITICAL | EQUITY_DEPLETED | 자본 0 이하 | 거래 중단 |
| WARNING | MARGIN_BUFFER | 버퍼 30% 미달 | 기록 후 진행 |
| WARNING | EQUITY_DRAWDOWN | 자본이 기준의 70% 미만 | 기록 후 진행 |
| WARNING | STOP_WRONG_SIDE | 손절가가 비정상 위치 | 기록 후 진행 |
| WARNING | LIVE_MODE | 실거래 모드 실행 | 기록 후 진행 |

## 4. 긴급 정지 (킬스위치)

```bash
touch KILL_SWITCH          # 다음 사이클에서 전 포지션 청산 + 진입 차단
rm KILL_SWITCH             # 해제
```

파일 존재만으로 작동한다. 프로세스를 죽일 필요가 없고, 설정 변경이나
재배포도 필요 없다. 코드 경로상 **가장 먼저** 검사된다.

## 5. 산출물

| 경로 | 내용 |
|---|---|
| `journal/trades.csv` | 진입·청산 내역 누적 |
| `journal/cycles.jsonl` | 사이클 단위 전체 기록(차단 사유 포함) |
| `journal/alerts.log` | CRITICAL 알림 기록 |
| `reports/daily_YYYYMMDD.md` | 일간 리포트 |
| `reports/weekly_YYYYWnn.md` | 주간 리포트 |
| `data/paper_state.json` | 페이퍼 포지션·실현손익 상태 |

알림 채널은 **파일 로그**다. 텔레그램으로 전환하려면
`trading/journal/journal.py` 의 `notify()` 한 메서드만 교체하면 된다
(봇 토큰과 `api.telegram.org` 호스트 허용이 추가로 필요하다).

## 6. 자동 실행 방식 3가지

### (A) GitHub Actions — 설정 불필요, 상태를 저장소에 커밋

`.github/workflows/paper.yml` 이 평일 21:35 UTC(뉴욕 16:35, 정규장 종료 직후)에
실행된다. 러너는 매번 초기화되므로 `data/paper_state.json` 과 `journal/` 을
저장소에 커밋해 상태를 유지한다.

- 장점: 서버 불필요
- 단점: 봇 커밋이 저장소 히스토리에 쌓인다. 분봉 운용에는 부적합하다.
- 커밋이 싫으면 `상태 커밋` 단계를 삭제하고 (B)·(C)를 쓴다.

### (B) 로컬·VPS cron — 권장

```cron
# 평일 21:35 UTC
35 21 * * 1-5 cd /path/to/futures-bot && /usr/bin/python3 -m trading.execution.cli --report >> logs/cron.log 2>&1
# 금요일 주간 리포트
40 21 * * 5   cd /path/to/futures-bot && /usr/bin/python3 -m trading.execution.cli --weekly >> logs/cron.log 2>&1
```

### (C) 상시 프로세스

분봉 운용 시에만 필요하다. 일봉 스윙에서는 cron 이 더 단순하고 안전하다
(프로세스가 죽어도 다음 실행에 상태가 복원된다).

## 7. 페이퍼 운영 점검표 (2주)

| 항목 | 확인 방법 |
|---|---|
| 매 사이클 실행 여부 | `journal/cycles.jsonl` 줄 수 = 영업일 수 |
| 데이터 수집 실패 | 리포트의 `data_errors` 항목 |
| 중복 주문 | `journal/trades.csv` 에 동일 종목·동일 일자 진입 2건 없음 |
| 손절 작동 | 청산 사유에 `손절` 존재, 손실액이 계획 리스크 이내 |
| 트레일링 작동 | 사이클 요약의 `[스톱]` 항목 |
| 한도 작동 | 차단 집계에 한도 사유 등장 시 실제 중단 확인 |
| 킬스위치 | 임의로 `touch KILL_SWITCH` 후 전 포지션 청산 확인 |

백테스트와 페이퍼의 **체결가·손익이 크게 다르면** 비용 가정이나 체결 모델을
재검토한다. 괴리 원인을 모른 채 실거래로 넘어가면 안 된다.
