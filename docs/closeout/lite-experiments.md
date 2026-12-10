# Phase 0부터 M4까지의 실험 기록

Phase 0에서 정면 접근 충돌이 발견됐고 M1의 무작위화 시험에서도 같은 실패가 반복됐다. M2에서는 창고 시뮬레이터의 기존 주행기에서도 정면 접근 4회 모두 접촉을 확인했다. M3에서 학습 정책의 명령으로 단일 로봇을 실제 시뮬레이션 안에서 정지·재출발시켰고, M4에서는 혼합 학습으로 Lite 정면 접근 12회 중 6회를 완주했다. M4의 결정은 학습 seed 7·19·31의 모델을 M5 창고 운용 검증에 넘기는 데까지였다. [M1 시험](../../experiments/m1_reproducibility/RESULTS.md) · [M2 파일럿](../../experiments/m2/local-pilot.json) · [M3 창고 계측](../../experiments/m3/warehouse-verification.json) · [M4 인계 판정](../m4/followup.md)

## Phase 0 · 학습과 주행을 연결한 첫 실험

2026-09-06에 Python 3.11·PyTorch 2.8의 단일 CPU 프로세스에서 실행했다. 로봇은 반지름 0.36 m의 원이고, 270° LiDAR의 72개 거리값 네 프레임과 경로·속도 특성이 296차원 관측을 이룬다. 정책은 20 Hz, 물리 계산은 100 Hz였고 실제 도착 기준은 목표까지 0.25 m, 제한 시간은 18초였다. 정적 S0–S5, 횡단 D0, 정면 D1을 seed 1000·1001로 각각 실행했다. 아래 각 칸은 같은 16개 주행 조건을 **도착 / 충돌 / 시간 초과** 순서로 센 값이다. OFF와 ON은 같은 모델에 공통 보호 기능을 끄거나 켠 결과다. [실행 설정](../../experiments/phase0_amr_lite/artifacts/full/results/config.json) · [에피소드 원자료](../../experiments/phase0_amr_lite/artifacts/full/results/episodes.csv)

| 모델과 학습량 | 보호 OFF | 보호 ON |
|---|---:|---:|
| Lite 규칙 주행기 | 14 / 2 / 0 | 14 / 2 / 0 |
| 행동 모방(BC), 교사 주행 6회·1,041전이, 30 epoch | 12 / 4 / 0 | 12 / 2 / 2 |
| BC + DAgger-lite, 위험 상태 4회 추가 수집 후 2 epoch | 10 / 4 / 2 | 10 / 0 / 6 |
| 처음부터 학습한 PPO, 100,000전이·98회 갱신 | 0 / 2 / 14 | 0 / 2 / 14 |

BC의 검증 행동 평균제곱오차는 2 epoch의 0.0405에서 30 epoch의 0.0220으로 줄었다. DAgger-lite는 0.1895였고 공통 보호를 켰을 때 충돌이 사라졌으나 6회가 시간 초과였다. 두 BC의 재학습량이 달라 이 자료만으로 위험 상태 추가 수집의 효과를 분리할 수 없다. 처음부터 학습한 PPO는 빈 직선에서도 낮은 전진 속도와 한 방향 선회를 반복했다. [학습 조건과 해석](../../experiments/phase0_amr_lite/RESULTS.md) · [모델별 집계](../../experiments/phase0_amr_lite/artifacts/full/results/summary.csv)

| PPO 후속 실험 | 학습·선택 조건 | 결과와 판정 |
|---|---|---|
| 보상 변경 | 경로 진척, 방향·회전·시간 비용과 정적 커리큘럼, 100,000전이 | OFF에서 도착 0/16, 충돌 4/16, 시간 초과 12/16. 선회가 지속됐다. |
| BC로 초기화한 공유 인코더 | BC 동작을 모방한 actor로 시작, critic 예열·BC 제약을 적용해 100,000전이 | 학습 전 간이 주행 3/3 도착, 최종 모델은 간이 주행 3/3 충돌. 저장된 best는 PPO 갱신 **0전이**의 모델이며 OFF에서 14/16 도착했다. |
| Stable PPO | actor와 critic 인코더 분리, 가치 정규화, KL 기준 0.01, critic 먼저 10,000전이, 고정 평가로 모델 선택 | 51,200전이 best는 OFF에서 14/16, 100,000전이 final은 8/16 도착. best의 OFF 실패 2건 모두 D1 충돌. best ON은 D1 충돌 2건과 S4 보호 정지 시간 초과 2건으로 12/16 도착했다. |

소규모 고정 장면에서 실제 PPO 갱신 후 규칙 주행기와 같은 성공 횟수를 얻었다. 무작위화한 경로·센서·장애물에서의 결과는 다음 단계에서 따로 측정했다. 원 결과 커밋은 `6191aa4`, 패키지 분리 전 상태는 `585969a`다. 저장소에는 Stable PPO best 가중치와 학습 로그, 원자료 CSV, 대표 데모가 있다. 중간 모델·최종 Stable PPO 가중치와 원 교사 데이터는 선별 보존 대상에서 빠졌다. [보상 변경](../../experiments/phase0_amr_lite/artifacts/reward_v2/results/summary.csv) · [공유 인코더 best](../../experiments/phase0_amr_lite/artifacts/ppo_best/results/summary.csv) · [Stable PPO 평가](../../experiments/phase0_amr_lite/artifacts/ppo_stable/shield_v2_results/episodes.csv) · [보존 목록](../../experiments/phase0_amr_lite/artifacts/README.md)

## M1 · 무작위화한 동일 조건에서 정책 비교

출발·목표 위치, 초기 방향, 이동 장애물의 위치·속도·시작 지연·반지름을 흔들고 같은 시나리오·seed를 정책 간에 공유했다. 학습 seed는 7·17·29·43·59로 각각 100,000전이였다. 모델 선택은 8개 시나리오 × seed 20000–20004의 40조건, 시험은 8개 × seed 30000–30019의 160조건이었다. 고정 모델 3개와 PPO 5개 seed의 best·final을 보호 OFF/ON으로 각각 시험해 총 4,160회를 얻었다. 같은 시나리오와 seed를 모델 간에 재사용한 짝 비교다. [선정·시험 설정](../../experiments/m1_reproducibility/artifacts/resolved_config.json) · [시험 설정 원본](../../experiments/m1_reproducibility/artifacts/test/config.json)

| 정책 | 보호 모드당 시행 | OFF 도착 / 충돌 / 시간 초과 | ON 도착 / 충돌 / 시간 초과 |
|---|---:|---:|---:|
| 고정 규칙 주행기 | 160 | 138 / 22 / 0 | 140 / 20 / 0 |
| 고정 BC | 160 | 133 / 27 / 0 | 124 / 20 / 16 |
| Phase 0 Stable PPO best | 160 | 110 / 50 / 0 | 116 / 20 / 24 |
| 새 PPO 5-seed best | 800 | 683 / 117 / 0 | 664 / 100 / 36 |
| 새 PPO 5-seed final | 800 | 618 / 182 / 0 | 639 / 100 / 61 |

Phase 0 best의 OFF 도착률은 68.8%로 떨어졌다. 새 PPO best는 85.4%였다. 학습 seed와 시나리오 내 에피소드를 재표집한 2,000회 bootstrap의 95% 구간은 84.0–86.5%였고, 규칙 주행기 대비 짝 차이는 −0.9%p, 95% 구간 −2.0–0.0%p였다. 정적 여섯 장면에서 새 best는 OFF에서 모두 도착했다. D0는 OFF 충돌 17/100, ON 충돌 0/100인 반면, D1은 OFF·ON 모두 100/100 충돌했다. S3에서 ON이 36/100회를 보호 정지 시간 초과로 바꿨다. [전체 집계](../../experiments/m1_reproducibility/artifacts/test/summary.csv) · [짝 차이](../../experiments/m1_reproducibility/artifacts/test/paired_comparisons.csv) · [시나리오별 집계](../../experiments/m1_reproducibility/artifacts/test/summary_by_scenario.csv)

| 학습 seed | 선택한 전이 시점 | best 도착 / 160, OFF | final 도착 / 160, OFF |
|---:|---:|---:|---:|
| 7 | 81,920 | 137 | 106 |
| 17 | 100,000 | 138 | 138 |
| 29 | 92,160 | 136 | 115 |
| 43 | 92,160 | 134 | 121 |
| 59 | 81,920 | 138 | 138 |

원래 실험은 `opticore-amr`에서 수행했다. manifest에 기록된 소스는 `6a102ee`, 이 저장소의 이관 커밋은 `c44806c`다. M2에서 보관 사본을 점검하자 체크포인트 12개 모두 SHA-256이 일치했고, 이름이 같은 교사 데이터 NPZ 6개는 모두 SHA-256이 달랐다. 보존 결과의 열람·모델 식별과 원 데이터로의 동일 재학습은 재현 범위가 다르다. 10월 중 추가한 병렬 PPO, DAgger 반복, 보호 기능, 번들, ROS 어댑터의 당시 검증 수준은 10월 14일 인수 기록에 남아 있다. [학습 seed별 집계](../../experiments/m1_reproducibility/artifacts/test/summary_by_training_seed.csv) · [원 실행 manifest](../../experiments/m1_reproducibility/artifacts/manifest.json) · [M2 해시 대조](../../experiments/m2/m1-asset-audit.json) · [10월 인수 기록](../handover/VERIFICATION_STATUS.md)

### 10월 스파이크에서 확인한 범위

당시 실험 계획 E1–E6에는 교사 행동 모방, 정책 출력 방식, 접촉 비용 제약, 환경 무작위화, 관측 표현, 최종 5-seed 선정이 들어 있었다. 10월 14일 인계 기록에는 평가 파이프라인의 소규모 실행과 선정 장면 85에피소드의 비공식 측정이 있다. 같은 시점에 PPO v2의 100만 전이 이상 본학습과 정규 매개변수 비교는 미실행으로 기록됐다. 이후 17개 모델 시연에 포함된 잔차 PPO·비용 제약 PPO도 512전이 모델이었다. 아래의 M2–M6는 창고 운송 문제로 다시 정의한 계획에 따른 실측이다. [E1–E6의 설정·예산](../EXPERIMENT_PLAYBOOK.md) · [10월 14일 검증 기록](../handover/VERIFICATION_STATUS.md) · [시연 모델의 학습량](../../media/ml-policy-drives/README.md)

## M2 · 창고에서 기준선과 실패 계측 확립

**Lite 비용 측정.** 창고 지도와 `opticore_gazebo` 프로파일에서 규칙 주행기를 단일 워커·보호 OFF로 실행했다. 정적 WH-RANDOM과 동적 WHD-RANDOM 각각 4,096제어 스텝 × 3회, 합계 24,576스텝이었다. 반복 시작 seed는 1000000·1010000·1020000이었다. 초기화 후 reset까지 포함한 합산 처리량은 정적 1,415.3, 동적 1,030.6스텝/초였다. 이 시간은 규칙 주행기 추론과 Lite 환경 전이를 포함하며 PPO 역전파에는 별도의 비용이 든다. [기기·버전·시행별 측정](../../experiments/m2/lite-throughput.json)

**Humble·Fortress 파일럿.** B0는 원본 DWA가 직접 속도를 발행했고 B1은 같은 DWA 출력을 중계기가 전달했다. 첫 시도는 ROS 패키지 누락으로 B0·B1 각각 정적 목표 발행 전 중단됐다. 목표 발행 전 오류를 주행 성공률에 넣지 않았다. 접촉 센서를 보정하고 파라미터 수집을 수정한 뒤, 11월 23일 로컬 Docker에서 개발 임무 4종 × B0/B1 × 반복 seed 0·1을 새 세계로 각각 기동했다. 두 반복에서 실행 순서를 뒤집었다. 28분 44초 동안 유효 결과 16개, 측정 불명 0개였다. 원 로봇 스택은 `e8c9197`, 실행 소스는 `661ebc8`, 원시 증거 목록은 `d64bee2`, M2 완료 판정은 `c871326`이다. [최초 시도](../../experiments/m2/baseline-inventory.json) · [기준선 구조](../m2/baselines.md) · [시행별 결과](../../experiments/m2/local-pilot.json)

| 임무 | B0 결과, seed 0 → 1 | B1 결과, seed 0 → 1 |
|---|---|---|
| 정적 운송 | 시간 초과 → 도착 | 시간 초과 → 도착 |
| 횡단 | 도착 → 시간 초과 | 시간 초과 → 시간 초과 |
| 정면 접근 | 충돌 → 충돌 | 충돌 → 충돌 |
| 일시 차단 | 시간 초과 → 시간 초과 | 시간 초과 → 시간 초과 |
| 합계, 도착 / 충돌 / 시간 초과 | 2 / 2 / 4 | 1 / 2 / 5 |

정면 4회는 모두 14.772–15.504초에 로봇과 이동 장애물의 접촉 쌍을 확인했다. 정적·횡단의 시간 초과 5회에서 제어기는 도착 상태였으나 기록기의 마지막 목표 오차는 0.443–0.468 m로 도착 반경 0.40 m를 벗어났다. 일시 차단 4회는 20.172–20.280초에 장애물을 치운 뒤에도 11.69–23.91 m를 이동했지만 목표에서 7.13–16.04 m 떨어져 종료됐다. 이 결과로 실패를 주행기 상태, 목표 오차, 실제 접촉으로 구분해 기록할 수 있었다. 후속 비교 예산은 4조건 × 조건당 20쌍 = 80쌍·160회로 정했다. 당시 불일치율로 추정한 +5%p 개선 검출력은 약 16%였다. [M2 계측 및 판정](../m2/README.md) · [표본과 비용 산정](../m2/evaluation.md)

## M3 · Lite 학습 모델의 저장·재개와 창고 명령 검증

**Lite 학습.** SB3 2.4.1, Gymnasium 1.0.0, 학습 seed 7·워커 seed 7–10으로 정적 개발 임무를 65,536전이 학습했다. 1,024전이씩 수집했고 CPU 1스레드에서 52.46초, 초당 1,249전이였다. 학습 중 종료한 25회는 시간 초과 24회, 충돌 1회였다. 별도로 1,024전이를 재개해 66,560전이와 Adam 단계 10,240→10,400을 확인했다. 창고에는 원래 65,536전이 actor를 사용했다. 골든 관측 64개에서 SB3와 NumPy의 결정론적 행동 최대 절대차는 1.42×10⁻⁷ 이하였다. 학습 시점 소스는 `a2d89e6`, 학습 진단 기록은 `809edfb`다. [학습·재개 원본](../../experiments/m3/training-provenance.json) · [학습 곡선 및 고정 진단](../../experiments/m3/training-diagnostic.json)

| Lite 개발 진단, 임무별 1회 | seed | 학습 전 종료 → 학습 후 종료 | 최근접 목표 오차, 전 → 후 |
|---|---:|---|---:|
| 정적 | 100 | 시간 초과 → 시간 초과 | 4.493 → 0.871 m |
| 횡단 | 101 | 시간 초과 → 시간 초과 | 4.478 → 0.871 m |
| 정면 | 102 | 충돌 → 시간 초과 | 39.347 → 0.873 m |
| 일시 차단 | 103 | 시간 초과 → 시간 초과 | 14.500 → 14.351 m |

정적·횡단·정면은 경로 끝점에 투영돼 진척 보상 100을 얻고도 로봇 중심이 목표 반경 0.4 m를 벗어났다. Fortress 정적 기록 4개에서 LiDAR 주기 100 ms, 정지 거리잡음 표준편차 0.02972–0.03015 m, 첫 전진 응답 지연 64–128 ms를 측정했다. 프로파일 seed 20261123을 사용해 같은 네 임무를 명목·실측 범위로 각각 한 번씩 비교했다. 실측 범위에서 정적은 종료 직전 충돌로 바뀌었고 정면의 **최종** 목표 오차는 4.81→35.52 m였다. 이 8회는 관측 민감도를 본 개발 진단이다. [센서·동역학 측정 방법](../m3/fortress-parity.md) · [프로파일별 결과](../../experiments/m3/fortress-variation.json)

**Gazebo 단일 로봇.** 정적 진단에서 Dock 1 `(2, 22)`부터 목표 `(6, 22)`까지 이동했다. 직렬 실행의 shadow 모드는 DWA로 7.276초·목표 오차 0.365 m, learned 모드는 학습 명령으로 12.608초·0.389 m에 무접촉 도착했다. 움직이는 최종 명령은 각각 DWA 119/119, 학습 217/217이었다. learned는 속도 상한 0.45 m/s에서 0.150 m 전진 후 명령 차단을 받았고, rosbag에서 0.360초 정지를 확인했다. 차단 해제 후 0.103 m 움직여 복귀 조건을 충족했다. 같은 두 기록에서 관측 381개와 행동 344개가 Humble 재생에서 일치했다. 초기 동시 실행의 25 ms 초과는 learned 100/441, shadow 45/115였고, 직렬·단일 BLAS 스레드 반복에서 0/344였다. 서행과 의도적 정지가 포함된 단일 4 m 진단으로 M3의 명령 전달·정지·복귀를 확인했다. 완료 커밋은 `2116816`이다. [시행·재생 증거](../../experiments/m3/warehouse-verification.json) · [검증 범위와 재현 명령](../m3/README.md)

## M4 · 창고 커리큘럼과 제거 실험

M3에서 목표에 가장 가까울 때도 정적·횡단·정면의 속도가 1.5 m/s였고, 일시 차단 해제 후 남은 2,001제어 주기 모두에서 보호 기능이 개입했다. M4는 남은 경로 길이에 로봇과 경로 투영점 사이 거리를 더해 보상을 수정했다. 경로 변경 때 기준을 다시 잡고 짧은 운송·회전·경로 복귀, 단일 장애물, 복수 장애물·차단 해제 순서로 학습했다. [M3 실패 재분석](../../experiments/m4/m3-failures.json) · [8개 학습 장면](../../experiments/m4/curriculum.json) · [환경 동결 기록](../../experiments/m4/environment-freeze.json)

전체 구성, 최신 스캔을 네 슬롯에 복제한 이력 제거, 명목 프로파일만 학습한 환경 변동 제거를 비교했다. seed 7·19·31 × 구성 3개 × 단계 3개 × 65,536전이 = 총 1,769,472전이였다. 11월 26일 KST, 소스 `2a3df12`에서 로컬 CPU로 실행했다. 단계마다 저장한 27개 체크포인트와 9개 최종 actor가 있다. 학습 중 각 단계에서 종료한 에피소드는 1,526·1,651·510회로, 단계별 도착은 669·862·206회였다. 평가에는 사전에 지정한 마지막 체크포인트를 사용했다. [9회 학습·단계별 종료와 해시](../../experiments/m4/training.json) · [사전 판정 규약](../m4/protocol.md)

기본 평가는 M2 개발 임무 4종 × 센서 seed 100·200 × 명목·실측 프로파일의 16조건이며, 추가 진단은 복수 장애물과 경로 복귀의 8조건이었다. 세 구성의 9개 actor에 전체 구성 3개의 보호 OFF 진단, M3 actor 1개를 더해 기본 208회·추가 104회, 총 312회였다. 모두 train 분할이며 120초 안에 0.4 m 이내에 무접촉으로 도착해야 완료다. 개발 후보 조건은 M3 대비 동적 완료율 +5%p 이상, 전체 접촉률과 정적 시간 초과율 증가 없음, 정적 완료율 감소 없음이었다. [시행별 원자료](../../experiments/m4/development/) · [규약과 동일 짝 집계](../../experiments/m4/development-summary.json)

| 기본 조건 | 전체 도착 / 접촉 / 시간 초과 | 동적 도착 | 정적 도착 | 정적 시간 초과 |
|---|---:|---:|---:|---:|
| M3, seed 7 | 0 / 5 / 11 | 0/12 | 0/4 | 2/4 |
| M4 전체 구성, 세 seed | 12 / 6 / 30 | 8/36 | 4/12 | 8/12 |
| 이력 제거 | 6 / 8 / 34 | 4/36 | 2/12 | 10/12 |
| 환경 변동 제거 | 20 / 16 / 12 | 9/36 | 11/12 | 0/12 |
| 전체 구성, 같은 actor로 보호 OFF | 12 / 22 / 14 | 8/36 | 4/12 | 4/12 |

전체 구성의 동적 완료 8회는 모두 seed 19에서 나왔다. 전체 구성과 이력 제거는 정적 시간 초과가 증가했다. 환경 변동 제거는 정적 11/12회를 완주했지만 접촉률이 M3의 5/16에서 16/48로 올라갔고 정면 9/12회에서 충돌했다. 1차 후보 선정을 보류했다. 이후 원 actor로 전체 구성의 정적 12회와 환경 변동 제거의 정면 12회를 재생했다. 실측 프로파일 정면 접촉 6건 중 4건은 이동 장애물, 2건은 고정 지도였다. seed 7·센서 seed 100의 대표 접촉은 장애물이 광선을 처음 가린 시점 8.30초, 감속 명령 10.20초, 실측 감속 10.35초, 접촉 12.26초였다. 1차 결과는 `280b70f`, 판정은 `f9fcb9b`, 재생은 `f252685`다. [1차 판정과 실패 사례](../m4/README.md) · [재생 24회의 소스와 궤적 계측](../../experiments/m4/followup/replay.json)

## M4 후속 · 명목·실측 동역학을 혼합한 학습과 M5 인계

에피소드마다 명목 또는 실측 범위 프로파일을 확률 0.5씩 뽑았다. 관측 이력, 보상, 보호 기능, seed 7·19·31, 3단계 커리큘럼을 유지했다. 11월 28일 KST 소스 `f252685`에서 로컬 CPU로 3회, 총 589,824전이를 학습했다. 최종 모델마다 골든 관측 32개를 검사해 SB3와 NumPy의 최대 행동 차이는 2.39×10⁻⁷ 이하였다. 새 평가 144회는 3개 actor × 기본·추가 24조건 × 보호 ON/OFF다. 비교에는 기존 에피소드 168개를 재사용했다. [후속 설계와 실행 시각](../m4/followup.md) · [후속 학습·평가 원자료](../../experiments/m4/followup/mixed.json)

| 혼합 학습, 보호 ON | 조건 수 | 도착 | 접촉 | 시간 초과 |
|---|---:|---:|---:|---:|
| 정적 | 12 | 10 | 0 | 2 |
| 횡단 | 12 | 8 | 0 | 4 |
| 정면 | 12 | 6 | 6 | 0 |
| 일시 차단 | 12 | 0 | 3 | 9 |
| **기본 합계** | **48** | **24** | **9** | **15** |
| 추가 진단, 복수 장애물 | 12 | 0 | 4 | 8 |
| 추가 진단, 경로 복귀 | 12 | 4 | 0 | 8 |

동적 무접촉 완료는 14/36으로 M3의 0/12보다 38.9%p 높았다. 전체 접촉률은 18.75%(9/48)로 M3의 31.25%(5/16)보다 낮았고 정적 시간 초과도 2/12로 줄었다. 이전 M4 전체 구성과 비교하면 기본 도착은 12→24회, 접촉은 6→9회였다. 혼합 모델의 보호 OFF에서는 기본 48회 중 18회 도착·30회 접촉이었다. 사전 기준을 충족해 세 seed를 함께 M5에 넘겼다. 실패했던 정면 6회 모두 이동 장애물 접촉이었고 일시 차단 12회에서 복구 후 완료한 경우는 없었다. 후속 결과 커밋은 `4b685f7`, 인계 결정은 `96e8163`이다. [개발 판정과 비교](../../experiments/m4/followup/mixed.json) · [후속 재생 24회](../../experiments/m4/followup/mixed-replay.json)

| 인계한 학습 seed | 동적 도착 / 12 | NumPy 번들 SHA-256 앞 12자리 |
|---:|---:|---|
| 7 | 8 | `f38425b2143d` |
| 19 | 4 | `93316698a120` |
| 31 | 2 | `3e1c49176569` |

저장소 상위의 별도 전달 파일 `OPTICORE_M4_followup_handoff.zip` 목록에는 `m4-followup.bundle`, 각 seed의 최종 SB3 ZIP·단계 1/2 ZIP·단계별 에피소드 로그·설정·요약, NumPy 가중치·골든 입력·번들 설명, 회귀 점검 로그가 있다. 저장소에서 모델별 전체 해시를 확인할 수 있다. M5는 같은 관측 344개를 세 actor에 각각 전달한 1,032회 재생을 거쳐 새 Gazebo 궤적으로 운용 검증을 시작했다. [인계 모델별 해시](../../experiments/m4/followup/mixed.json) · [M5 수신 모델 재생](../../experiments/m5/candidate-replay.json) · [M5 운용 판정](../m5/README.md)

## 종료 후 열람할 수 있는 모델별 주행

12월 7일에는 소스 `248aabe`에서 17개 체크포인트를 골라 모델당 한 번씩 Lite를 새로 주행하고 영상을 만들었다. 첫 10개 영상은 S3·장면 seed 1000·보호 OFF이고, 다음 7개는 창고 정면·센서 seed 871·명목 프로파일·보호 ON이다. 17개 영상의 각 수치는 해당 시연 한 건의 결과다. 시연용 모델 선택을 위해 추가한 개발 평가 160회도 별도로 기록했다. 위 Phase 0–M4의 원래 분모는 각 단계가 고정한 프로토콜을 따른다. [장면별 영상과 오프라인 뷰어](../../media/ml-policy-drives/README.md) · [주행·선정 결과와 가중치 해시](../../media/ml-policy-drives/results.json)

- S3에서 BC로 초기화한 PPO의 0전이 best는 8.80초 도착, 100,000전이 final은 3.93초 접촉이었다. Phase 0 Stable PPO best는 8.35초, M1 seed 59 best는 8.80초에 도착했다. 잔차 PPO와 비용 제약 잔차 PPO의 시연용 체크포인트는 각 512전이의 실행 확인용 모델이었다. [S3 경로 비교](../../media/ml-policy-drives/s3-paths.svg)
- 창고 정면에서 원 가중치 SHA-256을 재현한 M3 seed 7은 120초 시간 초과였다. M4 실측 범위 학습 seed 19는 34.20초 도착, 명목 전용 seed 31은 12.10초 접촉, 혼합 seed 7은 35.35초 도착이었다. 이 기준은 50 m 개발 경로에서 고른 한 장면이다. [창고 최근접 순간 비교](../../media/ml-policy-drives/warehouse-passes.svg)

## 자료 확인과 재현 진입점

원자료의 실행 시각과 Git 이력에 쓰인 계획 날짜가 다를 수 있다. 연혁을 복원할 때는 결과 파일의 실행 시각, 소스 커밋, 구성·모델 해시를 한 단위로 본다. 정리 전 개발 이력은 태그 `archive/dev-before-20261201-squash`에 보존되어 있다. M1 원 에피소드 CSV 및 일부 모델, M2·M3 원 rosbag은 선별 보존한 Git 자료와 별도로 관리됐다. [M1 보존 범위](../../experiments/m1_reproducibility/README.md) · [M2 증거 파일 목록](../../experiments/m2/local-pilot.json) · [M3 원 기록 해시](../../experiments/m3/warehouse-verification.json)

| 재현할 작업 | 실행 위치와 진입점 |
|---|---|
| Phase 0 데이터 수집·단계별 학습·고정 평가 | `packages/amr_lite`에서 `PYTHONPATH=. python -m amr_lite.cli.train`은 smoke 전 과정, `amr_lite.learning.train_bc`와 `amr_lite.learning.train_ppo`의 `--full`은 정규 학습이다. 정책과 평가 경로는 패키지 안내에서 지정한다. [패키지 실행 안내](../../packages/amr_lite/README.md) |
| M1 학습·선정·시험 | 동일 패키지에서 `PYTHONPATH=. python -m amr_lite.cli.m1`. manifest와 일치하는 teacher·BC·legacy 가중치를 준비해야 원 실험 입력을 복원할 수 있다. [M1 실행기](../../packages/amr_lite/amr_lite/cli/m1.py) · [입력 해시](../../experiments/m1_reproducibility/artifacts/manifest.json) |
| M2 처리량·창고 파일럿 | 저장소 루트에서 `PYTHONPATH=packages/amr_lite python scripts/m2/benchmark_lite.py`. 고정 Humble·Fortress 작업공간을 빌드하고 접촉을 보정한 뒤 `experiments/m2/run_mission.py`로 임무·planner·seed·출력 경로를 지정한다. [창고 기동 절차](../m2/baseline-launch.md) · [파일럿 실행기](../../scripts/m2/run_pilot.py) |
| M3 학습·재개·창고 전달 | 저장소 루트에서 `PYTHONPATH=packages/amr_lite python -m amr_lite.cli.train_m3 --steps 65536 --out /tmp/m3-train`. 모델 재개, 명목·실측 프로파일 비교, shadow·learned 주행, 입력 재생 명령은 M3 실행 기록에 있다. [학습 및 창고 재현 순서](../m3/README.md) |
| M4 1차 매트릭스 | 저장소 루트에서 `PYTHONPATH=packages/amr_lite`를 설정하고 `python scripts/m4/train_matrix.py --jobs 3 --out .cowork/m4/runs` 실행. `scripts/m4/evaluate_matrix.sh`가 M3 번들, M4 학습 경로, 새 평가 출력 경로를 순서대로 받는다. [학습·평가 명령](../m4/README.md) |
| M4 후속 학습·평가 | 학습 당시 소스 `f252685`에서 각 seed에 `python -m amr_lite.cli.train_m4 --variant full --seed SEED --mix-profiles --out OUT` 사용. 후속 평가에는 원 M4 결과와 혼합 모델이 모두 필요하다. [소스 고정·평가·재생 절차](../m4/followup.md) |
