# 학습 정책별 3D 주행

**[47초 나란히 비교](comparison.mp4)** · [17개 주행 전체 영상 · 3분 14초, 챕터 포함](policy-drives.mp4) · [모델을 골라 보는 오프라인 3D 뷰어](drive-atlas.html)

선정한 체크포인트 17개를 AMR-Lite에서 각각 출발부터 종료까지 새로 운전했다. 매 제어 주기마다 해당 모델이 자신의 센서 관측으로 다음 행동을 결정했다. MP4는 1080p·24 fps·무음이다. 뷰어에서는 모델 선택, 시간 이동, 일시정지, 자유 시점 회전·확대가 가능하다.

[![BC와 회피 DAgger의 같은 시각 주행 비교](comparison-preview.png)](comparison.mp4)

비교 영상은 **00:00**에 BC 초기화 PPO의 0스텝 선정본과 10만 스텝 최종본, **00:11**에 명목 동역학 PPO와 혼합 동역학 PPO, **00:25**에 같은 seed의 왕복 BC와 회피 DAgger를 보여 준다. 두 카메라는 같은 모의 시각을 따르며 먼저 끝난 로봇은 그 자리에 멈춘다.

## 고정 장애물: S3

[열 개의 경로를 한 장에 보기 · SVG](s3-paths.svg). 12 × 8 m 시험장, 시작 `(1, 4)`, 목표 `(11, 4)`, 장면 seed `1000`, 도착 반경 `0.25 m`, 실드 OFF. 01–08은 Phase 0·M1의 기본 로봇, 09–10은 Gazebo 규격의 센서·구동 프로파일을 사용하는 Lite 로봇이다.

| 개별 영상 | 학습 seed | 이번 주행 결과 | 모의 시간 |
|---|---:|---|---:|
| [01 · 행동 복제(BC)](clips/01-bc.mp4) | 7 | 접촉 | 10.09초 |
| [02 · DAgger-lite](clips/02-dagger-lite.mp4) | 7 | 접촉 | 3.81초 |
| [03 · 기본 PPO](clips/03-ppo.mp4) | 7 | 시간 초과 · 반복 선회 | 18.00초 |
| [04 · 경로 진척·회전 비용을 반영한 PPO](clips/04-reward-ppo.mp4) | 7 | 시간 초과 · 반복 선회 | 18.00초 |
| [05 · BC 초기화 PPO, 선정본(0스텝)](clips/05-warm-best.mp4) | 7 | 도착 | 8.80초 |
| [06 · 같은 BC 초기화 PPO, 최종본(10만 스텝)](clips/06-warm-final.mp4) | 7 | 접촉 | 3.93초 |
| [07 · Stable PPO, Phase 0 선정본](clips/07-stable-phase0.mp4) | 7 | 도착 | 8.35초 |
| [08 · Stable PPO, M1 다섯 seed 중 선정본](clips/08-stable-m1.mp4) | 59 | 도착 | 8.80초 |
| [09 · 규칙형 제어 + 잔차 PPO](clips/09-residual.mp4) | 17 | 도착 | 7.95초 |
| [10 · 라그랑주 비용 제약 + 잔차 PPO](clips/10-lagrangian.mp4) | 17 | 도착 | 7.95초 |

## 창고: 50 m 정면 접근

[일곱 모델의 최근접 순간 비교 · SVG](warehouse-passes.svg). `train-headon`, 센서 seed `871`, 명목 동역학, 실드 ON, 도착 반경 `0.40 m`, 제한 `120 s`. 모두 같은 창고·목표·이동 장애물과 M4 기본 평가 실행 방식을 썼다. 실드는 모델 명령 뒤에 적용했고, 후기 M6의 경로 유도기는 사용하지 않았다.

| 개별 영상 | 학습 seed | 이번 주행 결과 | 모의 시간 |
|---|---:|---|---:|
| [11 · SB3 PPO, 정적 운송 학습](clips/11-sb3.mp4) | 7 | 시간 초과 | 120.00초 |
| [12 · 커리큘럼 PPO, 실측 범위 프로파일](clips/12-curriculum.mp4) | 19 | 도착 | 34.20초 |
| [13 · 커리큘럼 PPO, 스캔 이력 제거](clips/13-no-history.mp4) | 7 | 도착 | 39.50초 |
| [14 · 커리큘럼 PPO, 학습 중 동역학 변동 제거](clips/14-nominal.mp4) | 31 | 접촉 | 12.10초 |
| [15 · 커리큘럼 PPO, 명목·실측 프로파일 혼합](clips/15-mixed.mp4) | 7 | 도착 | 35.35초 |
| [16 · 왕복 행동 복제, `return-bc-v1`](clips/16-return-bc.mp4) | 7 | 접촉 | 17.29초 |
| [17 · 회피 DAgger, `return-bc-passing-v2`](clips/17-passing-dagger.mp4) | 7 | 도착 | 77.65초 |

## 학습 seed를 고른 기준

이번 데모의 성공·실패가 나오기 전에 선정했다. 시연표의 시간은 한 주행의 모의 시간이며, 아래의 선정 에피소드 수나 성공률과는 별개다.

| 모델 | 선정 근거 |
|---|---|
| Phase 0 | 각 방식의 보존된 실험은 학습 seed `7` 하나였다. [실험 기록](../../experiments/phase0_amr_lite/RESULTS.md)에 따라 BC 초기화는 최고점과 최종 상태를 구분했고, Stable PPO는 51,200스텝 선정본을 사용했다. |
| M1 Stable PPO | 5개 seed의 각 best 체크포인트를 [기존 선정 규칙](../../packages/amr_lite/amr_lite/learning/train_ppo.py)으로 비교했다. `17`과 `59`가 각각 35/40 성공·5/40 접촉·시간 초과 0회였고, 다음 기준인 평균 여유 거리가 `59`에서 0.230 m, `17`에서 0.218 m였다. `59`의 81,920스텝 파일을 [보존된 해시](../../experiments/m2/m1-asset-audit.json)와 대조했다. |
| 잔차 PPO·비용 제약 PPO | E3의 보존된 실행 확인용 모델(512전이)이다. 비용 제약은 당시 선정된 한도 `0.01`을 썼다. 두 구성 모두 seed `7`·`17`이 선정 장면을 각 2/2회 완료해, 이번 시연에서는 평균 시간이 짧은 `17`을 택했다. 본학습의 수렴 성능을 나타내는 영상은 아니다. |
| M3 SB3 PPO | [원래 학습](../../experiments/m3/training-provenance.json)의 커밋 `a2d89e6`, seed `7`, 65,536전이로 재학습했다. 복원된 `weights.npz`의 SHA-256이 원본 `7316f32334512722d1bac7c46a522a074bf861ceaac768889d5b13a872fc7a07`과 일치했다. |
| M4 커리큘럼·제거 실험 | [기존 개발 기록](../../experiments/m4/development-summary.json)에서 세 seed의 동적 무충돌 완료 수를 비교했다. 전체 구성 `19`는 8/12, 이력 제거 `7`은 4/12, 명목 전용 `31`은 7/12로 각 구성 1위였다. 세 체크포인트 모두 [가중치 해시](../../experiments/m4/training.json)를 대조했다. |
| M4 혼합 PPO | [추가 학습분](../../experiments/m6/training.json)을 포함한 5개 seed를 동일한 [M4 기본 개발 조건](../../scripts/m4/evaluate.py)에서 16회씩 다시 실행했다. `7`이 동적 완료 8/12, 전체 완료 12/16, 접촉 0회로 1위였다. |
| 왕복 BC v1·회피 DAgger v2 | v1 단독 순위는 없어서 5개 seed를 [M6 선정 규약](../../experiments/m6/selection-protocol.json)으로 16회씩 새로 평가했다. `7`이 동적 8/12, 정적 4/4 완료로 1위였다. v2는 [기존 공식 선정 80회](../../experiments/m6/return-selection.json)의 1위 `7`을 사용했다. 두 모델은 같은 seed의 부모와 자식이다. |

[결과·후보별 순위·체크포인트 해시·추가 선정 160회](results.json). 오프라인 뷰어의 `study-data`에는 제어 주기별 시각·위치·방향·속도·모델 행동·실드 상태·장애물 위치와 표시용 LiDAR 점 일부가 들어 있다. 초기 모델은 인접 `opticore-amr`의 `amr_lite_spike/artifacts/`, M4는 실험 인계 보관본, v1·v2는 [저장소의 배포 번들](../../experiments/m6/models/)에서 읽었다. 원본 체크포인트는 이 미디어 폴더에 중복 저장하지 않았다.

창고와 차체의 3D 표현은 [기존 창고 시연](../m6-warehouse/)과 같은 규격을 썼다. 창고의 주차 차량은 Gazebo Pickup 모델(Nate Koenig)이다. 별도 측정 작업본에서는 이전 북측 우회의 ROS 2 원본 `.cowork/m5/live-UP3DUPdB/output/study/development/selection-static/bag/bag_0.db3`도 확인했다. 파일 해시는 [당시 보고서](../../experiments/m6/native-passes-126ac73.json)와 일치한다. 위 17개 영상은 이번에 새로 실행한 Lite 주행이다.
