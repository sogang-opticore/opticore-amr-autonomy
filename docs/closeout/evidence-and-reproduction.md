# 종료 자료의 위치와 보존 범위

프로젝트를 인수할 때는 [종료 결정](README.md)에서 B1 유지 사유를, [재현 가이드](reproduction.md)에서 공개 모델의 기준 행동과 독립 평가의 통계·정면 교행 수를 확인할 수 있다. 이 문서는 보고서에서 시행 원장, 원장에 대응하는 소스 버전과 센서 원자료로 찾아가는 길을 정리한다.

## 디렉터리별 자료

| 영역 | 찾을 수 있는 자료 |
| --- | --- |
| [프로젝트 문서](../) | [시스템 구조](system.md), [마일스톤 경과](milestones.md), [서브시스템별 코드 안내](../internals/README.md). [10월 인계 문서](../handover/README.md)와 [검증 현황](../handover/VERIFICATION_STATUS.md)의 기준점은 `4e83d29`다. 그 이후의 측정까지 포함한 기록은 [Phase 0–M4](lite-experiments.md)와 [M5–M6](warehouse-experiments.md)에 있다. |
| [실행 패키지](../../packages/amr_lite/) · [창고 통합](../../integrations/ros2/) | AMR-Lite의 지도·센서·학습 환경·NumPy 추론기, ROS 2 주행 노드와 명령 중재기, [Fortress 물리 접촉 계측 플러그인](../../integrations/ros2/amr_m2_contact_monitor/). 외부 창고의 월드와 로봇 원본 버전은 [창고 명세](../m2/warehouse.md)에 있다. |
| [Phase 0](../../experiments/phase0_amr_lite/artifacts/README.md) · [M1](../../experiments/m1_reproducibility/artifacts/README.md) | Phase 0는 대표 실험 결과와 Stable PPO 선정 체크포인트를 보존한다. M1은 설정·해시 목록·짝 비교 및 조건별 집계를 보존한다. 4,160개 개별 에피소드 행, M1 체크포인트와 teacher 데이터셋은 별도 자산이다. 당시 체크포인트·데이터셋의 일치 여부는 [M1 자산 감사](../../experiments/m2/m1-asset-audit.json)에서 파일별로 확인한다. |
| [M2](../../experiments/m2/) · [M3](../../experiments/m3/) | 임무 명세, B0·B1 파일럿과 일부 초기 시도, Fortress 차체 동작·변동 계측, 학습 이력 및 창고 검증. [M2 도구](../../scripts/m2/)와 [M3 도구](../../scripts/m3/)가 계측·집계 절차를 담고 있다. |
| [M4](../../experiments/m4/) | [조건·시드별 개발 평가](../../experiments/m4/development/)와 [혼합 학습·실패 재생](../../experiments/m4/followup/). [학습·채점 도구](../../scripts/m4/)와 [후속 보고서](../m4/followup.md)를 함께 본다. 학습 체크포인트의 별도 인계본은 아래 ZIP 항목에 있다. |
| [M5](../../experiments/m5/) | [17개 창고 운용 조건](../../experiments/m5/return-warehouse.json), [fleet 관리자 재생](../../experiments/m5/fleet-manager-replay.json), [후보 목록](../../experiments/m5/candidates/), [실행·훈련 도구](../../scripts/m5/). [운용 보고서](../m5/README.md)에 중단·재시도·유효 시행의 구분이 있다. |
| [M6](../../experiments/m6/) | [두 모델 계열과 다섯 seed](../../experiments/m6/models/), [후보 선정](../../experiments/m6/return-selection.json), 차수별 규약, 개발 진단, 독립 평가 시행 원장 및 [재생·재채점 도구](../../scripts/m6/). 각 독립 연구의 표본과 판정은 아래 발행본으로 추적한다. |
| [창고 시연](../../media/m6-warehouse/README.md) | `d557617`에서 추가한 50초 영상과 오프라인 3D 뷰어다. 도크 우회 두 궤적은 당시 Gazebo 경로 그림과 단면 계측으로 복원했다. 정면 교행과 차단물 제거 후 재출발 장면은 seed 7의 AMR-Lite 재실행이다. |
| [모델별 주행](../../media/ml-policy-drives/README.md) | `d73b3ae`에서 추가한 체크포인트 17개의 Lite 주행이다. 오프라인 뷰어, 전체·비교 영상, 개별 클립과 [시연 결과 및 선정 이력](../../media/ml-policy-drives/results.json)을 담았다. 고정 장면에서 각 모델의 행동을 비교하는 자료다. 창고 독립 평가의 모집단·분모는 해당 평가 원장에 있다. |

## 발행 커밋과 수집 태그

수집 시점에는 결과가 아직 없다. 원자료를 읽는 코드는 수집 태그에서, 집계와 채택 판단은 발행 커밋에서 확인한다. 이력과 태그를 포함한 작업본에서 아래 명령으로 두 시점을 각각 열람할 수 있다.

```sh
git show 98b85a6:experiments/m6/worldchecked-results/README.md
git rev-parse 'evidence/m6-worldchecked-acquisition-20261205^{commit}'
git show cc772cd:experiments/m6/seventh/qualification-closure.json
```

| M6 발행 기록 | 커밋 | 근거 |
| --- | --- | --- |
| 1차 독립 · 2차 확인 · 3차 반복 | `daa1e3d` · `d359d97` · `22c8b78` | [1차 검산 기록](../../experiments/m6/independent/verification.json) · [2차 결과](../../experiments/m6/confirmation-results/README.md) · [3차 결과](../../experiments/m6/replication-results/README.md) |
| 4차 기술 중단 | `7bc733e` | [중단 기록](../../experiments/m6/multiroute-technical-stop/receipt.json) · [보존한 원자료 해시](../../experiments/m6/multiroute-technical-stop/raw-sha256.json) |
| 5차 독립 | `98b85a6` | [8개 출발점 사전검사](../../experiments/m6/worldchecked-results/preflight/report.json) · [판정·검산 기록](../../experiments/m6/worldchecked-results/verification.json) |
| 6차·7차 개발 자격 종료 | `4241c1f` · `cc772cd` | [6차](../../experiments/m6/sixth/qualification-closure.json) · [7차](../../experiments/m6/seventh/qualification-closure.json). 각 기록의 `development.six`와 `development.nine`이 두 개발 배치 파일과 해시를 가리킨다. 두 차수에서 독립 자료 디렉터리 생성은 `false`, 목표 발행과 주 비교 쌍 수는 0이다. |

아래 SHA는 태그가 가리키는 **커밋**의 앞자리다. 얕은 복제본에서는 표에 있는 과거 커밋이 빠질 수 있다.

| 태그 | 커밋 | 보존한 버전 |
| --- | --- | --- |
| `archive/dev-before-20261201-squash` | `c7f4fb8` | 11월 말~12월 초 이력을 합치기 전의 개발 소스 |
| `evidence/m6-terminal-capture-20261202` | `7db4672` | 도착 자세에 관한 개발 측정 |
| `evidence/m6-replication-acquisition-20261203` | `d321e35` | 3차 수집 |
| `evidence/m6-multiroute-acquisition-20261205` | `fe48bc5` | 4차 수집 |
| `evidence/m6-worldchecked-acquisition-20261205` | `e2f8ff8` | 5차 출발점 검증과 수집 |
| `evidence/m6-worldchecked-posthoc-20261207` | `5113eb3` | 5차 정면 피격 사후 진단 당시의 제어기와 판독기 |
| `evidence/m6-sixth-replay-format-20261207` | `6f50717` | 6차 등록에서 지정한 재생 자료 인코더 |
| `evidence/m6-seventh-replay-format-20261207` | `3b07443` | 7차 등록에서 지정한 저장 어댑터 |

## 측정 작업본에만 있는 자료

**M4 후속 인계 ZIP.** 측정 작업본에서 저장소 상위에 둔 `OPTICORE_M4_followup_handoff.zip`은 7,400,997바이트, SHA-256 `62ae396a290cb679b3a94a0ac162fbd9746ba3fe5604a52b7704feeca47c4ee6`다. 42개 파일 항목에 README, Git bundle, 회귀 로그와 seed 7·19·31별 학습 로그·단계 체크포인트·최종 모델·NumPy 번들이 있다. Git bundle의 선행 커밋은 `f9fcb9b`, 포함한 dev 끝은 `96e8163`이다. ZIP을 별도로 보관한 경우 저장소 루트에서 다음과 같이 압축을 풀지 않고 검사한다. [M4 후속 실험](../m4/followup.md)

```sh
shasum -a 256 ../OPTICORE_M4_followup_handoff.zip
unzip -tq ../OPTICORE_M4_followup_handoff.zip
unzip -p ../OPTICORE_M4_followup_handoff.zip README.md
```

**로컬 측정 디렉터리.** `.cowork/m4-mixed/runs/`는 M4 학습 파일, `.cowork/m5/live-*/`는 창고 개발·수집 세션과 그때의 환경·교정 로그다. `.cowork/m6/` 하위의 `gazebo`, `confirmation`, `replication`, `multiroute`, `worldchecked`에 차수별 수집물이 있다. 4차는 기술 중단, 6·7차의 `*-tools/`는 개발·준비 자료에 해당한다. 이 경로들은 Git에서 제외된다. [저장소 제외 목록](../../.gitignore)

**원장 한 행에서 bag까지.** 예를 들어 5차 [주 비교 원장](../../experiments/m6/worldchecked-results/primary/results.json)의 슬롯 014는 `worldchecked-head_on-2`의 B1, 반복 22다. 원장의 `directory`를 `.cowork/m6/worldchecked/primary/` 아래에서 찾으면 `run.json`, 이벤트, 장애물 궤적, ROS bag과 실제 노드 설정이 있다. 종료 정리 때 이 시행의 `run.json`, bag 메타데이터와 `bag_0.db3` 해시를 원장과 대조했다. 아래 두 파일의 SHA-256은 각각 `a0029d0a29df2993e5b127e588a73c75a7aba802d8c10865d36cc75db982a44d`와 `a6386113663e062284505f55687f7b5523506a0852c5f4dadca552617802ea2d`다. 전체 1,040개 주 시행과 B0 80회의 당시 검산 범위는 [발행 검산 기록](../../experiments/m6/worldchecked-results/verification.json)의 단계별 `counts`에서 확인한다.

```sh
trial=.cowork/m6/worldchecked/primary/014-worldchecked-head_on-2-b1-22-attempt-0
shasum -a 256 "$trial/run.json" "$trial/bag/bag_0.db3"
```

**기존 물리 계측 재판독.** 5차 수집 태그에서 [교행 판독기](../../scripts/m6/verify_headon_passage.py)에 원자료의 `primary/results.json` 또는 `reference/results.json`을 `--index`로, [등록 임무](../../experiments/m6/worldchecked/missions.json)를 `--manifest`로, 새 파일을 `--out`으로 준다. 정면 2 후보 55회의 [사후 진단](../../experiments/m6/worldchecked-headon-diagnosis.json)은 별도 사후 진단 태그와 NumPy·rosbags 0.10.11·AMR-Lite 의존성이 필요하다. [진단기](../../scripts/m6/diagnose_worldchecked_headon.py) 첫머리에 기존 주행 입력으로 재생하는 명령이 있다.

**네이티브 재채점 환경.** 5차 수집 태그에서 `preflight`, `primary`, `reference`의 원자료와 두 세션의 환경·교정 기록을 사용한다. [검산 기록](../../experiments/m6/worldchecked-results/verification.json)의 `primary.session` 및 `reference.session`에서 각각의 `.cowork/m5/<세션>/output/trials`를 찾는다. 등록한 외부 `opticore-amr` SHA는 `e8c9197ac2801c2770c83a7ee696b2b992d473b8`, Humble·Fortress 이미지 ID는 `sha256:80c1de731d0aa032aec28e2ab6d49a819326ae1a5aec6557f250c356f67f388b`다. 당시 창고 키트 `.cowork/m5/input/kit.tgz`의 SHA-256은 `97e3cc308e0ffb9dd24bfd856bcff7a6ac8c2295fec34012e577ddab351e3aed`다. 기존 기록을 다시 채점할 때는 [5차 규약](../m6/worldchecked-protocol.md) 맨 끝의 `publish_confirmation.py --worldchecked`에 두 교행 판독 결과와 새 출력 디렉터리를 지정한다. 같은 규약 앞쪽의 주행 명령은 새 측정을 시작한다.
