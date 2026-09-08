# hoa_derender — 프로젝트 경계

상위 라우터: [`../../PROJECT_INDEX/INDEX.md`](../../PROJECT_INDEX/INDEX.md) (프로젝트 4개 구분).
이 문서는 그 중 **hoa 레인의 경계만** 자세히 적는다.

## 이 프로젝트는 무엇인가

**HOA 믹스 → 역방향 추정**: dry stem + 소스 궤적 (+ 잔향). 순방향 렌더러의 역문제다.
마감 **ICASSP 2027, 2026-09-16**. 브랜치 **`research/hoa-derender`** (사용자 지시 2026-08-05,
프로젝트별 브랜치 완전 분리).

## 인접 프로젝트와 헷갈리는 지점

| | hoa_derender (여기) | joint_spatial_gen |
|---|---|---|
| 문제 | HOA 믹스에서 dry+궤적을 **역추정** | 영상이 왜 AV-SELD를 해치는가 **진단** |
| 데이터 | **AMBISONIC-DML** (자체, Drive) | DCASE2023 (공개) |
| 마감 | **2026-09-16** | 없음 (ICASSP에서 내려옴) |
| 브랜치 | `research/hoa-derender` | `research/new-method-scout` |

- **DML 데이터는 오직 이 프로젝트 것이다.** joint_spatial_gen이 막혀 보인다고 DML을 받는 것이
  아니다 — 반대로, DML은 **여기의** S0 게이트다.
- 두 프로젝트는 "공간 오디오 + 방향"이라는 표면만 같고 문제·데이터·마감이 전부 다르다.

## 지금 상태 (2026-09-08 갱신; 예전의 "S0 데이터 게이트" 절은 낡아서 교체)

**측정·집필 전부 끝났고 test 분할은 닫혔다. 남은 것은 사용자 제출(09-16)뿐.** 현재 상태 표는
[`INDEX.md`](INDEX.md) §0, 리뷰 상환 표는 [`REVIEW_STATUS.md`](REVIEW_STATUS.md).

**2026-09-08 갱신 2건**(둘 다 09-08 GPT 냉정 리뷰 상환):
- **4차 test 판독이 있었다.** 교과서 PDA·JPDA를 구현해 사전등록 후 held-out을 한 번 더 읽었다(X47).
  "test는 세 번 읽혔다"는 09-02 이전 서술은 낡았다 — **네 번**이다. ⛔ 이제 진짜로 닫혔다.
- **프레이밍이 좁아졌다.** 교과서 JPDA가 같은 연관 이득에 도달하므로(H6a 비열등 실패), 논문의 기여는
  정확도가 아니라 **비용·단순성**이다. 이 문장을 뒤집는 표현을 쓰지 않는다.

추가 학습·실험은 v1 쪽에서 더 하지 않는다 — 새 결과는 test에 못 가고, 4쪽에 실을 지면도 없다.
합성 프로덕션 포레스트(현재 10편)와 Slakh 스템 도메인(X45)이 마지막 추가였다.

### 동반 프로젝트 v2 (헷갈리는 지점 하나 더)

| | hoa_derender **v1** (여기) | hoa_derender_**v2** |
|---|---|---|
| 문제 | 고전 파이프라인(협대역 MUSIC + soft 링커 + joint separator)의 **감사·측정** 논문 | **학습형 집합 예측 디렌더러**(존재·궤적·스템, Hungarian) 방법 논문 |
| 헤드라인 | soft 연관 +1.14 / 시스템 +1.21 dB (test n=160) | v1 최고 파이프라인 대비 +7.23 dB (test n=80, 1회) + 회수 분할 재현 +6.22 |
| 위치 | `mmhoa/hoa_derender/`, `research/hoa-derender` | 워크트리 `/home/seung/mmhoa-hoa-derender-v2/mmhoa/hoa_derender_v2/`, `research/hoa-derender-v2` |
| 투고 | ICASSP 2027 (09-16) | ICASSP 2027 동시 투고(09-16) + TASLP 확장판 |

- v2는 v1의 **test 분할을 한 번 읽었다**(V2-G2-TEST-1). v1 본문은 이를 Disclosure 항목으로 공개한다.
- v2는 v1 코드를 `subprocess`로 불러 v1 팔을 재계산한다(원본 `/home/seung/mmhoa/hoa_derender`의 ckpt). **v1 코드를 고치면 v2에 머지**(X41/X42가 그 예).
- v1 폴더·브랜치·test 분할을 v2 작업에서 건드리지 않는다.

## 반복된 실패 모드 (같은 실수 금지)

1. **소비자가 자체 encode/decode/축순열을 정의하는 것.** S1에서 `axis_perm` 추정 로직을 폐기한
   이유다. 규약은 `spatial/conventions.py` 하나뿐이다.
2. **경로 매핑 재유도.** DML은 경로 규약이 3종으로 엇갈린다. `tools/dml_inventory.py`의 `norm()`이
   유일 권위다. 이걸 무시한 검증이 멀쩡한 249개 파일에 `ok=0`을 냈다.
3. **복사된 숫자.** 측정치는 `30_results/` 원문서에서만 인용한다.
4. **통제 없이 음수 결론 내리기.** 인접 프로젝트에서 세 번 철회가 났다. 어떤 실패든
   "학습은 했는가 / 접근은 됐는가"를 먼저 증명하고 결론을 낸다.
