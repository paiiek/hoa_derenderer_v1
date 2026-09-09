# hoa_derender (v1) — 문서 인덱스

이 폴더가 **이 프로젝트 문서의 유일한 입구**다. 새 문서는 여기 등재하지 않으면 없는 것으로 친다.
(전면 갱신 2026-09-02 — 이전 판은 08-16 시점이라 `40_novelty/`·`paper/` 리뷰 원장·v2 동반 논문이 전부 빠져 있었다.)

> **상위 라우터가 먼저다: [`../../PROJECT_INDEX/INDEX.md`](../../PROJECT_INDEX/INDEX.md).**
> 이 프로젝트의 레인은 **`hoa_derender/` + 브랜치 `research/hoa-derender`**.
> **동반 프로젝트 v2**(학습형 집합 예측 디렌더러)는 별도 워크트리
> `/home/seung/mmhoa-hoa-derender-v2/mmhoa/hoa_derender_v2/`, 브랜치 `research/hoa-derender-v2`,
> 입구 [`hoa_derender_v2/docs/INDEX.md`](/home/seung/mmhoa-hoa-derender-v2/mmhoa/hoa_derender_v2/docs/INDEX.md).
> v2는 v1의 test 분할을 **한 번**(V2-G2-TEST-1) 읽었고 v1 본문은 그것을 Disclosure로 공개한다(b219822).

## 0. 지금 상태 (2026-09-09)

| | |
|---|---|
| 논문 | **"One Robust Weight for Linking and Counting Sources in HOA De-rendering"**, ICASSP 2027, 마감 **2026-09-16**. `paper/main.tex` → `paper/main.pdf` = `~/backups/icassp2027_hoa_derender_v1_2026-09-09.pdf` (제출 준비 완료, e87c81b). 4쪽 본문 + 참고문헌만 5쪽, overfull 0, 미해결 참조 0 |
| 헤드라인 | soft 연관 단독 **+1.14 dB**(X2/X33), 제안 시스템(soft + escalation) **+1.21 dB**(X1) — test 160창, 짝지은 평균 + 부트스트랩 CI. 고전 협대역 MUSIC 프런트엔드가 학습 head를 **−5.16 dB**로 이김(X20). **교과서 JPDA도 같은 연관 이득에 도달**(+1.27, X47)하므로 soft 가중치가 사는 것은 정확도가 아니라 **비용·단순성**(X48/X49) |
| test | **네 번 읽고 닫혔다** — 3차 = 2026-08-28 사전등록(H1·H5 실패 게재), **4차 = 2026-09-08 사전등록 교과서 PDA·JPDA(H6a·H6d 실패, X47)**. ⛔ 재판독 금지, 정오표 X41/X42는 저장 행 재집계만 |
| 09-09 상환 | 프레이밍 패스(cite-or-die 3건, M-estimator 배치 문장, X48 비용)·ICASSP 페이퍼킷 준수(9pt 바닥, 표 `\small`, Fig.1 9pt, 초록 ≤150, ORCID PDF 미출력)·검증 8건 재작성 반영·최종 냉정 리뷰(3/5) 상환(matches→reaches, null-where-gate-rarely-fails, Table 3 X38 구간, Eigenmike 범위 한정)·X49 민감도 문장. 원장 = [`../paper/REVIEW_2026-09-07_cold.md`](../paper/REVIEW_2026-09-07_cold.md), [`../paper/VERIFY_2026-09-09.md`](../paper/VERIFY_2026-09-09.md), [`../paper/COLD_REVIEW_2026-09-09_final.md`](../paper/COLD_REVIEW_2026-09-09_final.md), [`../paper/ICASSP2027_FORMAT_RULES.md`](../paper/ICASSP2027_FORMAT_RULES.md), [`PRIOR_ART_DEEP_2026-09-09.md`](PRIOR_ART_DEEP_2026-09-09.md), [`40_novelty/H_pda_jpda_result.md`](40_novelty/H_pda_jpda_result.md) |
| 남은 일 | **저자 통독 + 제출뿐**. 공저자 Kyogu Lee(교신) 확정(4056940). `pytest -q tests` **186 passed**(09-08, PDA/JPDA 테스트 11건 추가) |
| 리뷰 | **8라운드 전부 상환** — 08-27 패널 / 08-28 / 08-28c / 08-28e / 09-07 냉정 / 09-08 GPT / **09-09 독립 검증** / **09-09 최종 냉정 리뷰(3/5)**. 통합 표 = [`REVIEW_STATUS.md`](REVIEW_STATUS.md) |
| 하지 않는 것 | v1 쪽 추가 학습·실험 없음(held-out test 닫힘, 4쪽 예산 소진). 외부 비교(Lluis 2023·PSELDNets)는 인용/전이 프로브로 갈음(`paper/TODO_SUBMISSION.md` 말미) |

## 1. 권위 문서 (헷갈리면 이 순서)

| | 문서 | 무엇에 대한 권위인가 |
|---|---|---|
| **⚠ 결정** | [`00_DECISIONS.md`](00_DECISIONS.md) | **논문이 무엇인가의 진실원천.** 방법론↔진단 프레이밍 결정 이력(D-1…D-5)과 뒤집힌 근거 |
| **⚠ 주장 게이트** | [`../paper/CLAIMS.md`](../paper/CLAIMS.md) | 초고가 주장하는 것의 단일 목록 — 주장/근거/범위 + **주장하지 않는 것** |
| **⚠ 리뷰 상환** | [`REVIEW_STATUS.md`](REVIEW_STATUS.md) | **리뷰 6라운드 전 지적의 상태 단일 표**(FIXED / ALREADY-ADDRESSED / NOT-REDEEMABLE + 이유) + 다음 리뷰어에게 붙여 넣을 영어 문단 |
| **⚠ 인용 게이트** | [`30_results/NUMBERS.md`](30_results/NUMBERS.md) | **초고에 쓸 수치의 단일 관문**(X1–X42 + D/S/F 계열). 폐기·정정 수치 색인 포함. 다른 문서의 숫자는 여기를 통과해야 인용 |
| **⚠ 제출 체크리스트** | [`../paper/TODO_SUBMISSION.md`](../paper/TODO_SUBMISSION.md) | 제출 전 소진 목록(2026-08-31 전부 ✅) + **⛔ 절대 하지 말 것**(test 재판독, 실패 가설 삭제, 사전등록표 수정, "real recordings" 표현) + 정오표 X41/X42 리뷰어 답변용 문장 |
| **경계** | [`00_SCOPE.md`](00_SCOPE.md) | 프로젝트 경계, 브랜치 정책, 인접 프로젝트(joint_spatial_gen, **v2**)와 헷갈리는 지점 |
| **규약** | [`10_convention/CONVENTION.md`](10_convention/CONVENTION.md) | AmbiX/ACN/SN3D, 축·방위각 부호. **소비자가 자체 encode/decode를 정의하는 것 금지** — 코드 권위는 `spatial/conventions.py` 하나 |
| | [`10_convention/spatamb_doa_diagnosis.txt`](10_convention/spatamb_doa_diagnosis.txt) | `spatamb/hoa_re*` 축퇴 진단 원자료(폐기 근거) |

## 2. 데이터 (`20_data/`)

| 문서 | 권위 |
|---|---|
| [`DML.md`](20_data/DML.md) | AMBISONIC-DML 출처·수신 절차·**경로규약 트랩 5종**. 코드 권위 `tools/dml_inventory.py::norm()` |
| [`DML_RECEIVED.md`](20_data/DML_RECEIVED.md) | 수신 후 실측 감사(무결성 ok 839/corrupt 0). ⚠ 코퍼스는 **DIALOGUE 110 + EXPEDITION 10 두 그룹뿐**('music' 표기는 오기) |
| [`B2_CAPTURE_CHECK.md`](20_data/B2_CAPTURE_CHECK.md) | dry↔hoa 쌍은 완벽(−213.33 ms), **movements CSV ↔ hoa 방향 불일치(35–150°)** ⇒ 실측 각도 GT 없음 → 각도 참조는 렌더 규약으로 정의 |
| [`B3_SPLIT.md`](20_data/B3_SPLIT.md) | **분할의 진실원천: 47 train / 11 tuning(val) / 31 held-out(test) 씬**(stem 아님), 씬별 지연, expedition 제외. v2가 같은 분할을 쓴다 |
| [`B4_HOA_CALIBRATION.md`](20_data/B4_HOA_CALIBRATION.md) | 실측 HOA 채널별 이득 정규화(R²≈1.00). ⚠ **X41 정오표**: 보정 파일은 이제 group을 지닌다(dialogue 5 ↔ expedition 5 id 충돌 수정) |
| [`TRAJECTORY.md`](20_data/TRAJECTORY.md) | OSC 궤적 CSV 성질(파일당 소스 1개, 중앙값 10 fps, 구멍) |

## 3. 결과 (`30_results/`) — 시간순, 뒤 문서가 앞 문서를 대체

| 문서 | 권위 / 상태 |
|---|---|
| [`baseline_floor.md`](30_results/baseline_floor.md) · [`harmonic_floor.md`](30_results/harmonic_floor.md) | 고전 DSP 바닥(합성). **방향 바닥의 진실원천은 harmonic_floor** |
| [`adversarial_floor.md`](30_results/adversarial_floor.md) | ⚠ 강등 — 안의 "정정"이 틀렸다 |
| [`separation_floor.md`](30_results/separation_floor.md) → [`model_gate.md`](30_results/model_gate.md) §1 | 분리 바닥(n=3 → n=24 재측정이 권위) |
| [`model_verification.md`](30_results/model_verification.md) | 오라클 궤적 모델 4000 step + 통제 3종 |
| [`joint_estimation.md`](30_results/joint_estimation.md) → [`joint_training.md`](30_results/joint_training.md) | 완전 blind 수치; **joint_training이 최초 실제 이득 +3.08 dB(짝지음)**. §3b·§3d 메커니즘(무음/가까운 소스/꼬리) |
| [`loss_and_conditioning.md`](30_results/loss_and_conditioning.md) | CI-SDR·FiLM 둘 다 이득 0 |
| [`metrics_and_counting.md`](30_results/metrics_and_counting.md) · [`counting_v2.md`](30_results/counting_v2.md) | 채점 규약(SA-SDR 과다계수 과금)·head-free `d13` 카운터 77.1 % |
| [`order_ablation.md`](30_results/order_ablation.md) | 차수 스윕: 가까운 쌍은 1–5차 전부 미분해 |
| [`real_data_eval.md`](30_results/real_data_eval.md) | **실측 수치의 진실원천**(B4′/B5/B6/레벨 강인성). ⚠ 초판 +1.95 dB·62°·9.2°는 폐기 |
| [`respatialization.md`](30_results/respatialization.md) | 재공간화 데모: 재렌더 천장은 스템이 정한다(+4.15 dB) |
| [`paired_and_reflections.md`](30_results/paired_and_reflections.md) | head 대 고전 추적기 짝지은 비교 = 무승부; 초기반사 가설 미지지 |
| [`self_consistency.md`](30_results/self_consistency.md) (08-17) | 재인코더 self-consistency 손실 — 이득 0(D-1 마지막 항목 닫힘) |
| [`condition_match_and_angle.md`](30_results/condition_match_and_angle.md) (08-18) | 조건 정합 fine-tune + 방향 지도 — 둘 다 dB 못 삼 |
| [`subspace_evidence.md`](30_results/subspace_evidence.md) (08-18, D-4) | **방법론 레그: Bartlett → 부분공간(MUSIC) 증거.** 협대역 MUSIC이 최종 프런트엔드가 된 근거 |
| [`SUBSPACE_LEG_STATUS.md`](30_results/SUBSPACE_LEG_STATUS.md) (08-24) | 그 레그의 재개 지점 기록(측정 종료 시점). 이력용 |
| [`CLAIM_AUDIT.md`](30_results/CLAIM_AUDIT.md) · [`REVIEWER_AUDIT_2026-08-24.md`](30_results/REVIEWER_AUDIT_2026-08-24.md) | 리뷰어 반격 5종 방어 상태 / 측정 종료 직후 3-리뷰어 관점 감사 |
| [`frontend_table.txt`](30_results/frontend_table.txt) | 프런트엔드 비교 원표 |
| [`forest_synth.md`](30_results/forest_synth.md) (09-07) | **합성 프로덕션 포레스트**(리뷰 "프로덕션 n=1" 상환, X43/X44). 스템·레벨분산·k·속도·룸을 바꾼 합성 프로덕션 9개, n=120씩. 8개는 CI 하한>0이나 **실음 speech 스템 P8은 null(−0.21 [−0.79,+0.39])** — 이득은 하드 팔의 추적 실패율에 조건부. **2026-09-08 P10 추가**(Slakh2100 음악 스템, X45): 프로덕션 10편 중 null 2편, 부호 읽기 불변. 그림 `paper/fig_forest_synth.pdf`(지면상 본문 미수록). ⛔ test 판독 없음 |

## 4. Novelty 레그 (`40_novelty/`, 2026-08-28~30, **전부 val/합성**; test는 3차 사전등록 판독 1회뿐)

| 문서 | 내용 |
|---|---|
| [`PLAN_NOVELTY_2026-08-28.md`](40_novelty/PLAN_NOVELTY_2026-08-28.md) · [`SYNTHESIS_2026-08-28.md`](40_novelty/SYNTHESIS_2026-08-28.md) | 5방향 계획(결정 규칙 선고정)과 종합. **N1 soft 존재 카운터(승격)·N3 학습 scorer(승격)·N5 오프라인 평활(승격) / N2 closed-loop·N4 적응 scale(부정)** |
| [`N1_softbd.md`](40_novelty/N1_softbd.md) [`N2_closed_loop.md`](40_novelty/N2_closed_loop.md) [`N3_softlearn.md`](40_novelty/N3_softlearn.md) [`N4_N5_scale_global.md`](40_novelty/N4_N5_scale_global.md) | 각 방향 원문서 |
| [`B1_counter_transfer.md`](40_novelty/B1_counter_transfer.md) (+ [`../paper/NOTES_B_counter.md`](../paper/NOTES_B_counter.md)) | 카운터가 val 95.6 % → test 78.8 %로 떨어진 이유(구성 변화 ≈3 포인트 상한, 나머지 birth persistence). 저장 행 재집계만 |
| [`C_review_experiments.md`](40_novelty/C_review_experiments.md) | 리뷰 실험 2개: RTS 평활 baseline(global fit과 구별 안 됨 → **평활은 가중치의 세 번째 job이 아니다**), 정확한 Bernoulli 갱신 |
| [`D_array_stress.md`](40_novelty/D_array_stress.md) | 어레이 비이상성 스트레스(venue 리뷰 B1 답) |
| [`E_starss23_prereg.md`](40_novelty/E_starss23_prereg.md) → [`E_starss23_result.md`](40_novelty/E_starss23_result.md) | **STARSS23 실녹음 부호 점검**(사전등록 → 결과). 본문 §6의 유일한 "real recordings" 용례 |
| [`F_method_review_2026-08-30.md`](40_novelty/F_method_review_2026-08-30.md) | 08-30 4-레인 리뷰 상환 실험 |
| [`G_k45_prereg.md`](40_novelty/G_k45_prereg.md) → [`G_k45_result.md`](40_novelty/G_k45_result.md) | soft>hard 이득이 k=4,5로 확장되는가(val 1런씩) |
| [`H_pda_jpda_tune.md`](40_novelty/H_pda_jpda_tune.md) → [`H_pda_jpda_prereg.md`](40_novelty/H_pda_jpda_prereg.md) → [`H_pda_jpda_result.md`](40_novelty/H_pda_jpda_result.md) (09-08) | **교과서 PDA·JPDA**(칼만 상태·혁신 공분산·χ² 게이트·포아송 clutter·p_D, PDA 독립 β / JPDA 결합 이벤트 전수열거). 튜닝 판독 X46 → **4차 held-out 판독 X47**. GPT 리뷰 R1 상환이자 **이 레그에서 유일하게 test를 건드린 것** |

## 5. 논문 폴더 (`../paper/`)

| 문서 | 역할 |
|---|---|
| `main.tex` / `refs.bib` / `main.pdf` | 제출본. bib 전 항목 출판사 대조 완료(UNVERIFIED 0) |
| [`CLAIMS.md`](../paper/CLAIMS.md) | 주장 게이트(위 §1) |
| [`SKELETON.md`](../paper/SKELETON.md) → [`SKELETON_v2.md`](../paper/SKELETON_v2.md) → [`SKELETON_v3.md`](../paper/SKELETON_v3.md) | 골격 이력(진단 우선 → 부분공간 → **최종 08-24**). ⚠ v2 맨 뒤 사전등록표는 **수정 금지** |
| [`REVIEW_PANEL_2026-08-27.md`](../paper/REVIEW_PANEL_2026-08-27.md) · [`REVIEW_PANEL_2026-08-28.md`](../paper/REVIEW_PANEL_2026-08-28.md) · [`REVIEW_PANEL_2026-08-28c.md`](../paper/REVIEW_PANEL_2026-08-28c.md)(+ `REVIEW_2026-08-28c_{method,stats,venue}.md`) · [`REVIEW_2026-08-28e_fresh.md`](../paper/REVIEW_2026-08-28e_fresh.md) | 독립 리뷰 원장 4회분과 상환 기록("하지 않은 것" 표 포함) |
| [`REVIEW_2026-09-07_cold.md`](../paper/REVIEW_2026-09-07_cold.md) | **09-07 냉정 리뷰 + 09-08 GPT 리뷰의 상환 원장**. 절 3개: 「상환 2026-09-07」·「GPT 상환 2026-09-08」·「4차 판독 2026-09-08」 |
| [`gpt_v1.md`](../paper/gpt_v1.md) · [`GPT_REVIEW_PROMPT_v1.txt`](../paper/GPT_REVIEW_PROMPT_v1.txt) | GPT(gpt-5.4-mini) 리뷰 원문(2/5)과 그것을 뽑은 프롬프트. ⚠ 프롬프트에 박힌 본문은 스냅샷이므로 **재실행 시 `main.tex`를 다시 붙여넣을 것** |
| [`VERIFY_2026-08-28d.md`](../paper/VERIFY_2026-08-28d.md) | 본문 전 수치 읽기 전용 대조(d55c5cd) |
| v2 쪽 [`REVIEW_2026-09-02b.md`](/home/seung/mmhoa-hoa-derender-v2/mmhoa/hoa_derender_v2/paper/icassp/REVIEW_2026-09-02b.md) | **v1 Disclosure 추가(b219822) 후 v1 수치 불변 PASS** 독립 검증 |

계획·진행 이력은 [`../PLAN.md`](../PLAN.md)(단계별 체크박스; 맨 위 상태 블록이 현재).

## 6. 리뷰 이력 및 상환 상태

**전 라운드의 단일 표는 [`REVIEW_STATUS.md`](REVIEW_STATUS.md)** — 다음 리뷰어에게 "이건 이미 처리됐다"를
보여주기 위한 문서이고, 붙여 넣을 영어 문단도 그 §4에 있다. 아래는 색인뿐이다.

| 라운드 | 날짜 | 원장 | 규모 | 결과 요약 |
|---|---|---|---|---|
| 적대 패널 3인 | 2026-08-27 | [`REVIEW_PANEL_2026-08-27.md`](../paper/REVIEW_PANEL_2026-08-27.md) §G | 블로킹 3 + 주요 8 + 인용 5 | 전부 FIXED. 실험 2건(X23 합성 부호, X24 버스트 메커니즘) |
| 2차 단독 | 2026-08-28 | [`REVIEW_PANEL_2026-08-28.md`](../paper/REVIEW_PANEL_2026-08-28.md) | 블로커 2 + 주요 6 + 경미 8 + 제안 실험 5 | MI-6(Table 2 각도 CI, 지면)만 보류. EX-1/2/4/5 실행(X25–X29) |
| 3-리뷰 패널 | 2026-08-28c | [`REVIEW_PANEL_2026-08-28c.md`](../paper/REVIEW_PANEL_2026-08-28c.md) | 블로커 6 + 주요 20 | 제목·주장 구조까지 변경. **"하지 않은 것" 9행이 그 문서 안에** |
| fresh-eyes | 2026-08-28e | [`REVIEW_2026-08-28e_fresh.md`](../paper/REVIEW_2026-08-28e_fresh.md) | 블로커 4 + 주요 9 | 전부 FIXED(기호 충돌 `e`/`\rho`, 팔 이름, H5 명명) |
| 냉정 리뷰 3/5 | 2026-09-07 | [`REVIEW_2026-09-07_cold.md`](../paper/REVIEW_2026-09-07_cold.md) §「상환 2026-09-07」 | 주요 8 + 경미 12 | 전부 상환 + 무손실 문체 패스. M4는 합성 포레스트(X43/X44) |
| GPT 냉정 리뷰 2/5 | 2026-09-08 | 같은 파일 §「GPT 상환 2026-09-08」·§「4차 판독 2026-09-08」, 원문 [`gpt_v1.md`](../paper/gpt_v1.md) | 주요 4 + 경미 6 + 요구 6 | 문구 4건 + **실험 3건**: 진짜 PDA/JPDA(X46/X47, 4차 판독), Slakh 프로덕션 P10(X45), §2 프로토콜 표 |

**NOT-REDEEMABLE로 확정된 것**(다시 올라와도 답은 같다): 2번째 **실측** 프로덕션(라이선스·수집),
γ·feature 절제(새 실험), Table 2 각도 CI·블록 다이어그램·추가 인용(지면), 음향 트래킹 PF/EKF 인용(서지 검증 불가),
판독 **간** 다중성의 사후 보정(사전등록이 선언만 하기로 고정), 5차 test 판독(⛔ 닫힘).

## 규칙

1. **측정 결과는 `30_results/`·`40_novelty/`**, 조건 정의는 그 문서 안에. 숫자를 다른 곳에 복사하지 않는다 — 복사된 숫자가 낡는 것이 반복된 실패다.
2. **규약과 경로 매핑은 단일 권위 모듈에만**(`spatial/conventions.py`, `tools/dml_inventory.py::norm()`). 문서는 설명만.
3. 어떤 주장이든 **재현 커맨드를 같이 적는다.** 커맨드 없는 숫자는 인용 금지.
4. 날짜 박힌 스냅샷 문서는 갱신하지 말고 새로 쓰고 인덱스에서 옛것을 강등한다.
5. **test 분할은 닫혔다.** 새 측정은 val/합성까지; test는 새 분할 + 새 사전등록 + 1회 판독의 세 조건이 아니면 없다(v2 `PAPER_TRACK.md` §5와 같은 규칙).
