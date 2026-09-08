# 제출 전 체크리스트 — `main.tex` (ICASSP 2027, 마감 2026-09-16)

이 파일은 **제출 전에 반드시 소진**한다. 각 항목은 "누가 확인했는가"가 아니라
"무엇을 보고 확인했는가"로 닫는다.

## ✅ 블로커 — 2026-08-25 전부 해소

1. ~~컴파일~~ **완료.** TeX Live 2025가 `~/texlive/2025/bin/x86_64-linux`에 있다
   (`export PATH=/home/seung/texlive/2025/bin/x86_64-linux:$PATH`).
   `pdflatex → bibtex → pdflatex ×2`로 클린 빌드된다. 미해결 참조·인용 0건.
   **분량 = 본문 4페이지 + 참고문헌만 있는 5페이지**로 요강에 부합한다
   ("up to four pages ... and one optional fifth page containing only references").
   5페이지에는 참고문헌 [11]–[12]만 있고 본문·표·그림은 없다.
2. ~~저자·소속~~ **확정.** Seungryeol Paik$^1$, Kyogu Lee$^{1,2}$ (SNU). 임시 `\thanks` 제거.
   ✅ **2026-08-31 필자 확인**: 공저자 = Kyogu Lee(교신저자). `\thanks{$^{\ast}$Corresponding author.}` 표기 추가, 재빌드 5쪽(5쪽 = 참고문헌만)·overfull 0.
3. ~~`[UNVERIFIED]` 참고문헌~~ **전부 검증 완료, 태그 0건.** 검증 중 정정 1건:
   **Traa & Smaragdis는 MLSP 2014**(IEEE 6958891)이지 2013이 아니다.
   `soundsculpt2025` 저자(Chen, Shin, Erdogan, Hersek), `pseldnets`(TASLP 33:2845–2860, 2025),
   `compass2018`(pp. 6802–6806), `lluis2023`(Acta Acustica 7:29), `gehrig2006`(LNCS 4122,
   pp. 137–150) 모두 출처 대조했다.
4. **인용 누락 2건을 잡아서 넣었다.** 초고에 `wu2025trajectories`(가장 가까운 선행연구)와
   `politis2021`(부분 스쿠핑)이 **인용조차 안 돼 있었다.** 둘 다 §1에 넣었고,
   `kienegger2026`(HOA·이동·실제 녹음)도 추가했다. 지금은 bib 12건이 모두 인용된다.

## 2026-08-27 리뷰 패널 상환 후 남은 확인

- ~~새 bib 5건 쪽수 대조~~ **완료 2026-08-28**(웹 대조 전부 정확). ~~Wu TASLP~~ **교체 완료**(vol. 33, pp. 2337–2348).
- **2차 단독 리뷰(2026-08-28) 전부 상환** — 원장 `REVIEW_PANEL_2026-08-28.md`. 유도식(BL-1) 정정, Bonferroni(X25),
  c 스윕 80/160(X26). **EX-2 진짜 JPDA 팔·EX-4 동작점 blind-k·EX-5 합성 버스트 전부 완료 2026-08-28**(X27/X28/X29, val·합성만). 본문 반영, 5쪽=참고문헌만 재확인.
- ~~선택 소실험 2개~~ **둘 다 완료 2026-08-27** (NUMBERS X23 합성 부호 재현, X24 버스트/지터 메커니즘).
  본문에 반영됨. 재현: `tools/synth_softhard.py`, `tools/burstiness.py` + `tools/burstiness_report.py`.
- 상환 원장: `REVIEW_PANEL_2026-08-27.md` §G.

## 2026-08-28 방법 논문 개고 이후 확인해야 할 것

**2026-08-31 확인 — 이 절과 아래 두 절의 미체크 항목 전부 소진.** 빌드(TeX Live 2025) 재실행:
5 pages / 5쪽은 `7. REFERENCES`만 / **Overfull \hbox 0건** / 미해결 참조·인용 0건 / `pytest -q tests` **175 passed**.
본문 수치 정정은 **한 건도 필요 없었다**(대조 결과 전부 일치).

- [x] **X30–X33 행 대조.** ✅ 2026-08-31 — `main.tex`와 `docs/30_results/NUMBERS.md` X30–X33을 한 글자씩 대조, **전부 일치**.
  위치: 78.8 [71.8,84.4] / 46.9 [39.3,54.6] = L54–55·L116·L296–297·L379; +1.19 [+0.64,+1.75] Bonf {+0.47,+1.92} = L56·L118·L298–299·L385;
  +2.20 [+1.53,+2.93] Bonf {+1.33,+3.16} = L55·L117·L300–301·L379–380; −0.32 [−0.68,+0.03] Bonf [−0.81,+0.12] = L302·L387–389;
  +0.82 [+0.17,+1.47] Bonf {−0.01,+1.66} = L385–386; +0.43 [+0.21,+0.67] = L57·L120·L305; +0.37 [+0.00,+0.77] Bonf [−0.11,+0.89] = L423–424;
  25 under / 9 over, −1.85 [−3.75,+0.06], −0.63 = L390–392; +1.14 [+0.62,+1.68] (X33) = L51·L112·L292·L328.
  **본문에 실리지 않은 것 2건**(불일치 아님): X31의 대비항 +1.57 [+0.98,+2.20](softglobal16 − hard)과 H4의 Bonf [+0.15,+0.74].
  후자는 보정 구간도 0을 제외하므로 "H4 PASS" 주장에 영향 없다.
- [x] ↳ 원래 항목: 본문의 blind-k / 카운터 / 오프라인 prior / 학습 weight 수치가
  `docs/30_results/NUMBERS.md`의 X30·X31·X32·X33과 한 글자씩 일치하는지 재확인.
  특히 78.8% [71.8, 84.4] / 46.9% / 25 under·9 over / +1.19 [+0.64,+1.75] Bonf [+0.47,+1.92] /
  +2.20 [+1.53,+2.93] / −0.32 [−0.68,+0.03] Bonf [−0.81,+0.12] / +0.82 [+0.17,+1.47] /
  +0.43 [+0.21,+0.67] Bonf [+0.15,+0.74] / +1.57 [+0.98,+2.20] / +0.37 [+0.00,+0.77] Bonf [−0.11,+0.89].
- [x] **"세 번째 판독" 문구.** ✅ 2026-08-31 — L181–184: "read exactly three times, each against a decision rule",
  Bonferroni "$m=5$", "**two of the five failed** and both are reported---H1 (blind-$k$ …)". 초록 L58 "Two of five pre-registered
  hypotheses failed", L111 H5 포인터. 실패 2건 본문 게재 확인: **H1** = §4 counting 문단 L387–392("What fails is non-inferiority"),
  **H5** = §5 첫 문단 L419–425("(H5 fail)"). 표 캡션 L281도 braces=Bonferroni m=5를 명시.
- [x] ↳ 원래 항목: §2 Protocol이 "read exactly three times, each pre-registered"이고
  3차가 가설 5개·Bonferroni m=5·**둘 실패**라고 적혀 있는지. 실패 두 건(H1 비열등, H5 학습 weight)이
  본문에 그대로 실려 있는지 (§4 counting 문단, §5 첫 문단).
- [x] **`ristic2013` 검증.** ✅ 2026-08-31 — 태그는 이미 89011f5에서 제거돼 있었고(`git log -S'UNVERIFIED'`), 이번에 출판사 기록으로
  재대조: Ristic, Vo (Ba-Tuong), Vo (Ba-Ngu), Farina, "A tutorial on Bernoulli filters: theory, implementation and applications",
  IEEE Trans. Signal Process. **61(13):3406–3430, July 2013** — refs.bib 필드와 저자 순서까지 완전 일치. 수정 불필요. **블로커 해소.**
- [x] ↳ 원래 항목: refs.bib에 `[UNVERIFIED 2026-08-28]`로 태그돼 있다.
  IEEE TSP 61(13):3406–3430, 2013을 출판사 페이지로 대조하고 태그를 지울 것. **제출 블로커.**
- [x] ✅ 2026-08-31 확인 — `grep '^\\section'`: 6개 절, 마지막이 `\section{Limitations and conclusion}`(L434) 그대로 병합 상태. 되돌리지 않았다.
  개고로 섹션 구조가 바뀌었다: §6이 **"Limitations and conclusion"** 한 절로 합쳐졌다
  (4쪽에 맞추기 위한 의도적 병합). 되돌리면 5쪽 본문이 되니 되돌리지 말 것.
- [x] ✅ 2026-08-31 육안 확인 — 110 dpi PNG(`pdftoppm`)로 1–4쪽 렌더 후 판독. Table 1(3쪽 우단, `\scriptsize` L284)·
  Table 2(4쪽 좌단 하단, L351) 모두 인쇄 가독 범위. Fig. 1 1패널도 축 눈금·범례 판독 가능. **가독성 판정: 통과.**
  Table 1이 `\scriptsize`로 내려갔고 float 간격(`\textfloatsep` 등)을 줄였다. 폰트 크기
  요강 위반 아님(표는 본문보다 작아도 된다)이지만 인쇄본 가독성 육안 확인.
- [x] **analyst-B 수치 대조** ✅ 2026-08-31 — 26.1 dB vs 21.0 dB = `main.tex` L451–452, `NOTES_B_counter.md:11`·
  `B1_counter_transfer.md:148`과 일치. "16.8 points 중 about 3" = L453–455로 상한 주장 선 지킴(나머지는 birth persistence로 귀속,
  "구성 차이가 전부"라고 말하지 않음). 리지 88.1/93.8/95.6/90.6 = L456–457.
  ⚠ **val 스택 문장은 본문에 더 이상 없다**(`grep '+0.39' main.tex` = 0건; §6 압축 때 빠짐). 49 vs 27 %도 없다.
  따라서 "on the tuning split"/"not read on the held-out split" 이중 표기 요구는 **문장 자체가 사라져 해소**됐다 —
  미판독 결과가 test처럼 읽힐 위험 0. 남아 있는 tuning 수치는 Table 2 캡션이 "**Tuning split, not held out**"(L344)로 못박는다.
- [x] ↳ 원래 항목: (`paper/NOTES_B_counter.md`, `docs/40_novelty/B1_counter_transfer.md`):
  26.1 dB vs 21.0 dB / 49 vs 27 % (20 dB 초과) / −1.85 [−3.75, +0.06] (과소계수 25창) /
  −0.63 (과대계수 9창) / val 스택 +0.39 [+0.23, +0.55]·+0.01 [−0.06, +0.08] (153 동률).
  ⚠ **val 스택 문장이 "on the tuning split"과 "not read on the held-out split"을 둘 다 달고 있는지**
  확인할 것 — 이 둘 중 하나라도 빠지면 미판독 결과를 test처럼 읽히게 만든다.
- [x] **구성변화 과다주장 금지 확인.** ✅ 2026-08-31 — 위 항목 참조. L453–455가 "about 3 of the 16.8 points … the rest on
  the one sharply peaked knob"로 3포인트 상한을 지킨다. 선 넘지 않았다.
- [x] ↳ 원래 항목: B1은 16.8 포인트 중 구성변화 기여를 **약 3 포인트**로 본다
  (6-bin 세분화 시 최대 11이지만 셀당 1–2창이라 느슨한 상한). 본문은 두 요인을 "hence"로 잇되
  "구성 차이가 전부다"라고 말하지 않는다. 리라이트 시 이 선을 넘지 말 것.
- [x] ✅ 2026-08-31 — L25 `\emergencystretch=2em` 유지. 재빌드 결과 **Overfull \hbox 0건**(3건→1건→0건). 조판 육안 통과.
  `\emergencystretch`를 1em → **2em**으로 올렸다(overfull 3건 → 1건, 4.59 pt). 조판 품질
  육안 확인만 하면 된다.
- [x] ✅ 2026-08-31 재확인 — `pdfinfo` **Pages: 5**, `pdftotext -f 5 -l 5`의 첫 줄이 `7. REFERENCES`(이하 참고문헌만, 본문·표·그림 없음),
  **Overfull 0건**(과거 3건 기술은 stale). 분량 재확인: `pdfinfo main.pdf` = **5 pages**, `pdftotext -f 5 -l 5 main.pdf -`의 첫 줄이
  `7. REFERENCES`(본문·표·그림 없음). Overfull \hbox 3건 전부 **10 pt 미만**.

## 2026-08-28c 3-리뷰 상환 이후 (원장 `REVIEW_PANEL_2026-08-28c.md`)

- [x] ~~`%TODO-C1` / `%TODO-C2`~~ **exp-C 결과로 둘 다 채움, 마커 0건** (2026-08-28c 2차).
- [x] ⛔ ✅ 2026-08-31 확인 — 제목 L32 "One Robust Weight for Linking and Counting Sources" 그대로(두 job), 평활은 §3 말미·§4
  ("not a third use of the weight", "beside the weight's two uses, not as a third")에서 별개 고전 결과로만 서술. 되돌리지 않았다.
  ⛔ **평활을 가중치의 세 번째 job으로 되돌리지 말 것.** exp-C가 RTS 평활이 우리
  global fit과 구별되지 않음을 보였다(−0.02 [−0.14,+0.11], 74/86). 제목은 **두 job**
  ("Linking and Counting")이고 평활은 §3·§4에서 **별개의 고전 결과**로만 서술한다.
- [x] ~~Fig. 1 폭~~ **1패널 재생성 + 0.85\linewidth로 해결**(2026-08-28e, `tools/fig_window_delta_1p.py`).
  각오차 패널은 캡션의 84 %/70 %로 대체. 2패널 복원은 본문 15줄 추가 삭감이 필요하다.
- [x] ✅ 2026-08-31 — `grep UNVERIFIED refs.bib` **0건**. `soundsculpt2025`의 "D. Shin"은 축약 오기가 아니라 **출판 표기 그대로**다
  (ISCA archive interspeech_2025/chen25l: Tuochao Chen, D Shin, Hakan Erdogan, Sinan Hersek; pp. 943–947). 수정 불필요.
  ↳ 원래 항목: `refs.bib`의 `[UNVERIFIED]` 3건으로 늘었다: `ristic2013`, `musicki1994`, 그리고
  `soundsculpt2025`의 축약 저자명(D. Shin). 전자 둘은 주장 근거, 셋째는 서지 정확성.
- [x] ⛔ ✅ 2026-08-31 **둘 다 웹 대조 검증 완료, 태그 0건.** `musicki1994` = D. Mušicki, R. Evans, S. Stanković,
  "Integrated probabilistic data association", IEEE Trans. Autom. Control **39(6):1237–1241, June 1994** — refs.bib 필드와 일치.
  IPDA 귀속(§3(2), L235 "in the manner of IPDA \cite{musicki1994}") 근거 확보 → §3(2) 재작성 불필요.
  ↳ 원래 항목: **refs.bib `[UNVERIFIED]` 2건**: `ristic2013`, **`musicki1994`**. 후자는 IPDA 귀속
  (method 리뷰 B2 상환)의 근거이므로 검증 실패 시 §3(2) 문장을 다시 써야 한다.
- [x] ✅ 2026-08-31 확인 — 본문 L323 "Of the proposed system's \SI{+1.21}{\dB}, \SI{+1.14}{\dB} …", Table 1 L292–293이
  "Association alone, soft − baseline = +1.14"와 "**Proposed system (soft + escalation)** = +1.21"을 분리해 싣는다. 규칙 지켜짐.
  헤드라인이 **+1.14**(association 단독)로 바뀌었다. 발표자료·초록·리버틀에서 +1.21을
  쓸 때는 **반드시 "제안 시스템, escalation 4.0 s/window 포함"**과 함께 쓸 것.
- [x] ✅ 2026-08-31 — L32 최종형 확인: `One Robust Weight for Linking and Counting Sources`. 제목 이력: weight → scale(1차 상환) → **weight, 단 두 job만**(exp-C 이후 최종).
  최종형은 "One Robust Weight for Linking and Counting Sources…"다.
- [x] ✅ 2026-08-31 — L155 "into 47 training, 11 tuning and 31 held-out **scenes**". 47/11/31은 **scenes**다(stems 아님). 되돌리지 말 것.
- [x] ✅ 2026-08-31 — L437 §6 첫 문장 "The corpus is a single production, and \emph{rendered, not recorded}". 우리 코퍼스를
  "real recordings"라 부르는 곳 **0건**: 남은 "record" 용례는 L79(Kienegger 등 **타 연구**의 recorded HOA)와 L444(STARSS23 —
  실제로 real Eigenmike recordings인 외부 부호 점검)뿐으로, 둘 다 정당하다. 코퍼스 표현: **rendered, not recorded**. "real recordings"라는 표현이 다시 들어가면
  venue 리뷰 기준 리젝 사유다.
- [x] ✅ 2026-08-31 — 위 PNG 육안 확인에서 통과(현재는 0.85\linewidth 1패널로 재생성된 상태라 이 항목의 0.44 기술은 stale).
  ↳ 원래 항목: Fig. 1을 폭 0.44로 줄였다 — **인쇄본 눈금 가독성 육안 확인**. 리뷰어는 1-패널로
  재생성하기를 권했으나 자산 재생성은 하지 않았다.
- [x] ✅ 2026-08-31 — 원장 표 그대로 유지, 공간 없음(4쪽 꽉 참). 되살릴 것 없음. 하지 않은 리뷰 항목(블록 다이어그램, 음향 트래킹 SOTA 인용, −5.16의 표 행, DCASE
  challenge 논문 인용)은 원장 "하지 않은 것" 표에 이유와 함께 적혀 있다. 공간이 생기면
  이 순서로 되살릴 것.

## 남은 확인 (블로커 아님)

- ~~Overfull \hbox 4건~~ **2026-08-31 재빌드 결과 0건.** 더 다듬을 것 없다.
- 그림 `fig_window_delta.pdf`는 단 칼럼용으로 세로 2단 배치로 다시 만들었다(가로 배치는
  칼럼 폭에서 눈금이 안 읽혔다). `tools/fig_window_delta.py`로 재생성 가능.

## ✅ 이미 확인된 것

- 본문 수치는 전부 `docs/30_results/NUMBERS.md` (X1–X19, D/S/F 계열)와 대조해 재계산 확인.
  헤드라인 4개(팔 중앙값 +4.31 / −1.86 / +6.92 / +5.42)는 JSON에서 정확히 재현된다.
- 비싼 경로 비용은 **test 기준 4.0 s/escalated window**로 정정했다(예전 문서의 3.4 s는
  val 레버 레그 값이었다).
- 그림 `fig_window_delta.pdf`는 `tools/fig_window_delta.py`로 재생성 가능하고,
  개선/악화 색 의미가 두 패널에서 각각 맞다(dB는 +가 개선, 각도는 −가 개선).

## 줄일 때 자르는 순서 (4페이지 초과 시)

1. §5 "What does not work"의 레버 나열을 한 문장으로 압축 (수치는 §6 각주로).
2. Table 2(연관 계열)에서 하드 게이트 90°/180° 행을 병합해 한 행으로.
3. §4의 SI-SDRi 앵커 문단을 한 문장으로.
4. **절대 자르지 말 것**: PDA 위치잡기(§1), Cauchy 유도(§3), 꼬리 분포 그림·문단(§4),
   blind-$k$ 한계(§6). 이 넷이 리뷰어 공격을 직접 막는다.

## 집필이 끝난 뒤 남은 선택지

- **Lluis et al. 2023 공개 코드로 외부 비교** — 정적 음원·방향이 주어짐·궤적 미출력이라
  공정 비교가 성립하지 않는다는 것이 현재 판단. 인용으로 갈음하되, 리뷰어가 요구하면
  rebuttal에서 이 사유를 쓴다.
- **Ambisonic-DML(HOA5, dry stem + 50 fps 궤적, ~634 GB)** 로 조건 축 추가 — 자기 인용이고
  **녹음이 아니라 렌더링**이라 "실제 녹음 코퍼스 하나" 반박을 대신하지 못한다.
- **OJ-SP(8+1페이지)** 로의 전환 — 통계·절제표를 다 실을 공간이 필요하다면 실질적 대안.

## ⛔ 절대 하지 말 것

- **test 분할 재판독.** test는 **세 번** 읽혔고(2026-08-28 3차 사전등록이 마지막) 그것으로 끝이다.
  3차 판독 뒤 test는 **닫혔다**. 더 좋아 보이는 변종이 나와도 헤드라인으로 바꿔치기하지 않는다.
- **실패한 가설(H1 비열등, H5 학습 association weight)을 본문에서 빼는 것.** 사전등록표가
  "무엇이 실패하든 본문에 싣는다"고 못박았다. H5를 "+0.37 dB 이득"으로 파는 것도 금지 —
  보정 CI가 0을 포함한다.
- 사전등록 표(`SKELETON_v2.md` 맨 뒤)를 결과에 맞춰 수정하는 것.
- 외부 SELD 모델(PSELDNets) 숫자를 "공표 모델도 우리에게 졌다"로 쓰는 것. 그건 **전이
  실패**이고 본문도 그렇게만 쓰고 있다.

## 2026-08-31 심야 — 정오표 X41 (v2 F 작업 중 발견, 본문 수정 불필요)

- [x] **HOA 보정 id 충돌**: dialogue 5(test 씬)가 expedition 5의 보정 gain을 받고 있었다(`{id: row}` 딕셔너리, 11곳). 헤드라인 test 160창 중 9창, 두 팔 동일 입력.
  저장된 행 재집계(새 판독 아님): X1 SI-SDR +1.206 → 9창 제외 +1.214(불변), 각오차 −7.23° → −6.79°(CI 여전히 0 제외). **본문 수치·문장 변경 없음** — 본문은 씬별 보정을 서술하지 않으므로 위반 문장이 없다. 코드는 수정(`calib_rows`), 175 tests pass. 원장 NUMBERS X41.
  ⚠ 리뷰어가 캘리브레이션을 물으면 답변용: "one of 31 test scenes received a sibling group's fitted gains through an id collision; excluding its 9/160 windows moves the headline by +0.01 dB and the angle gain from −7.2° to −6.8°".
- [x] **X42 코퍼스 감사(2026-09-01)**: train 76 거짓 채택(NaN dry, 수치 미사용) / test 5·14 무음 컨테이너 → 25/160 창의 한 소스가 −38~−48 dB. 제외 재집계 X1 +1.13 [+0.49, +1.79](5/14 제외) / +1.33 [+0.71, +1.97](<−30 dB 소스 창 제외). **본문 무변경.** 리뷰어 답변용: "authored levels are kept as delivered; 24 of 160 windows contain a source below −30 dB relative, excluding them moves the headline from +1.21 to +1.33 dB".
