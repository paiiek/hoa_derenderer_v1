# 심층 선행연구 조사 — v1 / v2 ICASSP 2027 (2026-09-09)

조사 대상: v1 `One Robust Weight for Linking and Counting Sources in HOA De-rendering`,
v2 `Counting, Linking and Separating at Once: Set-Prediction De-rendering of HOA Scenes`.
목적 = 참신성 리스크 판정 + cite-or-die 목록 + 프레이밍 조정 + 게재확률 추정. **tex 무수정.**

이 문서는 v2의 `docs/PRIOR_ART.md`(2026-08-25, A/B/C 정독)를 **대체하지 않고 확장**한다. 거기서
확정된 판정(MFTS=FOA·known-count·uPIT / Kienegger=order≥3이지만 guided 1-target / DeepASA=count는
하지만 OOP hard-slot)은 그대로 유효하다. 아래는 **그 조사에서 빠져 있던 축**만 다룬다.

---

## 1. 새로 발견된 논문 (기존 두 원고 어느 쪽도 인용하지 않는 것 위주)

### 1.1 v2 축 — 학습 쿼리 + 미지 개수 (가장 위험한 구역)

| # | 논문 | 한 줄 | 겹침 |
|---|---|---|---|
| P1 | **Boosting Unknown-Number Speaker Separation with Transformer Decoder-Based Attractor (SepTDA)** — Lee, Choi, Kim, Wang, Watanabe, **ICASSP 2024**, arXiv:2401.12473 | "고정된 작은 수의 **학습 speaker query**"를 transformer decoder에 넣어 attractor를 만들고, FiLM으로 mixture embedding에 speaker 축을 세워 미지 개수 화자를 분리. 개수 정확도는 4–5화자에서 저조하다고 스스로 보고. | **v2 (a)에 high.** v2의 "고정 query 집합이 존재확률과 stem을 낸다"는 뼈대가 여기 이미 있다. 차이는 (i) 매칭이 Hungarian이 아니라 attractor+PIT, (ii) 단일채널 음성, 방향/궤적 출력 없음, (iii) HOA 아님. **인용 없이 제출하면 리뷰어가 "이건 SepTDA 아니냐"로 시작한다.** |
| P2 | **Attractor-Based Speech Separation of Multiple Utterances by Unknown Number of Speakers** — arXiv:2505.16607 (2025) | EDA 계열 attractor를 다발화 장면으로 확장, 개수 미지 분리 + 발화 연결. | v2 (a)에 medium. 시간축 연속성을 슬롯에 묶는다는 점이 v2의 "query가 궤적 전체를 담당"과 유사하나, 공간·방향 축이 전혀 없다. |
| P3 | **Speech Separation for an Unknown Number of Speakers Using Transformers with Encoder-Decoder Attractors** — Chetupalli & Habets, Interspeech 2022 | EDA를 분리에 처음 붙인 계보의 원점. | v2 (a)에 medium. "존재 여부를 슬롯별 확률로 낸다"의 오디오 쪽 조상. |
| P4 | **Multi-Decoder DPRNN: High Accuracy Source Counting and Separation** — arXiv:2011.12022 (ICML WS 2020 / ICASSP 계열) | count head가 개수를 고르고 개수별 디코더가 분리. "세고 나서 분리"의 대표. | v2 (b)에 medium. v2의 "set cost가 사는 것은 counting/selection이지 separation이 아니다"라는 **주장의 대조군**으로 정확히 이 계열이 필요하다. |
| P5 | **Learning-based Robust Speaker Counting and Separation with the Aid of Spatial Coherence** — EURASIP JASMP 2023, arXiv:2303.06867 | **다채널** 공간 coherence로 화자 수 세기 + 분리 동시. | v2 (a)(b)에 medium-high. "공간 정보로 개수를 센다"가 이미 있다. v2 차별점은 HOA order 3 + 궤적 + Hungarian으로 좁혀진다. |
| P6 | **The Cone of Silence: Speech Separation by Localization** — Jenrungrot et al., NeurIPS 2020, arXiv:2010.06007 | 각도 이분탐색으로 소스를 **세면서** 분리, 위치와 분리를 한 절차로. | v2 (b)·v1 (b)에 medium. "localization이 counting을 겸한다"의 고전. v2가 "선택이 병목"이라 말할 때 반드시 옆에 놓여야 한다. |
| P7 | **DCASE 2026 Challenge Task 4: Spatial Semantic Segmentation of Sound Scenes (S5)** — arXiv:2604.00776 | FOA 입력, 클래스 다중·무타겟 허용 → 개수 불확정 분리 + 라벨. | v2 (a)에 low-medium. 궤적/방향 없음, FOA. 그러나 "개수 불확정 공간 분리"의 커뮤니티 벤치마크라 무시하면 scope 질문을 받는다. |

### 1.2 v1 축 — 로버스트 가중치 / 소프트 연관

| # | 논문 | 한 줄 | 겹침 |
|---|---|---|---|
| P8 | **Robust and Sparse M-Estimation of DOA** — Ollila et al., Signal Processing 2024, arXiv:2301.06213 | CES 분포 가정 하에 M-추정으로 DOA를 **추정**(heavy tail·outlier·미지 상관에 강건). | v1 (a)에 **low-medium, 그러나 위험한 low.** M-estimator가 DOA 문헌에 이미 있다 → 리뷰어가 "로버스트 M-추정이 DOA에서 새롭냐"고 물을 근거. 차이는 결정적: 이들은 **프레임 내 각도 추정**에 쓰고, v1은 **프레임 간 연관(association)**에 쓴다. 이 구분을 문장으로 못 박아야 한다. |
| P9 | **A novel Cauchy score function based DOA estimation method under alpha-stable noise** — Signal Processing 2017 | p-MUSIC의 비용함수를 Cauchy score로 교체. | v1 (a)에 low-medium. **"Cauchy + DOA"라는 문자열 조합이 이미 존재**한다는 사실 자체가 위험. 역시 추정 vs 연관의 구분으로 방어. |
| P10 | **A TLS-Motivated Non-Iterative Robust Square-Root Cubature Kalman Filter for Bearings-Only Tracking** — Sensors 26(11):3605, 2026 | M-추정을 등가 가중(equivalent weighting)으로 SCKF에 넣어, 3구간 가중함수로 중간 outlier는 down-weight, 극단은 완전 배제. 비반복이라 표준 SCKF와 비용 동일. | v1 (a)에 **high — 가장 위험한 단일 논문.** "각도 측정 추적에서 하드 게이트를 M-추정 가중으로 바꾸면 추가 비용 없이 좋아진다"는 v1의 메커니즘 주장과 사실상 동형이다. 도메인(수중/표적 vs 음향 de-rendering)과 평가축(위치 MSE vs 분리 dB)이 다를 뿐. **반드시 인용하고, "우리 기여는 이 대체가 분리 dB로 얼마인가의 측정"이라는 v1의 현재 프레이밍으로 방어해야 한다.** |
| P11 | **Feedback M-estimation based robust cubature Kalman filter (FMR-CKF) for single-sensor DOA tracking** — Sensors 2016 (PMC4883320) | M-추정 가중을 DOA 추적 필터 안에 피드백으로. | v1 (a)에 medium-high. P10과 같은 계보의 더 오래된 판본. "DOA 추적 + M-추정"이 10년 전부터 있었다는 증거. |
| P12 | **NTF of Spectral and Spatial Features for Tracking and Separation of Moving Sound Sources in Spherical Harmonic Domain** — Guzik & Kowalczyk, **Interspeech 2022** | 구면조화 영역에서 이동 소스를 **추적하면서 분리**, 공간 특징의 시간 연속성을 smoothness로 강제. | v1 (c)·v2 (c)에 **high.** "SH 영역에서 이동 소스의 추적과 분리를 한 문제로 푼다"는 v1/v2 두 원고의 문제 설정과 정면으로 겹치는 유일한 선행연구다. **양쪽 원고 모두 인용 없음 = 가장 큰 누락.** 차이: FOA 중심, 개수 기지, 비학습 NTF, 궤적을 명시적 출력물로 평가하지 않음. |
| P13 | **On Ambisonic Source Separation with Spatially Informed NTF** — Guzik & Kowalczyk, **TASLP 32:3238–3255, 2024**, arXiv:2501.10305 | DOA 사전지식을 넣은 앰비소닉 NTF 분리, 2/4/6 소스, 주로 FOA, 개수 기지, 이동 미대응. | v1 (c)·v2 (c)에 medium-high. P12의 저널판 확장. 앰비소닉 분리의 최신 고전 신호처리 기준선. |
| P14 | **Position tracking of a varying number of sound sources with sliding PIT** — Diaz-Guerra et al., EUSIPCO 2023 | 개수 변동 소스의 위치 추적을 sliding PIT로. | v1이 **이미 인용** (`diazguerra2023`). 유지. |
| P15 | **Integrated PDA (IPDA)** — Musicki et al. 1994 | 존재확률 재귀. | v1이 **이미 인용**. v1 (b)의 핵심 조상이며 원고가 정직하게 "deterministic single-hypothesis form"이라 밝힌 상태 — 좋다. |
| P16 | **Preregistration: Practical Considerations for Speech, Language, and Hearing Research** — Kirby et al., JSLHR 66(6), 2023 | 음성·청각 분야 사전등록 실무 튜토리얼. | v1 (d)에 참조로 유용. 사전등록 자체는 v1의 기여로 주장되지 않으므로 리스크 없음. 오히려 인용하면 "관행을 따랐다"는 신호가 된다. |

### 1.3 확인했으나 겹치지 않는 것

- **RTP-DETR 등 soft-assignment DETR 변형**: 비전 쪽. v2가 Hungarian을 쓰는 것 자체는 표준, 참신성 주장 아님 — 문제없음.
- **ReZero / LocSelect / SSDQ / SoundSculpt**: 전부 query가 **입력**(영역·텍스트·참조음성). v2의 query는 학습된 슬롯. 겹침 low. `soundsculpt2025`는 v1이 이미 인용.
- **HARP / PAN-AR / 6DoF / Motus**: 전부 정적 SRIR. 이동 소스 HOA **실측** 코퍼스는 Kienegger의 6클립 외 여전히 없음.
- **DynFOA / ASAudio survey**: 생성·서베이 쪽. 인용 불필요.

---

## 2. 주장별 참신성 판정

### v1

| 주장 | 판정 | 근거 |
|---|---|---|
| (a) 하드 각도 게이트 → Cauchy IRLS 가중 | **참신성 낮음 (메커니즘), 측정은 참신** | P10/P11이 각도 추적 필터에서 M-추정 등가가중으로 하드 결정을 대체하는 동일 아이디어를 이미 실행. **원고가 이미 "the mechanisms are all known … the novelty is the measurement"라고 선언한 것이 최선의 방어이며, 실제로 유효하다.** 다만 P10/P11을 인용하지 않으면 그 선언이 공허해 보인다. |
| (b) 같은 가중을 존재질량으로 재사용해 blind counting | **중간** | IPDA(P15)·Bernoulli 필터가 존재확률의 원조. "하나의 가중을 링크와 카운트 두 곳에 쓴다"는 **재사용의 경제성**은 문헌에서 명시적으로 주장된 예를 찾지 못함 → 좁은 의미에서 새롭다. 단 이는 "우아함" 주장이지 "성능" 주장이 아니며, 원고도 그렇게 쓰고 있다(H1 실패 명시). |
| (c) HOA de-rendering: 여러 이동 소스의 dry stem + 궤적 | **중간-높음** | P12/P13(Guzik)이 SH 영역 이동 소스 추적+분리를 이미 함 → "아무도 안 했다"는 못 쓴다. 살아남는 것은 **order 5 + 실제 프로덕션 stem 렌더링 + 개수 미지**의 조합. |
| (d) 사전등록 평가 관행 | **관행이지 기여 아님** | 원고도 기여로 세지 않음. 유지. |

**"Cauchy/Huber 소프트 가중을 DoA 트랙 연관에 쓰고 PDA/JPDA와 붙여본 선행연구가 있는가?"**
→ **정확히 그 조합은 찾지 못했다.** M-추정은 필터 갱신(P10/P11)이나 각도 추정(P8/P9)에 들어갔고,
소프트 연관은 PDA/JPDA/PHD로 갔다. **둘을 같은 자리에 놓고 JPDA와 대조한 것은 v1이 처음으로 보인다.**
그리고 v1은 그 대조에서 **동률**이라고 정직하게 보고한다 — 이것이 참신성의 근거이자 동시에 최대 약점.

**"one weight for linking and counting"은 새로운가?** → 문구·프레이밍으로는 새롭다. 구성요소는 전부 기존.

### v2

| 주장 | 판정 | 근거 |
|---|---|---|
| (a) DETR식 set prediction으로 미지 개수 이동 소스 분리 + 방향 + 개수 | **중간, 하락 위험** | SepTDA(P1)가 이미 "학습 query로 미지 개수 분리"를 ICASSP 2024에 실었다. DeepASA는 count까지. **남는 것은 (i) 진짜 bipartite Hungarian, (ii) order-3 HOA, (iii) stem+각도+존재를 하나의 cost에 넣음 — 조합적 참신성.** 요소 단위로는 전부 선점됨. |
| (b) set cost가 사는 것은 counting/selection이지 separation이 아니다 | **높음** | uPIT vs set cost를 같은 코퍼스에서 분해해 보인 예를 찾지 못함. **v2에서 가장 방어력 있는 기여.** 단 P4(Multi-Decoder DPRNN)·P5를 대조로 언급해야 설득력이 산다. |
| (c) 궤적 있는 HOA 다중소스 분리 | **중간** | Kienegger(order≥3, guided 1-target), MFTS(FOA, 궤적 출력), Guzik(SH 이동 추적+분리)이 각각 한 축씩 선점. 조합만 남음. |

**"2025–2026에 DETR식 set prediction으로 카운팅까지 하는 분리 논문이 있는가?"**
→ **정확히 Hungarian bipartite로 하는 것은 못 찾았다.** 가장 가까운 것은 SepTDA(학습 query + attractor,
2024)와 DeepASA(J+1 슬롯, 2025). **HOA에서 하는 것은 없다.**

---

## 3. Cite-or-die (원고당 ≤5)

### v1 — 추가 필수 3건 (+선택 2)

```bibtex
@inproceedings{guzik2022ntf,
  title     = {{NTF} of spectral and spatial features for tracking and separation
               of moving sound sources in spherical harmonic domain},
  author    = {Guzik, Mateusz and Kowalczyk, Konrad},
  booktitle = {Proc. Interspeech},
  pages     = {256--260},
  year      = {2022}
}

@article{ollila2024mdoa,
  title   = {Robust and sparse {M}-estimation of {DOA}},
  author  = {Ollila, Esa and Mecklenbr{\"a}uker, Christoph F. and Gerstoft, Peter},
  journal = {Signal Processing},
  volume  = {220},
  pages   = {109461},
  year    = {2024}
}

@article{yin2026rsckf,
  title   = {A {TLS}-motivated non-iterative robust square-root cubature {K}alman
             filter for bearings-only tracking},
  journal = {Sensors},
  volume  = {26},
  number  = {11},
  pages   = {3605},
  year    = {2026}
}
```

선택(자리가 나면): `guzik2024ntf` (TASLP 32:3238–3255, arXiv:2501.10305),
`jenrungrot2020cone` (Cone of Silence, NeurIPS 2020, arXiv:2010.06007).

**왜 이 셋인가**: guzik2022 = 문제 설정의 가장 가까운 선행(누락 시 치명), ollila2024 = "M-추정은 DOA에
이미 있다"는 리뷰어 반문을 선제 차단, yin2026 = "하드 게이트→M-추정 가중"이라는 v1 메커니즘의
동형 선례. 셋을 인용하면서 "우리 기여는 이 대체가 **분리 dB**로 얼마인지의 측정"이라고 유지하면,
현재 원고의 정직한 프레이밍이 오히려 강해진다.

### v2 — 추가 필수 3건 (+선택 2)

```bibtex
@inproceedings{lee2024septda,
  title     = {Boosting unknown-number speaker separation with transformer
               decoder-based attractor},
  author    = {Lee, Younglo and Choi, Shukjae and Kim, Byeong-Yeol and
               Wang, Zhong-Qiu and Watanabe, Shinji},
  booktitle = {Proc. IEEE ICASSP},
  pages     = {446--450},
  year      = {2024}
}

@inproceedings{nachmani2020multidecoder,
  title     = {Multi-decoder {DPRNN}: Source separation for variable number of speakers},
  author    = {Zhu, Junzhe and Yeh, Raymond A. and Hasegawa-Johnson, Mark},
  booktitle = {Proc. IEEE ICASSP},
  year      = {2021}
}

@inproceedings{guzik2022ntf,
  title     = {{NTF} of spectral and spatial features for tracking and separation
               of moving sound sources in spherical harmonic domain},
  author    = {Guzik, Mateusz and Kowalczyk, Konrad},
  booktitle = {Proc. Interspeech},
  pages     = {256--260},
  year      = {2022}
}
```

선택: `chetupalli2022eda` (Interspeech 2022, EDA 분리), `dcase2026task4` (arXiv:2604.00776).

**왜 이 셋인가**: SepTDA는 v2의 구조적 최근접 선행이며 미인용 시 desk-level 반박 사유.
Multi-Decoder DPRNN은 "세고 나서 분리" 대조군으로 (b) 주장을 성립시키는 데 필요.
Guzik은 v1과 동일한 이유.

---

## 4. 프레이밍 조정 제안 (새 실험 불필요, 각 1–2문장)

**v1 — Related work 또는 Introduction 3문단.**
> "Robust M-estimators already appear in this literature, but on the other side of the
> association step: inside the angle estimate itself \[ollila2024mdoa\] and inside the
> filter update for bearings-only tracks \[yin2026rsckf\]. We place the same weight on the
> *link*, and ask what that placement is worth in separation decibels."

이 두 문장이 P8/P10을 인용하면서 동시에 차별점을 못 박는다. 현재 원고의 "the novelty is the
measurement" 선언과 정확히 맞물린다.

**v1 — Introduction 1문단 끝(neighbouring work 나열 뒤).**
> "\[guzik2022ntf\] tracks and separates moving sources in the spherical harmonic domain,
> but with a known count, no trajectory output, and first-order material."

**v2 — Related work, 세 시스템 나열 앞에.**
> "Learned queries for an unknown number of sources are not new: SepTDA \[lee2024septda\]
> generates one attractor per query and separates without knowing the count. What is new
> here is that a single bipartite cost over stem, direction and existence decides the count,
> the link and the assignment at once, on third-order ambisonics."

**v2 — Contribution 문단.**
> "Our comparison against a count-then-separate pipeline \[nachmani2020multidecoder\] and
> against uPIT isolates what the set cost buys: selection, not separation."

이 문장은 v2의 가장 강한 기여(§2 (b))를 명시적 contribution으로 승격시킨다. 현재는 결과 절에
묻혀 있다.

---

## 5. 게재확률 추정 (ICASSP 2027, single-anonymous, 전체 수락률 ~45–50%)

### v1: **40–45%** (전체 평균보다 약간 아래)

**유리**: 정직성이 예외적으로 높다(9개 중 4개 가설 실패를 본문에 인쇄), 사전등록,
블록 부트스트랩, JPDA 동률을 스스로 보고. 메커니즘이 단순하고 재현 가능. 서술 품질 높음.

**리뷰어가 리젝을 걸 지점 (가능성 순)**:
1. **"JPDA와 동률이면 기여가 무엇인가."** 원고는 "cost, not accuracy"라 답하지만, ICASSP
   리뷰어는 계산비용 절감을 별도 측정으로 요구할 가능성이 높다. 현재 비용 우위가 정량표로
   제시되는지 확인 필요 — 없으면 이것이 단독 리젝 사유가 될 수 있다.
2. **코퍼스 1종.** 한 프로덕션 멀티트랙, scene-disjoint 분할, 렌더링(녹음 아님). "one corpus,
   one timeline"은 3점대 리뷰의 단골 사유. STARSS23 sign check가 있으나 first-order 성격.
3. **"메커니즘이 전부 알려져 있다"는 자백.** 정직하지만 리뷰어에게 novelty 점수를 깎을 명분을
   직접 준다. §4의 두 문장이 이를 "배치의 참신성"으로 재구성해 준다.
4. (부차) +1.14 dB의 실효 크기와 버스트성 — 19/160 윈도가 이득을 나른다는 진단은 강점이지만
   "그럼 나머지 141 윈도에서는 왜 쓰는가"를 물을 수 있다.

### v2: **35–42%** (v1보다 낮음)

**유리**: +7.23 dB는 큰 수치이고 disjoint 두 번째 read(+6.22)로 뒷받침. "set cost가 사는 것은
selection"이라는 분해는 진짜 통찰. HOA order 3 + 미지 개수 + Hungarian 조합은 실제로 비어 있다.

**리뷰어가 리젝을 걸 지점 (가능성 순)**:
1. **베이스라인이 자기 companion 논문 하나뿐.** `classic`은 저자 자신의 v1 체인이다. SepTDA류
   학습 베이스라인도, Guzik류 앰비소닉 NTF도, TF-GridNet+PIT 같은 표준 다채널 분리도 없이
   "+7.23 dB"를 주장하면 **"약한 베이스라인 대비 큰 수치"**로 읽힌다. 이것이 v2의 최대 리스크다.
2. **핵심 기여가 자기 주장에 의해 부정됨.** 개수는 3-소스 윈도에서 37% 정확도, 방향은 front end
   대비 5배 나쁨(23.1° vs 4.25°). 제목이 "Counting, Linking and Separating at Once"인데 세 축 중
   둘이 약하다. 리뷰어가 제목과 결과의 불일치를 직접 지적할 확률이 높다.
3. **참신성이 조합적**. SepTDA·DeepASA·MFTS·Kienegger를 앞에 놓고 나면 남는 것이 "조합 + HOA
   order 3"으로 좁아진다. §4의 Related work 문장이 없으면 "DETR을 오디오에 적용" 수준으로 읽힌다.
4. (부차) 모델 1개, GPU 1개, seed 2개 — 원고가 스스로 밝힌 대로.

**동시 투고 리스크**: 두 원고가 같은 코퍼스·같은 split을 쓰고 서로를 인용한다. single-anonymous라
같은 리뷰어에게 배정될 수 있다. 현재 두 원고 모두 companion 관계와 split 위생을 명시하고 있어
이 처리는 적절하다 — 유지할 것. 다만 v2가 v1을 유일 베이스라인으로 쓰는 구조는 **두 논문이
함께 평가될 때 더 취약해진다**(자기참조 순환으로 보임).

### 한 줄 권고

- **v1**: JPDA 대비 계산비용을 숫자 한 줄로 표에 넣을 수 있으면 확률이 5%p 오른다. §4 두 문장 + 인용 3건은 저비용 순이득.
- **v2**: 새 실험 없이 올릴 수 있는 최대치는 **제목/초록의 무게중심을 "counting·linking"에서 "separation과 selection의 분리"로 옮기는 것**이다. 현재 제목은 원고가 스스로 반증한 두 축을 광고한다.

---

## 6. 미해결

- SepTDA 전문(loss가 PIT인지, 존재 헤드가 있는지)은 초록 수준까지만 확인. v2 §2 문장을 쓰기 전에
  arXiv:2401.12473 PDF 4절을 직접 확인 권고. "attractor + FiLM + triple-path"까지는 확실.
- P10(Sensors 2026)의 저자명 미확인 — bibtex의 `yin2026rsckf` 키와 author 필드를 DOI
  10.3390/s26113605에서 채워야 한다.
- IWAENC 2026 Kienegger 최종 페이지 번호 미확정(arXiv:2607.04471만 확인).

---

## 7. 검증된 bibtex (2026-09-09)

모든 항목은 arXiv abs 페이지, PDF 본문, ISCA archive, IEEE Xplore, ScienceDirect/PubMed/PMC 중 최소 1건의
1차 출처로 직접 확인했다. 확인 불가 필드는 `UNVERIFIED`로 표시.

### (1) SepTDA

```bibtex
@inproceedings{lee2024septda,
  author    = {Lee, Younglo and Choi, Shukjae and Kim, Byeong-Yeol and Wang, Zhong-Qiu and Watanabe, Shinji},
  title     = {Boosting Unknown-Number Speaker Separation with Transformer Decoder-Based Attractor},
  booktitle = {Proc. ICASSP},
  year      = {2024},
  note      = {arXiv:2401.12473}
}
```
출처: arXiv:2401.12473 abs 페이지 + PDF 본문(저자·제목·venue 확인). 소속: 42dot Inc. (1저자~3저자), CMU LTI (4~5저자).

**SepTDA 3문장 요약 (PDF §2.2.2, §2.4, §3.1 직접 확인)**:
학습 손실은 utterance-level PIT 기반 SI-SDR 재구성 손실(triple-path 블록 N개 출력 평균, 식 11)과
어트랙터 존재 확률에 대한 이진 교차엔트로피 손실(식 12)의 합이며, PIT는 출력 소스 간 순서에만
적용되고 존재 헤드 자체는 순서와 무관하게 학습된다. 존재/정지 헤드는 명시적으로 있다 — C+1개의
쿼리 중 마지막 (C+1)번째 어트랙터가 "화자 비존재"를 나타내도록 학습되고, 각 어트랙터의 존재
확률(logit을 선형층+시그모이드로 산출)이 0.5를 넘으면 해당 화자가 존재한다고 카운트한다(추론 시
개수 결정 방식, §3.3). 입력은 단일 채널(monaural) 시간영역 파형만 사용하며 공간/다채널 정보는
전혀 쓰지 않는다 — WSJ0-{2,3,4,5}mix 벤치마크(8kHz, single-channel 시뮬레이션 믹스)로만 학습·평가한다.

### (2) Multi-Decoder DPRNN

```bibtex
@inproceedings{zhu2021multidecoder,
  author    = {Zhu, Junzhe and Yeh, Raymond A. and Hasegawa-Johnson, Mark},
  title     = {Multi-Decoder DPRNN: Source Separation for Variable Number of Speakers},
  booktitle = {Proc. ICASSP},
  year      = {2021},
  pages     = {3420--3424},
  note      = {arXiv:2011.12022}
}
```
확인: 저자 3인 확정(Junzhe Zhu, Raymond A. Yeh, Mark Hasegawa-Johnson) — arXiv abs 페이지 및 SepTDA
논문 자체 참고문헌 [25]에서 동일 저자·venue·페이지(pp. 3420–3424) 재확인. arXiv 제출본 제목은
"Multi-Decoder DPRNN: High Accuracy Source Counting and Separation"이나, **정식 게재본(ICASSP 2021)
제목은 "Multi-Decoder DPRNN: Source Separation for Variable Number of Speakers"** — SepTDA 논문
[25]과 Semantic Scholar 양쪽에서 이 게재본 제목을 확인. arXiv 프리프린트 제목과 다르므로 인용 시
게재본 제목 사용 권장.

### (3) Guzik & Kowalczyk, Interspeech 2022

```bibtex
@inproceedings{guzik2022ntf,
  author    = {Guzik, Mateusz and Kowalczyk, Konrad},
  title     = {{NTF} of Spectral and Spatial Features for Tracking and Separation of Moving Sound Sources in Spherical Harmonic Domain},
  booktitle = {Proc. Interspeech},
  year      = {2022},
  pages     = {261--265},
  doi       = {10.21437/Interspeech.2022-10526}
}
```
출처: ISCA Archive 항목 페이지(www.isca-archive.org/interspeech_2022/guzik22_interspeech.html), pages 261–265, DOI 확인.

### (4) Guzik & Kowalczyk, TASLP 2024

```bibtex
@article{guzik2024ambisonic,
  author  = {Guzik, Mateusz and Kowalczyk, Konrad},
  title   = {On Ambisonic Source Separation With Spatially Informed Non-Negative Tensor Factorization},
  journal = {IEEE/ACM Transactions on Audio, Speech, and Language Processing},
  volume  = {32},
  pages   = {3238--3255},
  year    = {2024},
  doi     = {10.1109/TASLP.2024.3399618}
}
```
출처: IEEE Xplore document/10528859 + arXiv:2501.10305(같은 저자 후속/companion, 검색 결과에 병기) 교차확인.
Volume 32, pp. 3238–3255, Jun. 2024, DOI 10.1109/TASLP.2024.3399618 확인.

### (5) Ollila, Mecklenbräuker, Gerstoft — Robust and Sparse M-Estimation of DOA

```bibtex
@article{mecklenbrauker2024robust,
  author  = {Mecklenbr{\"a}uker, Christoph F. and Gerstoft, Peter and Ollila, Esa and Park, Yongsung},
  title   = {Robust and Sparse {M}-Estimation of {DOA}},
  journal = {Signal Processing},
  volume  = {220},
  pages   = {109461},
  year    = {2024},
  doi     = {10.1016/j.sigpro.2024.109461},
  note    = {arXiv:2301.06213}
}
```
**주의**: 요청 문구의 저자 순서(Ollila, Mecklenbräuker, Gerstoft)와 실제 게재 논문/arXiv 저자 순서가
다르다 — 확인된 정식 저자 순서는 **Mecklenbräuker, Gerstoft, Ollila, Park**(4인, arXiv abs 페이지에서
직접 확인). Yongsung Park가 4번째 저자로 포함된다. Volume 220, article 109461, DOI 10.1016/j.sigpro.2024.109461.
"volume/article number"는 확정: vol. 220, article no. 109461 (2024년 7월호).

### (6) Sensors 2026, 26(11):3605 — TLS-motivated RSCKF

```bibtex
@article{li2026tls,
  author  = {Li, Chaoqi and Wu, Hao and Zeng, Guoxu and Yang, Minbo and Zhao, Yijie and Mehmood, Ali},
  title   = {A {TLS}-Motivated Non-Iterative Robust Square-Root Cubature Kalman Filter for Bearings-Only Tracking},
  journal = {Sensors},
  volume  = {26},
  number  = {11},
  pages   = {3605},
  year    = {2026},
  doi     = {10.3390/s26113605}
}
```
출처: PMC(PMC13258834), PubMed(42281117), MDPI DOI 10.3390/s26113605 교차확인. 저자 소속: Information and
Navigation College, Air Force Engineering University, Xi'an 710077, China. 게재일 2026-06-05.
이전 문서(§6 미해결)의 "저자명 미확인" 항목은 이번 검증으로 해소됨.

### (7) FMR-CKF — Feedback M-estimation based robust CKF, Sensors 2016

```bibtex
@article{wu2016feedback,
  author  = {Wu, Hao and Chen, Shuxin and Yang, Binfeng and Chen, Kun},
  title   = {Feedback Robust Cubature Kalman Filter for Target Tracking Using an Angle Sensor},
  journal = {Sensors},
  volume  = {16},
  number  = {5},
  pages   = {629},
  year    = {2016},
  doi     = {10.3390/s16050629}
}
```
**주의**: 요청 문구의 제목("Feedback M-estimation based robust cubature Kalman filter for single-sensor
DOA tracking")은 논문 실제 제목과 다르다. 확인된 정식 제목은 **"Feedback Robust Cubature Kalman
Filter for Target Tracking Using an Angle Sensor"**(PMC4883320, PubMed 27171081, MDPI
1424-8220/16/5/629에서 확인). 본문은 FMR-CKF(feedback M-estimation based robust CKF)라는 약어를
쓰지만 논문 제목 자체에는 "M-estimation"이나 "DOA"라는 단어가 없다 — 인용 시 정식 제목 사용 권장.
저자 4인(Hao Wu, Shuxin Chen, Binfeng Yang, Kun Chen), 소속 Air Force Engineering University, Xi'an.
Volume 16, Issue 5, article 629, 2016-05-09 게재. DOI는 MDPI 표준 패턴(10.3390/s16050629)으로 유추한
것으로, MDPI 페이지에서 직접 doi 필드를 재확인 권장(UNVERIFIED: DOI 필드 자체는 이번 검색 결과 텍스트에
명시적으로 나타나지 않았으며 표준 넘버링 패턴에서 재구성함).
