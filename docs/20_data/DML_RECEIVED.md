# DML 실측 — 무엇이 실제로 왔고 무엇을 쓸 수 있나 (B1, 2026-08-14)

**수신 후 실측 감사의 진실원천.** 출처·경로 규약·트랩은 [`DML.md`](DML.md), 수치 인용 규칙은
[`../30_results/NUMBERS.md`](../30_results/NUMBERS.md).

재현:

```
python3 tools/dml_inventory.py --hash          # 무결성 전수 (로그: ~/amb_dataset/logs/)
python3 tools/dml_audit_pairs.py               # 쌍·채널·길이·궤적 정합 → runs/dml_audit.json
```

## 1. 수신·무결성

| | |
|---|---|
| rclone 티어1 | 267.9 GiB / 480 파일, 16h19m, **최종 오류 0** (첫 시도의 multi-thread 실패 35건은 재시도에서 전량 회수) |
| `dml_place.py` | 599개 배치, not-staged 0 |
| 인벤토리 | 매니페스트 1006 중 **present 848 / missing 158**, 0바이트 0 |
| **무결성 전수** | **ok 839 / corrupt 0**. 체크섬 없는 9개(`03.CODE/*.py` 등)는 검증 불가 |

미수신 158개의 내역 (**전부 설명된다**):

| 미수신 | 개수 | 판정 |
|---|---|---|
| `02.RAW_DATA/*` (HOA Render + dry zip 2) | **128** | **티어2, 의도적 보류.** held-out 평가에 불필요 |
| `01.REFINED_DATA/DIALOGUE/ORIGINAL/hoa/*.wav` | **23** | 이 Drive 사본에 부재, 복구 경로 없음 |
| `01.REFINED_DATA/*/full mix/*.wav` | **5** | 씬 단위가 아닌 **전체 믹스** 파일 (KEMAR/FOA/HOA5) |
| `03.CODE/*.py` | 2 | 코드 2개 |

> **⚠ 정정: "30개 부재"는 다운로드 전 매칭 추정치였다.** 실측은 **23개**(전부
> `DIALOGUE/ORIGINAL/hoa`)이고, 나머지 5개는 `hoa/`가 아니라 `full mix/`다. 성질이 다르므로
> 하나로 묶어 세지 않는다.

## 2. 쌍·포맷 — **PRE_PROCESSED는 완전하다**

`tools/dml_audit_pairs.py` 전수 (씬 id = `dry/<id>.wav` ↔ `hoa/<id>.wav` ↔ `movements/<id>.csv`):

| 그룹 | dry | hoa | mov | dry+hoa | **삼중 완전** | hoa | dry | 길이 불일치 | 읽기 실패 |
|---|---|---|---|---|---|---|---|---|---|
| dialogue/original | 111 | 88 | 110 | 88 | 87 | 36ch/48k | 2ch/48k | **87** | 0 |
| **dialogue/pre_processed** | 110 | 110 | 110 | 110 | **110** | 36ch/48k | 2ch/48k | **0** | 0 |
| expedition/original | 10 | 10 | 10 | 10 | 10 | 36ch/48k | 2ch/48k | **10** | 0 |
| **expedition/pre_processed** | 10 | 10 | 10 | 10 | **10** | 36ch/48k | 2ch/48k | 3 | 0 |

**36ch / 48 kHz는 확인됐다** (S0 잔여 항목). 그리고 **dry는 2채널이다** — "dry stem"이 모노라는
가정은 틀렸다. 파이프라인이 모노를 기대하는 지점을 B2에서 확인해야 한다.

### 결정적 결과 — 23개 부재는 held-out을 막지 않는다

* **ORIGINAL은 쓸 수 없다.** dry와 hoa 길이가 **전 씬에서** 어긋난다(dialogue 중앙값 0.90초,
  expedition 0.99초; 비율 0.997 / 1.006). 궤적도 안 맞는다 — `mov_span − hoa_sec` 중앙값
  **−68.8초**(최대 −311.8초).
* **PRE_PROCESSED는 맞춰져 있다.** 길이 비율 정확히 1.000, `mov_span − hoa_sec` 중앙값
  **0.00초**. `sync logs`가 존재하는 이유가 이것이고, 정렬은 실제로 적용돼 있다.
* 부재 23개는 **전부 `DIALOGUE/ORIGINAL/hoa`** 안에 있다 ⇒ **우리가 쓸 분할과 겹치지 않는다.**

⇒ **held-out 평가 분할 = PRE_PROCESSED 120 씬** (dialogue 110 + expedition 10),
페어드 dry/HOA5 오디오 **약 4.4시간**(244.1 + 17.6분), 씬 길이 중앙값 ~100초.

## 3. 남은 흠 (숨기지 않는다)

| 흠 | 범위 | 조치 |
|---|---|---|
| expedition/pre_processed 3씬(id 2·3·6) 길이 0.99초 불일치 | 10 중 3 | 분할 투입 전 개별 확인, 안 맞으면 제외 |
| dialogue/pre_processed 8씬 궤적-오디오 span 차 >1초 (id 80–85 +14~19초, 37 −7.4초, 8 +3.7초) | 110 중 8 | span 차는 CSV의 캡처 구간이 짧/길다는 뜻일 뿐 오정렬의 증거는 아니다. B2에서 실제 정렬 확인 |
| dialogue/original 씬 100은 dry+hoa는 있으나 movement 없음 | ORIGINAL만 | ORIGINAL을 안 쓰므로 무관 |
| 체크섬 없는 9개 | 코드·매니페스트 | 검증 불가로 기록 |

## 4. 다음 (B2 / B3)

- **B2**: `spec_from_capture` 경로를 실제 dry stem으로 검증. 2채널 dry 처리 방침을 여기서 정한다.
- **B3**: 분할 파일 생성 — PRE_PROCESSED 120 씬, 위 3+8 씬은 확인 후 편입/제외.
- **B4**: headline(각도-vs-dB 괴리)이 실측에서도 재현되는가.
