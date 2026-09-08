# AMBISONIC-DML — 출처·수신 상태·트랩

**S0 데이터 게이트의 진실원천.** 최종 갱신 2026-08-05 18:0x.

## 출처

- Drive 폴더 **`1wLmoDqqYOStCFt_WTny7jSUxrBjV5C56`**
  (`https://drive.google.com/drive/folders/1wLmoDqqYOStCFt_WTny7jSUxrBjV5C56`)
- 로컬 수신 위치 `~/amb_dataset/dml_download/` (저장소 밖 — 오디오는 커밋하지 않는다)
- **파일 1006개의 개별 Drive ID가 `_filelist.json`에 이미 열거돼 있다.** 폴더 재탐색은 불필요하고,
  재시도는 누락분만 골라서 하면 된다.
- 서버에는 궤적 CSV 120개뿐이었고 **오디오는 Drive에만 있다** (`../../DATA_AUDIT_20260804.md`).

> **수신 후 실측 감사는 [`DML_RECEIVED.md`](DML_RECEIVED.md)가 진실원천이다** — 무결성
> ok 839/corrupt 0, PRE_PROCESSED 120 씬 완전, 부재는 **23개**(30이 아니다).

## 수신 상태 (2026-08-14) — **티어1 완료**

| | |
|---|---|
| rclone 티어1 | **267.9 GiB / 480 파일 전송 완료**, 16h19m, 최종 오류 0 |
| `dml_place.py` | 599개 배치 완료, not-staged 0 |
| 무결성 전수 | `~/amb_dataset/logs/inventory_hash_20260814.txt` (848개) |
| 부재 30개 | 복구 경로 없음 — held-out은 쌍 온전한 씬만 |
| 티어2 (RAW) | 보류 |

로그의 ERROR 35건은 **첫 시도의 multi-thread 실패**이고 재시도(Attempt 2/3)에서 전부 회수됐다.

## (이력) 수신 상태 (2026-08-05 측정)

```
mmhoa/hoa_derender$ python tools/dml_inventory.py            # 인벤토리
mmhoa/hoa_derender$ python tools/dml_inventory.py --hash     # 무결성 전수
```

| | |
|---|---|
| 매니페스트 | 1006 |
| **수신 완료** | **249** (46 GB) |
| **누락** | **757** — refined wav 361, raw wav 121 포함 |
| 0바이트 | 0 |
| **무결성** | **ok 243 / corrupt 0** (체크섬 있는 것 전수) |
| 체크섬 미커버 | 6 (`03.CODE/*.py`, `MANIFEST.txt` — SHA256SUMS에 없음) |

**받은 것은 전부 멀쩡하다. 문제는 오직 못 받은 757개다.**

## 뚫렸다 — 인증 접근으로 수신 중 (2026-08-09)

**쿼터는 익명 접근의 문제였고, 본인 계정 인증으로 사라진다.** `rclone`의 `gdrive:` 리모트가
이미 설정돼 있었고 토큰이 살아 있다. 다운로드가 막힘 없이 진행된다.

### ⚠ 출처가 바뀌었다

**위에 적힌 폴더 `1wLmoDqqYOStCFt_WTny7jSUxrBjV5C56`는 지금 비어 있다.** 접근 오류가 아니라
실제로 항목이 0개다. 데이터는 **공유 항목의 `AMBISONIC_DML`**로 재편성됐다:

```
ID   1K973oC-0-apIKE833qX2Seh_vSWWdc6E     (shared-with-me, 편집자 권한)
총량 585.4 GiB / 1594 객체              (매니페스트 1006보다 많다 — 매니페스트 외 파일 포함)
```

재편성본은 **매니페스트와 다른 규약**을 쓴다 (아래 "5번째 규약").

### 매칭 결과

누락 757개를 재편성본과 대조:

| | |
|---|---|
| Drive에서 찾음 | **727** (529.2 GiB) |
| **이 사본에 아예 없음** | **30** — 전부 `01.REFINED_DATA/DIALOGUE/ORIGINAL/hoa/*.wav` |
| 모호(1:다 매칭) | 0 |

**30개 부재는 미해결이다.** 원본 폴더가 비어 있으므로 다른 사본을 찾지 않는 한 복구 경로가 없다.

### 수신 순서 (디스크 여유 739 GB, 전량 529 GiB라 우선순위 필요)

| 티어 | 내용 | 크기 | 상태 |
|---|---|---|---|
| **1** | `01.REFINED_DATA`(dry/hoa 쌍 + sync_logs) + OSC/코드/메타 | 286.7 GiB / 599개 | **수신 중** |
| 2 | `02.RAW_DATA`의 HOA Render 원본 | 242.4 GiB / 128개 | 보류 |

held-out 평가에 필요한 것은 티어 1이 전부다. 티어 2는 필요해지면 받는다.

```
rclone copy gdrive: ~/amb_dataset/dml_stage \
  --drive-root-folder-id 1K973oC-0-apIKE833qX2Seh_vSWWdc6E \
  --files-from <scratch>/tier1_files.txt --transfers 4 --checkers 8 \
  --drive-chunk-size 64M --multi-thread-streams 0 \
  --log-file ~/amb_dataset/rclone_tier1.log --log-level INFO --stats 120s
python tools/dml_place.py --map ~/amb_dataset/tier1_map.json   # 스테이징 → 매니페스트 경로
python tools/dml_inventory.py --hash                            # 무결성 전수
```

매핑 파일 `~/amb_dataset/tier{1,2}_map.json`, Drive 트리 스냅샷 `~/amb_dataset/drive_tree.json`.

### 트랩 3개 (전부 실제로 물렸다)

1. **`--multi-thread-streams`를 켜지 마라.** `chtimes ... .partial: no such file or directory`와
   `corrupted on transfer: sizes differ`로 파일을 잃는다. `0`으로 끈다.
2. **`nohup ... & echo $!`는 rclone의 PID가 아니다** — 래퍼 셸의 PID다. 그걸로 `kill`하면
   rclone은 살아남는다. 이렇게 **3개가 동시에 같은 스테이징에 쓰면서 서로의 `.partial`을
   지웠고**, 속도가 5 → 0.43 MiB/s로 무너졌다. 스로틀로 오진하기 딱 좋다.
   반드시 `ps -eo pid,cmd | grep "[r]clone copy"`로 실제 PID를 확인하고 죽여라.
3. **병렬을 올리면 빨라지지 않는다.** `--transfers 16`은 4보다 느렸다.

**속도: 단일 프로세스 ~4.8 MiB/s, 티어 1 ETA 15–20시간.** rclone이 공유 client_id를 쓰고 있고
(경고 문구대로 2026년 중 폐기 예정) 이게 강하게 rate-limit된다. **자체 client_id 발급이 유일한
큰 레버**이고, 브라우저 작업이라 사용자만 할 수 있다: https://rclone.org/drive/#making-your-own-client-id

## (이력) 왜 막혔었는가

757개 전부 동일 사유:

```
Too many users have viewed or downloaded this file recently.
```

이건 네트워크 장애도 권한 오류도 아니고, **익명 접근에 걸리는 Google Drive의 파일별 다운로드
쿼터**다. 재프로브(약 1.7시간 뒤)에도 그대로 막혀 있었다.

`~/amb_dataset/dml_download/fetch.py`가 상황을 악화시켰다: 재시도 4회를 5–15초 간격으로 전부
소진한 뒤 **영구 FAIL로 기록**한다. 쿼터는 시간 단위로 풀리는데 초 단위로 재시도한 것이다.

**해법은 인증된 접근이다.** 본인 Google 계정(rclone OAuth)으로 접근하면 이 쿼터는 적용되지
않는다(폴더가 본인/연구실 소유인 경우). OAuth 로그인은 브라우저가 필요해 사용자만 수행 가능.

## 트랩: 경로 규약이 **5종**으로 엇갈린다

`dml_inventory.norm()`이 3종을 화해시키고, 재편성본이 2종을 더 추가했다.
추가분은 `tools/dml_place.py: canon()`이 처리한다 — **디렉터리 세그먼트에서만** 숫자 접두사를
떼고 소문자화한다. 파일명에서 떼면 안 된다(정제 오디오가 `1.wav`, `10.wav`라서 신원이 지워진다).

| 소스 | 예시 |
|---|---|
| 재편성본 Drive | `02.RAW_DATA/dialogue/00 HOA Render/...`, `01.REFINED_DATA/dialogue/original/...` |

즉 같은 디렉터리가 `01.HOA_Render`(매니페스트) ↔ `00 HOA Render`(Drive)로 **숫자 접두사까지
다르다**. 대소문자·공백만 맞춰서는 안 붙는다.

같은 파일이 소스마다 다른 이름을 갖는다:

| 소스 | 예시 |
|---|---|
| `SHA256SUMS` | `01.REFINED_DATA/DIALOGUE/ORIGINAL_DATA/dry/1.wav` |
| Drive 트리(실제 디스크) | `01.REFINED DATA/DIALOGUE/ORIGINAL/dry/1.wav` |
| `MANIFEST.txt` | `02.RAW_DATA/...` (디스크는 `02.RAW DATA`) |

차이는 세 가지: 공백↔언더스코어, `ORIGINAL_DATA`↔`ORIGINAL` / `PRE-PROCESSED_DATA`↔`PRE_PROCESSED`,
그리고 오타 디렉터리 `01.HOA_Redner`↔`01.HOA_Render`.

**이것 때문에 `fetch.py --verify`가 멀쩡한 249개 트리에 `ok=0 missing=998`을 냈다 — 거짓 음성이다.**
데이터 손실로 오독하면 46 GB를 다시 받게 된다.

정규화 단일 권위는 **`tools/dml_inventory.py`의 `norm()`** 하나뿐이다. 다른 곳에서 경로 매핑을
재유도하지 않는다. 정규화 후 체크섬 커버리지는 993/1006이며, 남는 15건은 실제로 이름이 다른
파일(`-001`/`-002` 분할본, `rename.py`)이라 매칭 대상이 아니다.

## 재개 절차

1. 인증 설정 (사용자, 1회): `rclone config` → remote 이름 `gdrive`, type `drive`, 브라우저 OAuth
2. 누락 목록 생성: `python tools/dml_inventory.py --emit-missing` → `_refetch.json` (757건)
3. 누락분만 재개형 복사 (백오프 포함)
4. 전수 무결성: `python tools/dml_inventory.py --hash` → corrupt 0 확인
5. 그 다음 S0의 남은 항목: 36ch/48kHz 확인 + 궤적 CSV 120개 ↔ 오디오 길이 정합
