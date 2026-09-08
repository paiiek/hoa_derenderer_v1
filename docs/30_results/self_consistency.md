# 재인코더 self-consistency 손실 — 구현하고 쟀고, **아무것도 사지 못했다** (2026-08-17)

계획 기여 ①의 마지막 미구현분(`docs/00_DECISIONS.md` D-1)이었다. 이제 미구현이 아니라
**측정된 음성 결과(NEGATIVE)**다.

## 무엇을 구현했나

- `model/separator.py`: 미분가능 재인코더 `reencode_stft` + `self_consistency_loss`.
  추정 스템 마스크 S와 추정 방향(az, el)으로 mix를 SN3D 규약으로 다시 인코딩하고,
  원 mix와의 잔차를 씬 단위 scale-invariant dB로 잰다.
- `tests/test_self_consistency.py`: 진짜 방향에서 −25 dB 이하, 한 소스를 60° 틀면
  +10 dB 이상 상승, 방향으로 유한 gradient 도달. 전체 스위트 95 passed.
- `tools/b5_finetune_real.py --sc-weight` (기본 0 = 기존 모든 런과 동일).

버그 하나를 같이 고쳤다: 테스트 픽스처가 **도(degree)를 라디안 자리에 넣고 있었다**.

## 어떻게 쟀나

`sc=0.1` / `sc=0.3` / `sc=0` 세 개를 **동일 프로토콜**로 실측 fine-tune(600 step,
`runs/joint_real_ft_sc01|sc03|sc00`), 그 다음 동일 test 평가:

```
tools/b4_real_eval.py --joint runs/joint_real_ft_scXX/last.pt \
  --mixing session --levels authored --classic-tracker gate --n 160 --side test
```

비교는 **믹스처 단위 짝지음**(`tools/sc_analyse.py`) — 중앙값 빼기 중앙값이 아니다.
기준선은 옛 headline 체크포인트가 아니라 **같은 코드·같은 val 조건에서 학습한 sc=0**이다.

## 결과

`sc=0.3`은 step 500에서 val이 NaN — **발산**. 폐기.

`sc=0.1 − sc=0` (n=160, 짝지음, 95% 부트스트랩 CI):

| 지표 | head_blind | oracle_ref | classic_cond |
|---|---|---|---|
| SI-SDR | **−0.02 dB** [−0.18, +0.10] | −0.10 [−0.13, −0.07] | −0.02 (참고: 팔 자체는 불변) |
| 각오차 | **+0.00°** [−0.24, +0.19] | — | +0.00 |
| SA-SDR | −0.01 [−0.05, +0.01] | −0.03 [−0.05, −0.01] | −0.00 |

절대 중앙값: head_blind **−2.33 dB**(sc=0.1) vs **−1.87 dB**(sc=0).

믹스처별로 각도는 최대 8.8°까지 움직인다(체크포인트가 실제로 달라졌다는 확인) —
그런데도 **중앙값 이동은 0이고 CI가 0을 감싼다**. 즉 항이 방향을 흔들기는 하나
체계적으로 개선하지는 않는다. oracle_ref가 유의하게 −0.10 dB인 것은 이득이 아니라
**작은 손해**다.

## 판정

- **논문 주장에 쓰지 않는다.** 기여 ①은 joint 아키텍처만으로 서술하고,
  self-consistency는 "구현·측정했으나 이득 없음"으로 §5 분석에 한 줄.
- 코드는 남긴다(테스트 통과, 기본값 0이라 기존 결과에 영향 없음).
- 이 항의 주장 자체가 "스템 손실이 못 잡는 방향을 잡는다"였는데, **각도가 정확히
  움직이지 않았다** — 주장이 겨냥한 축에서 실패했다. 하이퍼파라미터를 더 뒤지는 것보다
  D-3 방법론 논문의 남은 항목(초고 집필)이 우선이다.

재현 산출물: `runs/b4_test_sc01_session_cgate_n160.json`,
`runs/b4_test_sc00_session_cgate_n160.json`, `runs/eval_sc0{0,1}.out`,
`runs/sc0{0,1,3}.out`.
