# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | | | |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

이 과제의 전체 흐름은 **“텍스트를 다음 token 예측 문제로 바꾸고, GPT로 학습한 뒤, 같은 backbone을 문장 분류에 재사용하는 것”**으로 요약할 수 있다.

1. **Tokenization**: NSMC 리뷰 텍스트를 UTF-8 byte 단위에서 시작하는 byte-level BPE로 인코딩해 정수 token ID sequence로 바꾼다. 특수 token 4개와 byte token 256개 위에 merge를 학습해 vocabulary를 만든다.
2. **Dataset**: token ID sequence를 일정 길이(`max_length`)의 창으로 자르고, 각 창의 input과 한 칸 뒤로 민 target을 만든다. GPT는 input의 각 위치에서 다음 token을 맞히는 문제를 학습한다.
3. **Embedding**: token ID를 token embedding으로, 위치 index를 position embedding으로 바꾸고 둘을 더해 `(B, T, C)` 표현을 만든다. 같은 token이라도 위치가 다르면 다른 벡터가 된다.
4. **Attention**: causal multi-head self-attention이 각 위치에서 앞쪽 token들만 참고해 문맥을 가중합한다. Q/K/V로 관련도를 계산하고, 미래 위치는 mask로 가린다. 이 계산을 head 여러 개가 병렬로 수행한 뒤 합친다.
5. **TransformerBlock**: attention 결과와 입력을 residual로 더하고, LayerNorm과 FeedForward(4배 확장 → GELU → 축소)를 거친다. 이 block을 N번 쌓아 문맥 표현을 점점 추상화한다.
6. **Loss/Generation**: `final_norm`과 `out_head`를 거쳐 vocabulary 크기의 logits `(B, T, V)`를 만들고, target과의 cross entropy로 다음 token 예측을 학습한다. 생성할 때는 마지막 위치의 logits에서 token 하나를 골라 붙이고, 다시 앞에서부터 계산하는 것을 반복한다.
7. **Classification**: 사전 학습한 GPT의 `out_head`를 `(emb_dim → 2)` Linear로 교체하고, 마지막 TransformerBlock과 `final_norm`만 다시 학습한다. 리뷰의 오른쪽 padding을 제외한 마지막 유효 token 위치의 logits `(B, 2)`로 긍/부정을 분류한다.

결국 하나의 GPT backbone이 사전 학습에서는 **언어 모델**로, 미세 튜닝에서는 **분류기**로 재사용된다. 사전 학습의 목표가 “다음 token 맞히기”라면, 분류의 목표는 “리뷰 전체의 감성 맞히기”로 바뀌는 셈이다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
### 2.3 Attention (single-head, causal multi-head)
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`):
- 초기 loss와 `ln(vocab_size)` 비교: ____ vs ____
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
- tiny-batch overfit: 초기 loss ____ -> 최종 loss ____ (____ step)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 1 epoch, train 270 samples, val 55 samples, local MPS | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 800 | 5 epochs, train 1,282 samples(160 steps/epoch), val 128 samples, local MPS | 7.094 → 5.458 | 7.063 → 5.633 |
| Basic | 3000 | 128 | 2,954,112 | 784 | 2 epochs, train 6,281 samples(392 steps/epoch), val 557 samples, local MPS (BPE 805s) | 8.161 → 6.741 | 8.162 → 6.806 |

- 실행 환경 (로컬 CPU / Colab GPU 등): 로컬 macOS Apple Silicon(MPS), Python 3.12.16, torch 2.15.0
- loss curve: `data/loss_smoke.png`, `data/loss_light.png`, `data/loss_basic.png`
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과): Basic, prompt `"이 영화는"`, `generate_text_simple` greedy 40 tokens → `이 영화는 영화! 아야.. 이러지. 정말.. 정말 잘 보고...너무너무...`. 2 epoch·295만 파라미터로 반복적이고 품질은 낮음. Smoke는 5천 자·1 epoch로 pipeline 연결 검증용.
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch): Smoke — 2,000/500/1,000, max_length 32, 2 epoch (pipeline check). Light — 4,000/800/2,000, max_length 64, 3 epoch, lr 5e-4, trainable params 198,402. Basic — 4,000/800/2,000, max_length 128, 3 epoch, lr 5e-4, trainable params 445,058.
- 감성 분류 loss, 관찰 정확도, 예측 예시: Smoke — train 0.692→0.694, val acc 49.69%, test acc 51.50% (random 수준, pipeline 확인용). Light — train 0.860→0.480, val 0.757→0.703, val acc 60.31%, test acc 61.30%. Basic — train 0.758→0.553, val 0.790→0.676, val acc 59.38%, test acc 61.70%. 예: `이제서야 보게된 대 명작...` → 긍정(Light), `블랙 코미디가 싫어요.` → 부정(Light), `개재미없다...` → 긍정(오답). 세 backbone 모두 train acc가 val보다 높아 과대적합 경향이 관찰됨.

### 추가 실험 — 분류 데이터/학습 범위 비교

Basic backbone, val 2,000 / test 5,000개 고정, lr 5e-4. 기본은 3 epoch.

| 조건 | train | trainable | val acc | test acc | balanced acc |
|---|---:|---:|---:|---:|---:|
| 마지막 block+norm | 4,000 | 445,058 | 63.90% | 64.24% | 64.27% |
| 마지막 block+norm | 20,000 | 445,058 | 67.55% | 70.00% | 69.96% |
| head만 | 20,000 | 386 | 57.65% | 58.28% | 58.36% |
| 마지막 block+norm, 5 epoch, best val | 20,000 | 445,058 | 69.80% | 72.02% | 72.05% |
| **mean pooling, 3 epoch** | 20,000 | 445,058 | **72.80%** | **75.20%** | **75.14%** |
| 마지막 2 block+norm, 3 epoch | 20,000 | 889,346 | 69.85% | 71.52% | 71.44% |

- train을 4,000→20,000으로 늘리자 test 64.24%→70.00%로 개선됐다. 같은 데이터를 더 오래 돌린 것이 아니라 **새 예시를 늘린 것**이라 과대적합이 심해지지 않고 일반화가 좋아졌다.
- head만 학습하면 58.28%로 underfit했다. 마지막 block+final_norm을 함께 조정하는 것이 중요했다.
- 20k 조건 test: precision [0.716, 0.687], recall [0.654, 0.745], F1 [0.684, 0.715], confusion matrix [[1621, 857], [643, 1879]].
- 5 epoch + best-val checkpoint는 72.02%로, epoch를 늘리되 마지막 epoch가 아니라 **val loss가 가장 좋은 시점**을 고르는 것이 도움이 됐다.
- **mean pooling(마지막 위치만 쓰지 않고 모든 non-pad 위치의 2-class logits을 평균)이 75.20%로 가장 좋았다.** 각 token 위치의 분류 점수를 평균내어 리뷰 전체의 감성 신호를 모은다. test precision [0.786, 0.726], recall [0.687, 0.816], F1 [0.733, 0.768], confusion matrix [[1703, 775], [465, 2057]].
- 마지막 2 block을 학습하면 71.52%로, 마지막 block만 학습한 70.00%와 큰 차이는 없었다. 파라미터를 더 학습한다고 항상 좋아지는 것은 아니다.
- 27k 리뷰 tokenize에 170.5초(Basic BPE encode). 학습은 4k 22.7초 / 20k 103.0초 / head-only 77.5초 / 5 epoch 168.0초 / mean pooling 83.2초 / last-2-block 115.3초(MPS).

### 추가 실험 — 데이터 50k·epoch·pooling

Basic backbone, val 5,000 / test 5,000 고정, mean pooling(non-pad 위치 logits 평균), lr 5e-4.

| 조건 | train | epoch | val acc | test acc | balanced acc |
|---|---:|---:|---:|---:|---:|
| 마지막 block | 20,000 | 3 | 72.98% | 75.20% | 75.14% |
| 마지막 block, best-val | 20,000 | 5 | 76.36% | 77.00% | 77.05% |
| 마지막 block | 50,000 | 3 | 77.36% | 78.62% | 78.58% |
| **마지막 block, best-val** | **50,000** | **5** | **78.80%** | **80.34%** | **80.29%** |
| full fine-tuning | 20,000 | 3 | 74.12% | 75.60% | 75.63% |
| mean hidden | 20,000 | 3 | 72.98% | 75.20% | 75.14% |

- 20k→50k: 77.00%→78.62% (+1.62%p). 3→5 epoch + best-val: 78.62%→80.34% (+1.72%p).
- full fine-tuning은 75.60%로 부분 학습(75.20%)보다 조금 높았지만 50k 조합에는 못 미쳤다. labeled 데이터가 적을 때는 전체를 학습해도 이득이 제한적이다.
- mean hidden과 mean logits은 **완전히 같은 결과**였다. out_head가 bias 없는 선형층이라 `mean_t(W·h_t) = W·mean_t(h_t)`이기 때문이다. pooling 자체를 바꾸려면 비선형 head나 학습 가능한 pooling이 필요하다.
- 50k 최고 조건 test: precision [0.837, 0.777], recall [0.749, 0.857], F1 [0.791, 0.815], confusion matrix [[1856, 622], [361, 2161]].
- tokenize 60k 리뷰 394.7초. 학습은 20k 3ep 89.9초 / 20k 5ep 148.8초 / 50k 3ep 209.1초 / 50k 5ep 348.0초 / full FT 166.5초(MPS).

### 추가 실험 — LM 사전 학습 연장

Basic LM을 2 epoch에서 12, 32 epoch까지 이어서 학습하고, 각 backbone으로 분류(20k, mean pooling, 3 epoch)를 비교했다.

| LM epoch | LM val loss | 분류 val acc | 분류 test acc |
|---:|---:|---:|---:|
| 2 (기본) | 6.806 | 72.98% | 75.20% |
| 12 | 5.595 | 77.90% | 78.82% |
| 32 | 5.607 | 77.95% | 78.12% |

- LM loss 6.806→5.595로 줄자 분류 test가 75.20%→78.82% (+3.62%p)로 올랐다. **분류 head를 튜닝하는 것만큼 backbone의 사전 학습량이 중요했다.**
- 12→32 epoch는 LM val loss 5.607로 오히려 조금 나빠졌고 분류도 78.12%로 하락했다. 1.38M char 코퍼스에서는 12 epoch 부근이 적정이었다.
- 같은 MPS에서도 시스템 메모리 압박에 따라 epoch당 시간이 크게 달라졌다(정상 약 21초/epoch, 부하 시 약 340초/epoch).

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| | | | | |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| | | | |

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
