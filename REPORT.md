# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 302 | 1팀 | 이도겸, 유지현, 김예훈 | 팀원 각자 개인 branch에서 Day 2~8 TODO를 모두 구현하고, Pull Request로 서로의 구현을 리뷰한 뒤 팀이 고른 구현 하나를 병합 |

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
7. **Classification**: 사전 학습한 GPT의 `out_head`를 `(emb_dim → 2)` Linear로 교체하고, 마지막 TransformerBlock과 `final_norm`만 다시 학습한다. 기본은 리뷰의 오른쪽 padding을 제외한 마지막 유효 token 위치의 logits `(B, 2)`를 쓰고, 최종 실험에서는 non-pad 위치의 logits을 평균하는 mean pooling이 더 좋았다.

결국 하나의 GPT backbone이 사전 학습에서는 **언어 모델**로, 미세 튜닝에서는 **분류기**로 재사용된다. 사전 학습의 목표가 “다음 token 맞히기”라면, 분류의 목표는 “리뷰 전체의 감성 맞히기”로 바뀌는 셈이다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

- `get_pair_counts`는 `zip(ids, ids[1:])`로 인접 쌍을 세는 dict를 만든다. token 수가 n이면 쌍은 n-1개다.
- `merge_pair`는 왼쪽부터 훑으면서 pair를 만나면 새 ID 하나를 넣고 **두 칸을 건너뛴다.** 이렇게 해야 `[5, 5, 5]`에서 `(5, 5)`를 겹쳐서 두 번 쓰지 않고 `[99, 5]`가 된다. 입력 리스트를 제자리에서 바꾸지 않고 새 리스트를 반환한다.
- `train`은 (1) pair 빈도 계산, (2) `key=(count, -p[0], -p[1])`로 최빈 pair 선택, (3) 빈도 2 미만이면 중단, (4) 새 ID `len(id_to_token)` 등록, (5) `id_to_token`·`token_to_id`·`merges` 세 곳 갱신, (6) `merge_pair`로 ids 병합을 반복한다. tie-break 규칙을 지켜야 제공된 vocabulary와 같은 결과가 나온다.
- 헷갈리기 쉬운 지점: **byte token ID는 `4 + byte`, merge token ID는 `260 + rank`**다. byte offset(4)과 merge 시작 ID(260)를 혼동하면 encode 결과가 완전히 달라진다. 실제로 빠른 tokenize를 만들 때 이 부분을 `b + 260`으로 잘못 써서 200개 샘플이 전부 불일치했고, `b + 4`로 고친 뒤 500개 샘플이 모두 일치했다.
- 검증: `tests/test_bpe.py`의 예시(겹침, 빈도, tie-break, round-trip)와 `selfcheck --all` 84개 통과. 한글은 UTF-8 3 byte지만 decode에서 byte를 다시 합치므로 원문이 복원된다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

- sliding window는 `range(0, len(token_ids) - max_length, stride)`로 시작 위치를 잡고, input은 `[i, i+max_length)`, target은 한 칸 뒤인 `[i+1, i+max_length+1)`을 넣는다. target에 +1 token이 필요하므로 마지막 시작 위치는 `len - max_length` **미만**까지다.
- `stride == max_length`면 창이 겹치지 않고, `stride < max_length`면 겹치므로 샘플 수가 늘어난다. 겹침은 같은 token을 여러 번 보는 효과가 있다.
- Embedding은 token ID `(B, T)`를 `(B, T, C)`로, 위치 `0..T-1`을 `(T, C)`로 바꾼 뒤 브로드캐스팅으로 더한다. 위치 index를 입력과 같은 device에 만들어야 MPS/GPU에서 오류가 없다.

### 2.3 Attention (single-head, causal multi-head)

- Q/K/V를 `(B, T, d_out)`으로 만든 뒤 `view(B, T, H, D).transpose(1, 2)`로 `(B, H, T, D)`로 나눈다. `(B, T, d_out)`을 바로 `(B, H, T, D)`로 view하면 shape는 맞아도 token과 head가 섞인다.
- score는 `Q @ K^T / sqrt(D)`다. `sqrt(D)`로 나누지 않으면 차원이 커질수록 score 분산이 커져 softmax가 한쪽으로 포화되고 gradient가 작아진다.
- causal mask는 상삼각(대각선 제외)을 `-inf`로 가린다. **대각선을 가리면 자기 자신을 볼 수 없어** 현재 token의 정보가 사라진다. `mask[:T, :T]`로 자르는 것도 잊으면 shape가 맞지 않는다.
- head를 합칠 때는 `transpose(1, 2).contiguous().view(B, T, d_out)` 순서다. transpose 뒤 메모리가 비연속이라 `contiguous()` 없이 view하면 RuntimeError가 난다.
- 검증: 미래 token을 바꿔도 과거 위치 출력이 변하지 않는지(=`causal`), head 분리·결합 shape, dropout, attention weight 합이 1인지를 테스트로 확인했다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

- LayerNorm은 **마지막 차원(feature)** 의 평균·분산으로 정규화한다. batch 차원이 아니다. 분산은 `unbiased=False`로 계산해 `nn.LayerNorm`과 수치를 맞춘다.
- TransformerBlock은 pre-LN residual 구조다. `shortcut = x → norm1 → att → dropout → +shortcut`, 다시 `shortcut = x → norm2 → ff → dropout → +shortcut` 순서다. shortcut을 빼면 shape 테스트는 통과하지만 residual 테스트에서 잡힌다.
- FeedForward는 `emb_dim → 4*emb_dim → GELU → emb_dim`. 활성화를 빼면 두 Linear가 하나의 선형 변환이 되어 비선형성 테스트에서 잡힌다.
- GPTModel은 `tok_emb + pos_emb → drop_emb → trf_blocks → final_norm → out_head` 순서로 `(B, T, V)` logits을 만든다.
- `calc_loss_batch`는 logits `(B, T, V)`와 target `(B, T)`를 펼쳐 cross entropy를 계산한다. 생성은 `idx`의 뒤쪽 `context_size`개만 넣고, 마지막 위치 logits에서 argmax token을 골라 붙이는 것을 반복한다(`no_grad`).

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

- `prepare_for_classification`은 (1) 모든 parameter 동결, (2) `out_head`를 `emb_dim → 2` Linear로 교체, (3) 마지막 TransformerBlock과 `final_norm`만 다시 학습 가능하게 한다. 전체를 학습하는 것보다 적은 데이터에서 과대적합이 덜했다.
- `last_token_logits`는 `(input != pad).sum(dim=1) - 1`로 각 샘플의 마지막 유효 위치를 구하고, 그 위치의 logits `(B, 2)`를 모은다. 모든 token이 pad인 샘플은 위치 0을 사용한다. padding을 오른쪽에 붙이므로 마지막 위치가 문장 전체를 본 유일한 위치다.
- 추가로 **non-pad 위치의 2-class logits을 평균**하는 mean pooling을 비교했다. 리뷰 전체의 감성 신호를 모아 test 75.20%→(50k·5ep에서) 80.34%로 가장 좋았다. `out_head`가 선형이라 hidden state 평균과 logits 평균은 수학적으로 같다(`mean(W·h) = W·mean(h)`).
- 검증: padding 길이를 바꿔도 마지막 유효 위치의 logits이 같은지(`padding length invariance: True`), 분류 head 교체 후 shape `(B, 2)`, freeze/unfreeze 상태를 확인했다.

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): **84 passed** (2.1s). BPE round-trip, Dataset shape, attention shape·causal·head 분리, LayerNorm/FFN/Block/GPT shape, 분류 head·freeze 상태를 포함한다.
- 초기 loss와 `ln(vocab_size)` 비교: Smoke **5.718 vs ln(300)=5.704**, Light 7.094 vs ln(1000)=6.908, Basic **8.161 vs ln(3000)=8.006**. 학습 시작 시 거의 균등분포 예측에서 출발한다는 뜻이다.
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험): 8 token, dropout 0에서 attention row 합은 1.0, **대각선 위쪽(upper triangle) 최댓값은 정확히 0.0**, 대각선 최솟값은 0.133으로 자기 자신은 가리지 않았다. row 0의 weight는 `[1.0, 0, 0, ...]`로 첫 token은 자신만 본다. 4번째 이후 token을 바꿔도 **앞 4개 위치 출력은 변하지 않았고**(allclose True), 뒤쪽 출력은 변했다.
- tiny-batch overfit: Smoke config, 같은 2개 샘플(2×8 token)을 100 step 반복 → 초기 loss **5.718 → 0.054**. 모델·loss·역전파가 정상이라면 작은 batch를 외울 수 있어야 하고, 실제로 외웠다.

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
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과): Basic, prompt `"이 영화는"`, `generate_text_simple` greedy 40 tokens → `이 영화는 영화! 아야.. 이러지. 정말.. 정말 잘 보고...너무너무...`. 2 epoch·295만 파라미터로 반복적이고 품질은 낮음. LM 코퍼스를 4.86M 글자로 늘려 20 epoch 학습한 LM large에서는 `eos_id`를 적용한 생성이 `이 영화는 너무 좋다`, `이 영화는 1편이 더 재미있다.`처럼 짧은 리뷰로 끝났다(상세는 아래 LM 코퍼스 확장). Smoke는 5천 자·1 epoch로 pipeline 연결 검증용.
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch): Smoke — 2,000/500/1,000, max_length 32, 2 epoch (pipeline check). Light — 4,000/800/2,000, max_length 64, 3 epoch, lr 5e-4, trainable params 198,402. Basic — 4,000/800/2,000, max_length 128, 3 epoch, lr 5e-4, trainable params 445,058.
- 감성 분류 loss, 관찰 정확도, 예측 예시: Smoke — train 0.692→0.694, val acc 49.69%, test acc 51.50% (random 수준, pipeline 확인용). Light — train 0.860→0.480, val 0.757→0.703, val acc 60.31%, test acc 61.30%. Basic — train 0.758→0.553, val 0.790→0.676, val acc 59.38%, test acc 61.70%. 예: `이제서야 보게된 대 명작...` → 긍정(Light), `블랙 코미디가 싫어요.` → 부정(Light), `개재미없다...` → 긍정(오답). 세 backbone 모두 train acc가 val보다 높아 과대적합 경향이 관찰됨.

### 분류 실험 선택 흐름

처음 상태는 교재식 baseline이었다. Basic LM2 backbone, train 4,000, 마지막 non-pad token, 3 epoch, 마지막 block+norm+head 학습. train acc 78.75% vs val 59.38%로 과대적합이었고, 2k test 61.70%로 Light(61.30%)와 거의 같았다. **모델 크기보다 labeled 데이터가 병목**이라고 보고, 이후 test를 5,000개로 통일해 한 번에 한 요인만 바꿨다. (아래 4k 기준 64.24%는 test 5k로 다시 잰 값이다.)

| 단계 | 바꾼 것 | test acc | 판단과 다음 선택 |
|---:|---|---:|---|
| 1 | train 4k → 20k | 64.24% → 70.00% | 데이터 부족이 병목 → 데이터 확장 유지 |
| 2 | 마지막 block → head만 | 58.28% | underfit → 마지막 block+norm 유지 |
| 3 | 3 epoch → 5 epoch + best-val | 70.00% → 72.02% | best-val checkpoint 채택 |
| 4 | last token → mean logits | 70.00% → 75.20% (3ep) | mean pooling 채택 |
| 5 | 마지막 2 block / full FT | 71.52% / 75.60% | 추가 학습 범위 이득 없음 → 마지막 block 유지 |
| 6 | train 20k → 50k, 5ep best | 80.34% | 데이터 확장 지속 |
| 7 | LM2 → LM12 backbone (20k) | 75.20% → 78.82% | 저데이터에서 LM12 채택 |
| 8 | LM12 + 50k | 79.52% (LM2 80.34%) | 50k 차이는 noise 범위 → 138k에서 재검증 |
| 9 | train 100k → 138k | 81.28% → 81.54% | 수확 체감 → 전체 데이터에서 중단 |
| 10 | 5 epoch → 10 epoch + best-val (LM2) | 82.18% | LM2 기준 최종 후보 |
| 11 | **LM12 + 138k, 5 epoch** | **82.18% (val 81.16%)** | test는 LM2 10ep와 동률, val·비용은 LM12 우세 |
| 12 | LM 코퍼스 1.38M → 4.86M chars, 20ep | 20k 81.92% / 50k 84.06% | backbone 병목 확인 → LM large 채택 |
| 13 | LM large + 138k, 5ep | 83.84% | 50k와 차이 없음 → labeled 데이터 포화 |
| 14 | **LM large 3-model ensemble (20k·50k·138k)** | **84.88%** | 최종 ensemble |

- 선택 원칙: **test 5k 고정, validation으로만 모델·가중치 선택, 한 번에 한 요인만 변경.**
- 같은 조건의 seed 변동이 약 0.9%p였으므로, 1%p 이내 차이는 단정하지 않고 ensemble로 보완했다.
- 최종 결과는 **단일 LM large + 50k 5ep 84.06%**, **3-model ensemble 84.88%**다.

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
- mean hidden과 mean logits은 **완전히 같은 결과**였다. 분류 head가 선형 변환이라 `mean_t(W·h_t + b) = W·mean_t(h_t) + b`이기 때문이다. pooling 자체를 바꾸려면 비선형 head나 학습 가능한 pooling이 필요하다.
- 50k 최고 조건 test: precision [0.837, 0.777], recall [0.749, 0.857], F1 [0.791, 0.815], confusion matrix [[1856, 622], [361, 2161]].
- tokenize 60k 리뷰 394.7초. 학습은 20k 3ep 89.9초 / 20k 5ep 148.8초 / 50k 3ep 209.1초 / 50k 5ep 348.0초 / full FT 166.5초(MPS).

### 추가 실험 — 데이터 규모 확장과 조합

| 조건 | train | val acc | test acc |
|---|---:|---:|---:|
| 원래 Basic backbone, 5ep best | 50,000 | 78.80% | 80.34% |
| LM12 backbone, 5ep best | 50,000 | 78.62% | 79.52% |
| 원래 Basic backbone, 5ep best | 100,000 | 79.46% | 81.28% |
| 원래 Basic backbone, 5ep best | 137,996 (전체) | 80.08% | 81.54% |
| **LM12 backbone, 5ep best** | **137,996 (전체)** | **81.16%** | **82.18%** |

- train 50k→100k에서 test 80.34%→81.28% (+0.94%p), 100k→138k에서 81.54% (+0.26%p). **labeled 데이터 확장은 100k 이후에는 이득이 줄었다.**
- LM12 backbone은 20k 조건에서는 75.20%→78.82%로 크게 도왔지만, 50k 조건에서는 79.52%로 원래 backbone(80.34%)보다 낮았다. 그래서 처음에는 “데이터가 충분해지면 LM 추가 학습의 이점이 줄어든다”고 해석했다.
- **그러나 138k에서 다시 실험하자 LM12 5ep가 val 81.16% / test 82.18%로, LM2 5ep(80.08% / 81.54%)보다 높았다.** 50k의 역전은 데이터 규모 효과라기보다 **단일 seed noise 또는 schedule 차이**로 보는 것이 타당하다. 20k/50k/138k를 관통하는 단조 관계는 확인되지 않았다.
- 100k 조건 test: precision [0.829, 0.799], recall [0.784, 0.841], F1 [0.806, 0.819], confusion matrix [[1943, 535], [401, 2121]].
- LM2 138k 조건 test: precision [0.788, 0.847], recall [0.858, 0.774], F1 [0.822, 0.809], confusion matrix [[2125, 353], [570, 1952]].
- LM12 138k 조건 test: precision [0.797, 0.850], recall [0.859, 0.785], F1 [0.827, 0.816], confusion matrix [[2128, 350], [541, 1981]].
- 100k·138k·LM12 모델의 logits을 평균한 ensemble은 val에서 가중치를 골랐을 때 5-model test **82.96%**, 6-model test **83.16%**였다. 단일 최고(82.18%)보다 +0.78~0.98%p.
- 반복 실험을 위해 `tokenizer.encode`와 동일한 id를 내는 빠른 merge 적용으로 token id를 캐시했다(200개 샘플에서 일치 확인). 138k 리뷰 캐시 생성에 566초가 걸렸고, 이후 학습은 tokenize 없이 진행됐다.

### 추가 실험 — seed·epoch ensemble

138k 전체 train, mean logits, 마지막 block+norm, lr 5e-4. best-val은 val loss 기준.

| 모델 | epoch | val acc | test acc |
|---|---:|---:|---:|
| seed 42 | 5 | 80.08% | 81.54% |
| seed 43 | 5 | 80.14% | 81.88% |
| seed 44 | 5 | 80.40% | 82.42% |
| seed 42 | 10 | **81.04%** | 82.18% |
| LM12, seed 42 | 5 | **81.16%** | 82.18% |
| 4-model ensemble (3 seed + 10ep) | — | 81.78% | 82.66% |
| 5-model ensemble (+LM12 138k) | — | 82.14% | 82.96% |
| **6-model ensemble (+100k)** | — | **82.26%** | **83.16%** |

- 같은 조건·다른 seed의 test가 81.54~82.42%로 **약 0.9%p 흔들렸다.** test 5k의 표준오차를 생각하면 단일 seed 차이만으로 우열을 논하기 어렵다.
- 10 epoch는 epoch 8(val loss 0.4188)이 best였고, 5 epoch(0.4327)보다 val이 +0.96%p 올랐다. 더 학습하되 best-val을 고르는 것이 여전히 유효했다.
- **LM12 138k 5ep는 test 82.18%로 LM2 10ep와 동률이지만, val은 81.16% vs 81.04%, epoch는 5 vs 10으로 더 효율적이다.**
- 4-model은 val 81.78% / test 82.66%, 5-model은 82.14% / 82.96%, 6-model은 82.26% / 83.16%였다. **가중치는 validation에서만 grid search했고 test는 마지막에 한 번만 평가했다.**
- 6-model test: precision [0.806, 0.861], recall [0.870, 0.794], F1 [0.837, 0.826], confusion matrix [[2155, 323], [519, 2003]].
- 138k 5 epoch 학습은 약 915~960초, 10 epoch는 약 3.9시간이 걸렸다(시스템 부하 변동 큼).

### 추가 실험 — LM 사전 학습 연장

Basic LM을 2 epoch에서 12, 32 epoch까지 이어서 학습하고, 각 backbone으로 분류(20k, mean pooling, 3 epoch)를 비교했다.

| LM epoch | LM val loss | 분류 val acc | 분류 test acc |
|---:|---:|---:|---:|
| 2 (기본) | 6.806 | 72.98% | 75.20% |
| 12 | 5.595 | 77.90% | 78.82% |
| 32 | 5.607 | 77.95% | 78.12% |

- LM loss 6.806→5.595로 줄자 분류 test가 75.20%→78.82% (+3.62%p)로 올랐다. **분류 head를 튜닝하는 것만큼 backbone의 사전 학습량이 중요했다.**
- 같은 LM12 backbone을 **138k 분류**에 5 epoch 적용하자 val 81.16% / test 82.18%로, LM2 5ep(80.08% / 81.54%)보다 높았다. **20k에서의 이득이 50k에서 사라졌다가 138k에서 다시 나타난 것**이라, 50k 한 번의 결과로 “데이터가 많으면 LM12가 불리하다”고 일반화할 수 없었다.
- 12→32 epoch는 LM val loss 5.607로 오히려 조금 나빠졌고 분류도 78.12%로 하락했다. 1.38M char 코퍼스에서는 LM loss 기준 12 epoch 부근이 적정이었다.
- 같은 MPS에서도 시스템 메모리 압박에 따라 epoch당 시간이 크게 달라졌다(정상 약 21초/epoch, 부하 시 약 340초/epoch).

### 추가 실험 — LM 코퍼스 확장

기존 LM 코퍼스는 1.38M 글자(약 0.8M token)였고 2 epoch만 학습했다. 감성 분류 train 리뷰 137,996개의 **텍스트만**(라벨 미사용) 모아 4.86M 글자(약 2.9M token) 코퍼스를 만들고, 마지막 5%를 LM validation으로 분리해 Basic LM을 처음부터 20 epoch 학습했다.

| backbone | LM 학습 | LM val loss (새 split) | 20k 3ep test | 50k 5ep test | 138k 5ep test |
|---|---|---:|---:|---:|---:|
| LM2 | 1.38M chars, 2ep | 6.794 | 75.20% | 80.34% | 81.54% |
| LM12 | 1.38M chars, 12ep | 6.295 | 78.82% | 79.52% | 82.18% |
| **LM large** | **4.86M chars, 20ep** | **4.651** | **81.92%** | **84.06%** | **83.84%** |

- 학습 조건: train 131,097 / val 6,899 reviews, train 2,871,042 / val 150,412 tokens, window 22,430 / 1,175, batch 16, lr 3e-4, 20 epoch, 1,409초(MPS). best epoch 20(val 4.6506)으로 아직 val loss가 감소 중이었다.
- LM loss가 LM12 6.295→4.651로 줄자 분류가 20k에서 78.82→81.92 (+3.10%p), 50k에서 79.52→84.06 (+4.54%p), 138k에서 82.18→83.84 (+1.66%p)로 올랐다. **분류 head가 아니라 backbone의 언어 학습량이 천장을 결정한다는 것을 직접 보여준다.**
- **50k와 138k의 차이는 84.06% vs 83.84%(0.22%p)로 noise 범위다.** LM large backbone에서는 labeled 데이터를 50k 이상 늘려도 분류가 포화된다.
- 50k 조건 test: precision [0.840, 0.841], recall [0.838, 0.843], F1 [0.839, 0.842], confusion matrix [[2077, 401], [396, 2126]].
- 138k 조건 test: precision [0.809, 0.873], recall [0.882, 0.795], F1 [0.844, 0.832], confusion matrix [[2186, 292], [516, 2006]].
- **LM large 3-model ensemble(20k·50k·138k)은 val 83.92% / test 84.88%**였다. 가중치는 [0.0, 0.55, 0.45]로 validation에서 선택했고, test는 마지막에 한 번만 평가했다.
- 5-model ensemble(LM2 10ep·LM12 138k 추가)은 val 84.08% / test 84.86%로 3-model과 사실상 같았다. **단순한 3-model을 최종으로 선택했다.**
- 생성 비교 (prompt `"이 영화는"`, greedy, **eos_id 미적용**):
  - LM12: `이 영화는 처음부터 끝까지 봤다. 정말 재밌게 봤는데...이에요..그렇고...정말 재미있어요~!! 이렇게 재밌다!! 이렇게 재밌다`
  - LM large: `이 영화는 너무 좋다이 영화보고 또 봐도 재밌는 영화이 영화 정말 재미없다이 영화 정말 재미있게 봤어요이 영화 정말 재밌다...`
- LM large는 **EOS를 생성한다.** 다만 `generate`에 `eos_id`를 넘기지 않으면 멈추지 않아 리뷰가 이어 붙는다. `eos_id`를 넘기면 `이 영화는 너무 좋다`, `이 영화는 1편이 더 재미있다.`처럼 짧은 리뷰에서 멈춘다.
- `eos_id` 적용 생성 예시 (T=0.7, top_k=50): `이 영화는 왜 저렇게 만들지`, `이 영화는 절대 아님`, `이 영화는 1편이 더 재미있다.`, `이 영화는 정말 재미있고 감동도 있네요 ㅠㅠ`. T=1.0에서는 `이 영화는 한국영화다. 전작가 시대의 대표작이다. 오락영화 중 최악.`처럼 더 긴 문장도 나왔다.
- 20 epoch에서도 val loss가 계속 감소해 더 학습할 여지가 있다.
- 한계: 3M parameter·context 128, 단일 20 epoch, EOS 생성 미검증. LM 학습 텍스트는 분류 train과 겹치지만 라벨은 쓰지 않았고 test 텍스트는 사용하지 않았다.

---

## 5. 오류와 해결

아래는 구현·실험 과정에서 실제로 만난 문제들이다. 1·2번은 실험용 tokenize helper에서, 3번은 결과 해석 과정에서 발견한 불변조건이다. 필수 TODO의 테스트 실패는 3장의 84 passed로 별도 확인한다.

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| 빠른 BPE encode 결과가 제공 `encode`와 전부 다름 (200/200 mismatch) | `"ㅋㅋ"` | 제공: `[347]`, 빠른 버전: `[487, 393, 399, ...]`. byte token 시작 ID를 260으로 잡음 | byte token은 `4 + byte`, merge token은 `260 + rank`인데 둘을 혼동 | 시작 ID를 `4`로 수정 → 500개 샘플 전부 일치, `NSMCDataset`과도 200개 일치 |
| 60k 리뷰 tokenize가 2시간 넘게 끝나지 않음 (출력 없음, CPU 99%) | 리뷰 1개, merge 2,740개 | encode가 리뷰마다 모든 merge를 순서대로 적용해 O(merge × length) | 제공 encode 구조 + 시스템 메모리 압박 | “가장 낮은 rank의 인접 pair를 merge”하는 동등 구현으로 17배 가속, 138k 캐시 566초 |
| `mean hidden`과 `mean logits` 결과가 소수점 4자리까지 동일 | 20k 분류 | `mean_t(W·h_t + b) = W·mean_t(h_t) + b` | 분류 head가 선형(affine)이라 두 계산이 대수적으로 같음 | 선형 head에서는 pooling 위치만 다를 뿐임을 확인, 비선형 head가 필요함을 기록 |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 3장 | scaled dot-product attention, causal mask, multi-head 분리·결합 | score를 손으로 계산하고 mask 대각선 규칙 확인 | upper triangle 최댓값 0.0, row 합 1.0, 미래 token 변경 시 과거 출력 불변 |
| 교재 4장 | LayerNorm의 마지막 차원 정규화, pre-LN residual, FFN 4배 확장 | `selfcheck --day 7 --trace`로 단계별 shape 확인 | 84 tests passed, tiny-batch overfit 5.718→0.054 |
| HINTS.md Day 2 | BPE merge 순서와 tie-break 규칙 | `[1,2,1,2,3]` 예시를 종이에 직접 merge | 제공 vocabulary와 같은 encode 결과, round-trip |
| AI (OpenCode) | BPE offset(4 vs 260) 혼동 디버깅, 빠른 tokenize 구현 | 제공 encode와 결과를 200개 비교 | 500개 샘플 완전 일치, 캐시와 `NSMCDataset` 200개 일치 |
| AI (OpenCode) | 분류 실험 설계: mean pooling, 50k/100k, 5 epoch best-val, ensemble | val/test를 분리하고 동일 조건으로 비교 | 가중치는 val에서만 선택, test는 마지막에 1회 평가 |
| AI (OpenCode) | REPORT 문장·표 정리, 실험 로그 요약 | 로그와 코드를 직접 대조 | 수치 재확인, `selfcheck --all` 재실행 |

---

## 7. 회고

- 이해한 개념:
  - GPT의 next-token 예측은 레이블 없이 문맥 표현을 학습하고, 그 backbone을 분류에 재사용할 수 있다.
  - causal mask는 미래를 가리는 동시에 **대각선은 남겨** 현재 token 정보를 보존해야 한다.
  - BPE는 “가장 자주 붙는 pair를 새 token으로 등록”하는 과정이고, merge 순서와 tie-break가 encode 결과를 결정한다.
  - 분류에서는 마지막 token 하나보다 **리뷰 전체 위치의 logits을 평균**하는 편이 나았고, 선형 head에서는 hidden 평균과 수학적으로 같다.
  - 이 규모에서는 모델을 키우는 것보다 **labeled 데이터를 늘리는 것**(4k→20k→50k→100k→138k)이 더 직접적인 개선이었다.
  - 하지만 labeled 데이터도 **50k 이후에는 포화**됐다. 결국 분류의 천장은 backbone이 결정했고, LM 코퍼스를 1.38M→4.86M chars로 늘리자 50k 분류가 84.06%까지 올랐다.
  - 사전 학습량(LM 2→12 epoch)도 크게 기여했고, 그 효과는 분류 데이터 규모에 따라 단조롭게 변하지 않았다.
  - 생성에서 모델은 **EOS를 학습**했고, `generate`에 `eos_id`를 넘겨야 리뷰 경계에서 멈춘다. LM large + `eos_id`는 `이 영화는 너무 좋다` 같은 짧은 리뷰를 만들었다.
  - temperature·top-k는 분포를 바꾸지만, 모델의 지식이나 문장 품질 자체를 늘리지는 않는다.
  - ensemble은 서로 다른 오류 경향을 가진 모델을 합칠 때 효과가 있었다.
- 남은 질문:
  - LM large도 20 epoch에서 val loss가 계속 감소했다. 더 학습하거나 모델·context를 키우면 생성과 분류가 더 올라갈까?
  - labeled 데이터가 50k 이후 포화되는 이유는 무엇일까? LM backbone이 충분히 좋아져서일까, 아니면 NSMC label의 한계일까?
  - mean pooling보다 나은 pooling(attention pooling, MLP head)이 있을까?
  - 형태소 기반 tokenization이 한국어 리뷰에서 BPE보다 유리할까?
  - top-p, repetition penalty, EOS-aware decoding을 비교하면 생성이 더 좋아질까?
  - test 5k의 표준오차(약 ±0.6%p)를 고려하면 83~85%대 차이는 얼마나 신뢰할 수 있을까?
- 다시 구현할 때 확인할 것:
  - tokenize 결과를 캐시하고, encode가 병목인지 먼저 측정한다.
  - 분류 head를 튜닝하기 전에 **LM 코퍼스 크기와 학습량**을 먼저 확인한다.
  - 생성 평가는 `eos_id`를 포함해 리뷰 경계에서 멈추게 한다.
  - 실험마다 seed, val/test 크기, 학습 범위를 고정하고 로그에 남긴다.
  - model 선택과 ensemble 가중치는 **validation에서만** 결정한다.
  - 한 seed, 한 데이터 규모의 결과로 결론 내리지 않는다. seed noise(약 0.9%p)와 schedule 차이를 함께 본다.
  - padding 길이를 바꿔도 마지막 유효 위치 logits이 같은지 확인한다.

---

## 8. 선택 심화

**선택한 항목: 2번 — backbone 동결과 전체 미세 튜닝의 gradient 차이.**

1번(temperature·top-k)과 4번(한 변수 통제 실험)은 비교를 위해 함께 확인했고, 8.3·8.4에 관찰만 기록한다. 공식 선택은 2번이다.

### 8.1 조건

- backbone: Basic LM2
- 분류 head: `out_head`를 2-class로 교체
- batch: test cache에서 고정 16개, padding 제외 mean logits
- partial: 마지막 TransformerBlock + `final_norm` + head만 `requires_grad=True`
- full: 모든 parameter `requires_grad=True`
- 같은 seed(42), 같은 batch, 같은 loss 계산
- 측정: parameter group별 gradient norm `||g||_2`와 parameter 수

### 8.2 관찰

| group | params | partial `||g||` | full `||g||` |
|---|---:|---:|---:|
| `tok_emb` | 576,000 | 0.0000 | 0.0214 |
| `pos_emb` | 24,576 | 0.0000 | 0.0156 |
| `trf_blocks.0` | 444,288 | 0.0000 | 0.4148 |
| `trf_blocks.1` | 444,288 | 0.0000 | 0.3833 |
| `trf_blocks.2` | 444,288 | 0.0000 | 0.3569 |
| `trf_blocks.3` | 444,288 | 0.3616 | 0.3616 |
| `final_norm` | 384 | 0.0953 | 0.0953 |
| `out_head` | 386 | 1.4193 | 1.4193 |

- 두 조건의 loss는 **0.693141로 동일**했다. `requires_grad`만 다르므로 forward/loss가 같은 상태에서 gradient 분포만 비교한 것이다.
- partial에서는 frozen group의 gradient가 **정확히 0**이고, 마지막 block·final_norm·head에만 흐른다.
- full에서는 앞쪽 block도 **0.36~0.41**로, 마지막 block(0.3616)과 비슷한 크기의 gradient를 받는다. `out_head`가 1.4193으로 가장 크다.
- full FT는 같은 learning rate 5e-4로 앞쪽 layer까지 크게 업데이트한다. 앞쪽 layer는 일반 언어 특징을 담고 있어, 이 updates가 pretrained 표현을 흔들 수 있다. 반면 partial FT는 마지막 block만 조정해 그 위험을 줄인다.
- 실제 정확도 비교(20k, 3ep)에서도 full FT 75.60% vs partial 75.20%로, **학습 parameter를 5배 늘려도 이득이 거의 없었다.** gradient가 많이 흐른다고 성능이 좋아지는 것은 아니라는 관찰과 일치한다.

### 8.3 한계

- batch 16개, seed 1개만 측정했다. gradient norm은 batch에 따라 달라질 수 있다.
- gradient norm이 크다고 해서 그 layer의 표현이 반드시 망가지는 것은 아니다. 표현 변화나 validation 성능으로 별도 확인이 필요하다.
- full FT도 **차등 learning rate**(backbone 1e-4 / head 5e-4), 더 많은 데이터, 더 긴 학습에서는 더 나을 수 있다. 이 실험은 “같은 lr·짧은 학습” 조건의 비교다.
- 새로 초기화한 `out_head`의 gradient가 가장 큰 것은 당연하다. pretrained layer끼리의 비교로만 해석해야 한다.

### 8.4 함께 확인 — temperature·top-k (1번)

조건: LM12 backbone, prompt `"이 영화는"`, 마지막 위치 logits, `temperature ∈ {0, 0.5, 1.0, 1.5}`, `top_k ∈ {None, 50, 10}`.

| T | top_k | entropy | top-1 prob | top-10 mass |
|---:|---:|---:|---:|---:|
| 0.0 | None | 0.0000 | 1.0000 | 1.0000 |
| 0.0 | 50 | 0.0000 | 1.0000 | 1.0000 |
| 0.0 | 10 | 0.0000 | 1.0000 | 1.0000 |
| 0.5 | None | 2.4339 | 0.5585 | 0.8227 |
| 0.5 | 50 | 1.8362 | 0.6073 | 0.8946 |
| 0.5 | 10 | 1.2650 | 0.6789 | 1.0000 |
| 1.0 | None | 6.2272 | 0.0681 | 0.2011 |
| 1.0 | 50 | 3.4754 | 0.1830 | 0.5404 |
| 1.0 | 10 | 2.0562 | 0.3387 | 1.0000 |
| 1.5 | None | 7.0867 | 0.0176 | 0.0743 |
| 1.5 | 50 | 3.7541 | 0.0956 | 0.4022 |
| 1.5 | 10 | 2.2045 | 0.2376 | 1.0000 |

- **temperature ↑ → entropy ↑, top-1 확률 ↓.** 분포가 평평해져 다양한 token이 뽑힌다.
- **top_k ↓ → entropy ↓, top-1 확률 ↑.** 꼬리를 잘라 후보를 제한한다.
- **T=0에서는 top_k가 결과를 바꾸지 않는다.** argmax는 어차피 top-k 안에 있는 최댓값을 고르기 때문이다.
- 생성 예시:
  - `T=0`: `이 영화는 처음부터 끝까지 봤다. 정말 재밌게 봤는데...이에요..그렇고...정말 재미있어요~!! 이렇게 재밌다!! 이렇게 재밌다` — 반복이 뚜렷하다.
  - `T=0.5, k=10`: `이 영화는 처음으로 한다. 정말 최고인거같다. 정말 재밌었는데 정말 재밌게 봤어요^^ 1997년도 그렇다고? 이렇게 낮게 잘` — 다양하지만 여전히 산만.
  - `T=1.0, k=None`: `이 영화는 적처구ㅇㅇ 명 삽문가 향금 좀 들어간 배슬픈 아이는 철학적인 모습까지 존나어 이해가` — 단어가 깨짐.
- **해석:** decoding은 분포를 바꾸는 장치이지, 분포를 좋게 만드는 장치가 아니다. LM2/LM12의 문장 품질 한계는 temperature·top-k로 해결되지 않았다.
- 한계: LM12 3M parameter, prompt 1개, T>0은 sample 3개뿐이라 “어떤 설정이 더 좋다”는 순위로 해석할 수 없다.

### 8.5 함께 확인 — 한 변수 통제 실험 (4번)

조건: Basic LM2, train 20,000, 3 epoch, 같은 seed, test 5,000. **pooling만** 바꿨다.

| pooling | test acc | negative recall | positive recall |
|---|---:|---:|---:|
| 마지막 non-pad token | 70.00% | 0.654 | 0.745 |
| **non-pad logits 평균** | **75.20%** | **0.687** | **0.816** |

- 바꾼 변수는 pooling 하나이고, backbone·데이터·epoch·lr·seed는 고정했다.
- mean pooling이 두 class recall을 모두 올렸고, 특히 긍정 recall이 0.745→0.816으로 올랐다.
- 한계: NSMC 단일 도메인, seed 1개, test 5k. 초반 위치는 리뷰 앞부분만 보므로 다른 도메인에서는 다를 수 있다.
- 이 실험은 section 4의 B/E와 같은 조건이며, 선택 심화의 “한 변수만 바꾼 통제 실험” 요건을 만족한다.

### 8.6 정리

- 공식 선택 **2번**: full FT는 앞쪽 block에도 partial과 비슷한 크기의 gradient를 보냈고, 이는 pretrained 표현을 흔들 수 있다. 실제 정확도 이득도 거의 없었다.
- 1번: temperature·top-k는 entropy와 top-1 확률을 명확히 바꾸지만, 약한 모델의 문장 품질을 좋게 만들지는 못했다.
- 4번: pooling 하나만 바꿔도 70.00%→75.20%로 큰 차이가 났다. 조건을 고정한 통제 실험의 힘을 보여준다.
