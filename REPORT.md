# REPORT - mini GPT LLM 구현

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 302 | 1팀 | 이도겸, 유지현, 김예훈 | 팀원 각자 개인 branch에서 Day 2~8 TODO를 모두 구현하고, Pull Request로 서로의 구현을 리뷰한 뒤 팀이 고른 구현 하나를 병합 |

---

## 1. 전체 흐름

### 1.1 그림

```mermaid
flowchart TD
    A["원문 text<br/>'이 영화 정말 좋다'"] --> B["BPE tokenizer (Day 2)<br/>UTF-8 byte → merge → token ID"]
    B --> C["Dataset (Day 3)<br/>input (B, T) / target = 한 칸 shift (B, T)"]
    C --> D["Embedding (Day 3·7)<br/>tok_emb + pos_emb → (B, T, C)"]
    D --> E

    subgraph E["TransformerBlock × N (Day 4~6)"]
        direction TB
        E1["LayerNorm"] --> E2["Causal multi-head attention<br/>q·kᵀ → mask → softmax → v<br/>(B, H, T, T) → (B, T, C)"]
        E2 --> E3["+ shortcut"]
        E3 --> E4["LayerNorm"]
        E4 --> E5["FeedForward<br/>C → 4C → GELU → C"]
        E5 --> E6["+ shortcut"]
    end

    E --> F["final_norm → out_head (Day 7)<br/>logits (B, T, V)"]
    F --> G["cross entropy loss (Day 7)<br/>target과 비교"]
    G -. "loss.backward()<br/>모든 W 수정" .-> D
    F --> H["greedy 생성 (Day 7)<br/>마지막 위치 1등 token 이어 붙이기"]
    F --> I["분류 (Day 8)<br/>out_head 교체 → 마지막 non-pad 위치<br/>logits (B, 2)"]
```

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

### 1.2 단계별 연결 원리

| 단계 | 하는 일 | 입력 → 출력 (shape) | 다음 단계로 이어지는 이유 |
|---|---|---|---|
| text → token (BPE) | 글자를 UTF-8 byte로 쪼개고, 자주 붙는 쌍을 새 token으로 합침 | 문자열 → token ID 목록 | 모델은 숫자만 계산할 수 있고, byte 단위라 어떤 글자도 `<unk>` 없이 표현됩니다. |
| token → Dataset | `max_length` 창을 `stride`씩 밀며 input과 한 칸 민 target을 만듦 | token ID → (B, T), (B, T) | GPT의 문제는 "다음 token 맞히기"라서 원문을 한 칸 밀면 정답이 됩니다. 레이블 없이 학습할 수 있습니다 (자기 지도 학습). |
| Dataset → Embedding | token ID마다 벡터를 꺼내고 위치 벡터를 더함 | (B, T) → (B, T, C) | token 번호는 뜻이 없는 이름표라서, 벡터로 바꿔야 비교·섞기가 가능합니다. 위치 벡터가 없으면 순서를 구분하지 못합니다. |
| Embedding → attention | 각 token이 앞 token들을 얼마나 참고할지(q·k) 비율을 구해 v를 섞음 | (B, T, C) → (B, T, C) | embedding 직후 벡터에는 문맥이 없습니다. attention이 앞 token 정보를 섞어 문맥 벡터를 만들고, causal mask로 미래 token(= 앞 위치의 정답)을 가립니다. |
| attention → GPT | LayerNorm·attention·FeedForward·shortcut을 묶은 Block을 쌓고 out_head로 점수를 냄 | (B, T, C) → (B, T, V) | Block을 쌓을수록 섞인 정보를 다시 섞어 복잡한 관계를 담고, out_head가 위치마다 다음 token 후보별 점수를 냅니다. |
| GPT → loss | 점수와 target으로 cross entropy를 계산하고 backward로 모든 W를 수정 | (B·T, V), (B·T) → 숫자 하나 | 정답 확률이 낮을수록 벌점이 커지고, 그 벌점이 embedding부터 out_head까지 모든 parameter를 고치는 신호가 됩니다. |
| GPT → classification | backbone은 그대로 두고 out_head를 2-class로 바꿔 마지막 non-pad 위치 점수를 씀 | (B, T) → (B, 2) | 사전 학습한 언어 능력을 재사용해 적은 레이블로 분류합니다. causal 구조에서는 마지막 유효 token만 문장 전체를 봅니다. |

---

## 2. 핵심 구현

| 부분 | 핵심 판단 | 틀리기 쉬운 점 |
|---|---|---|
| BPE | 이웃 쌍 빈도를 세고 최다 쌍을 새 token(260~)으로 병합하는 것을 반복합니다. 동률이면 ID가 작은 쌍을 고릅니다. | 병합은 왼쪽부터 두 칸씩 건너뛰어 겹치지 않게(`[5,5,5]` → `[99,5]`). merges 순서가 곧 ID 순서라 encode와 일치해야 합니다. |
| Dataset·Embedding | `range(0, len − max_length, stride)` 창마다 input과 한 칸 민 target을 만들고, token·position embedding을 더합니다. | target이 한 칸 더 필요해 끝값이 `len − max_length`입니다. 위치 벡터가 없으면 순서를 구분하지 못합니다. |
| Attention | `softmax(mask(q·kᵀ) / √D) @ v`. 결과는 다음 token 확률이 아니라 앞 token을 참고하는 비율로 v를 섞은 문맥 벡터입니다. | mask는 softmax 전에 `-inf`로, 대각선은 가리지 않습니다. head 분리는 `view(B,T,H,D)` 후 `transpose(1,2)`, 결합 전 `contiguous()`가 필요합니다. |
| Block·GPT | `x + att(norm1(x))` → `x + ff(norm2(x))`를 쌓고 out_head로 (B, T, V) 점수를 냅니다. loss는 `(B·T, V)`, `(B·T)`로 펼쳐 cross entropy를 계산합니다. | LayerNorm은 마지막 축·`unbiased=False`, FFN에는 GELU가 있어야 비선형이 됩니다. 위치 인덱스는 입력과 같은 device에, 생성은 `context_size`만큼 잘라 넣습니다. |
| 분류 | 전체를 동결하고 out_head를 `Linear(emb_dim, 2)`로 교체한 뒤 마지막 Block·final_norm만 학습합니다. 샘플마다 마지막 non-pad 위치의 점수를 씁니다. | causal 구조라 문장 전체를 본 건 마지막 유효 token뿐입니다. 교재의 `[:, -1, :]`은 짧은 리뷰에서 pad 자리를 읽습니다. |

---

## 3. 검증 결과

| 검증 | 조건 | 결과 | 확인한 것 |
|---|---|---|---|
| 단위 테스트 | `pytest tests/ -v` | **84 passed** (Day 2~7: 73, Day 8: 11) | 모든 TODO 구현 동작 |
| 초기 loss | Smoke, 학습 전 | **5.861** (ln 300 = 5.704) | 무작위 예측이 ln(V) 근처인지 |
| causal mask | MultiHeadAttention, T=5 | 대각선 위 weight 전부 0, 미래 token을 바꿔도 과거 출력 동일 **True** | 미래 정보가 새지 않는지 |
| tiny-batch overfit | batch 1개, 200 step | **5.718 → 0.0030** | loss에서 모든 parameter까지 기울기가 연결되는지 |

---

## 4. 규모별 실행

| 규모 | vocab / context | emb / heads / layers | parameter | step | train loss | val loss |
|---|---|---|---:|---:|---|---|
| Smoke | 300 / 32 | 64 / 4 / 2 | 140,160 | 67 | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 / 64 | 128 / 4 / 2 | 660,224 | 800 | 7.058 → 5.440 | 7.064 → 5.633 |
| Basic | 3000 / 128 | 192 / 6 / 4 | 2,954,112 | 약 600 | 약 8.16 → 6.76 | 약 8.16 → 6.80 |

- 환경: 로컬 Windows CPU (torch 2.15.0). Basic 값은 `loss_basic.png`에서 읽은 근사값입니다.
- loss: 세 규모 모두 ln(V) 근처에서 시작해 train·val이 함께 내려갔습니다. Light는 마지막에 val과 차이가 벌어지기 시작했고, Basic은 2 epoch 끝에서도 계속 내려가는 중이라 학습이 더 필요합니다.
- 생성 (`이 영화는`, greedy): Smoke는 `�`만 반복했습니다(한글 byte 3개를 다 못 만듦). Light는 `이 영화는건가 있는 이야기…`처럼 글자는 만들지만 같은 조각을 반복합니다.

**감성 분류 (NSMC, 마지막 block + final_norm + out_head만 학습)**

| backbone | 조건 | train / val 정확도 | loss (train / val) |
|---|---|---|---|
| Smoke | 2,000 / 500, 2 epoch | 55.00% / 49.69% | 0.691 / 0.699 |
| Light | 4,000 / 800, 3 epoch | 67.50% / 56.25% | 0.480 / 0.712 |

- Smoke는 loss가 ln 2 = 0.693에 머물러 찍기 수준이고, Light는 예시 5문장 중 4개를 맞혔습니다(예: "블랙 코미디가 싫어요." → 부정 ✅, "개재미없다. 감독의 연출력의 한계" → 긍정 ❌).
- padding 비교: 같은 문장에 pad 2개/8개를 붙였을 때 마지막 non-pad 위치는 결과 동일 **True**, 교재의 `[:, -1, :]`는 **False**. 마지막 칸이 pad일 수 있어 실제 마지막 token 위치를 써야 합니다.

---

## 6. 참고와 AI 사용

| 출처 | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 | 『밑바닥부터 만들면서 배우는 LLM』 1~6장의 BPE, Dataset, self-attention, causal mask, multi-head, LayerNorm·GELU·shortcut, GPTModel, loss·생성, 분류 미세 튜닝 | 각 Day의 교재 범위를 읽고 과제 문서의 "교재와 다른 점" 확인 | 과제 문서의 손계산 예시와 단위 테스트로 대조 |
| 강의 | 학습 대상이 되는 W의 범위, 내적과 유사도, causal mask의 위치, multi-head shape 흐름과 W_O의 의미, FeedForward의 역할, 사전 학습 이후 단계 | 교재 3~4장 정리 | 구현 코드의 shape 흐름과 대조 |
| AI | token·벡터·embedding의 차이, BPE 반복 병합, input·target shift의 의미 | 교재 1~2장과 과제 문서 정리 | `"aaabdaaabac"` merge 순서와 슬라이딩 윈도 예시를 손으로 따라 계산 |
| AI | q·k·v의 역할, 내적·exp·softmax·√D, causal mask 기준, head 분리·결합과 out_proj | 교재 3장 그림 3-7의 예시 수치를 직접 계산 | 3 token × 2~4칸 벡터로 score → mask → weight → context를 손계산하고 노트북 출력과 비교 |
| AI | LayerNorm·FeedForward·shortcut이 필요한 이유, Block 안의 데이터 흐름, loss와 backward의 흐름 | 교재 4~5장 정리 | 작은 벡터로 평균·분산·정규화와 cross entropy를 손계산하고 테스트로 확인 |
| AI | 개념 확인 | 교재와 AI 답변 비교 | AI 답변 확인 |


---

## 7. 회고

### 이해한 개념
- token은 의미 없는 번호이고, embedding을 거쳐야 비교·섞기가 가능한 벡터가 됩니다.
- 정답이 원문 안에 있으므로, 원문을 한 칸 미는 것만으로 레이블 없이 학습할 수 있습니다.
- attention의 softmax 결과는 다음 token 확률이 아니라 "다른 token을 얼마나 참고할지" 비율이고, 실제로 섞이는 것은 value입니다. 다음 token 예측은 맨 끝의 out_head에서 합니다.
- head 분리는 token 수가 아니라 벡터 칸을 나누는 것이고, 계산 방법은 같아도 W의 다른 부분을 쓰기 때문에 head마다 다른 관계를 봅니다.
- shortcut은 원본 벡터에 수정분을 더해 가는 구조라서, 원래 뜻을 유지하면서 문맥 정보를 덧붙이고 기울기도 잘 흐릅니다.
- head, attention, Block의 모든 부품은 logits를 만드는 과정이고, loss 하나에서 시작한 backward가 embedding까지 모든 W를 함께 고칩니다.
- 분류는 사전 학습한 backbone을 재사용하고 마지막 층만 바꾸는 미세 튜닝이며, causal 구조 때문에 마지막 유효 위치를 써야 합니다.

### 남은 질문
- 학습된 모델에서 head마다 실제로 어떤 패턴을 보는지
- Basic으로 규모를 키우면 생성 문장과 loss가 얼마나 달라지는지
- 사전 학습한 backbone을 분류에 재사용할 때 동결 범위에 따라 결과가 어떻게 달라지는지
- 질문에 답하는 모델을 만들려면 지시 미세 튜닝과 선호 학습을 어떻게 적용하는지

### 다시 구현한다면
- 함수 하나를 쓸 때마다 해당 테스트를 바로 실행해 오타 같은 오류를 일찍 찾겠습니다.
- head 분리 시 `view(B, T, H, D)` 후 `transpose(1, 2)` 순서와, mask를 `[:T, :T]`로 자르고 softmax 전에 적용했는지를 먼저 확인하겠습니다.
- 터미널과 노트북 모두 `gpt-lab` 환경인지 먼저 확인하고, 노트북은 위에서부터 차례로 실행하겠습니다.
- 학습 결과(loss 출력)는 실행 직후 바로 REPORT에 기록하겠습니다.