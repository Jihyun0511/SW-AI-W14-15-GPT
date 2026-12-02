# TODO / 아이디어

## BPE 학습 최적화 (선택 실험)

현재 `BPETokenizer.train`은 naive BPE다.

- merge마다 `get_pair_counts(ids)`로 전체 pair를 다시 세고, `merge_pair(ids, ...)`로 전체 sequence를 다시 훑는다.
- 복잡도는 대략 `O(V × T)` (V: merge 횟수, T: corpus token 수).
- Basic 규모(약 140만 자, vocab 3000)에서 오래 걸리는 원인이다.

### 개선 아이디어

1. **국소 업데이트 + 우선순위 큐**
   - merge가 일어난 위치 주변의 pair만 갱신한다.
   - 최빈 pair는 heap으로 관리하고, lazy deletion으로 stale entry를 무시한다.
   - merge 하나당 전체 T가 아니라, 그 pair가 나타난 위치 수에 비례한다.

2. **단어 빈도 기반 BPE**
   - 원문 전체를 byte sequence로 두지 않고, 먼저 단어 단위로 나눠 고유 단어와 빈도를 센다.
   - 고유 단어에 대해서만 merge하고, pair count에 단어 빈도를 가중치로 준다.
   - GPT-2/SentencePiece 계열이 쓰는 방식에 가깝다.

### 주의

- 제출용 `src/bpe.py`는 테스트가 기대하는 merge 순서, tie-break(`count, -first_id, -second_id`), 빈도 2 미만 중단 조건을 유지해야 한다.
- 최적화는 **별도 브랜치/파일**에서 실험하고, 제출 구현은 그대로 둔다.
- 동일 corpus와 `vocab_size`에서 naive 결과와 `merges`가 같은지 비교한다.
- 학습 시간, merge 수, encode 결과를 함께 기록한다.

### 검증 예시

```bash
# naive 결과와 최적화 결과의 merges 비교
python - <<'PY'
from bpe import BPETokenizer
corpus = open('data/nsmc_lm_train.txt', encoding='utf-8').read()[:5000]
a = BPETokenizer(300).train(corpus)
# b = OptimizedBPETokenizer(300).train(corpus)
# assert a.merges == b.merges
print(len(a.merges), a.merges[:5])
PY
```

---

## 선택 실험 (추천 1·3·4)

### 1. BPE vocabulary 크기 비교 (300 vs 1000 vs 3000)

- 같은 corpus에서 `BPETokenizer(vocab_size)`를 300/1000/3000으로 각각 학습한다.
- 비교 지표:
  - tokenizer 학습 시간
  - `len(tokenizer.encode(corpus)) / len(corpus)` (tokens per char)
  - 같은 문장의 token 수 (예: `"이 영화는 정말 좋았다"`)
  - merge 수
- 가능하면 같은 모델 config에서 짧게 학습해 validation loss도 비교한다.
- 주의: vocab_size가 다르면 모델의 `vocab_size`도 함께 바꿔야 한다 (`assert_vocab_match`).

### 3. Attention heatmap

- `MultiHeadAttention(..., return_attention_weights=True)`로 `(B, H, T, T)` weight를 얻는다.
- 같은 문장에서 `causal_mask=True/False`를 비교해 상삼각이 0인지 확인한다.
- `"The animal didn't cross the street because it was too tired"` 같은 문장으로 `it` 위치의 head별 weight를 표/히트맵으로 관찰한다.
- 기록: mask 적용 전/후, head별로 주목한 token, `test_changing_future_does_not_change_past`와 연결.

### 4. 마지막 non-pad vs `[:, -1, :]` 비교

- 같은 리뷰에 padding을 2개 vs 8개 붙여 `last_token_logits` 결과가 같은지 확인한다.
- `model(input)[:, -1, :]`를 쓰면 padding 위치를 읽어 결과가 달라지는지 비교한다.
- 기록: 두 방식의 logits/예측 차이, Day 8 테스트와 연결.
