"""
GPT 모델 구성 요소.  (교재 4장)

[학생 구현] LayerNorm.forward, FeedForward.__init__, TransformerBlock.forward,
            GPTModel.forward, generate_text_simple
[제공]     GELU, LayerNorm·TransformerBlock·GPTModel의 __init__

속성 이름은 교재와 같습니다.
  LayerNorm: scale, shift / TransformerBlock: att, ff, norm1, norm2, drop_shortcut
  GPTModel: tok_emb, pos_emb, drop_emb, trf_blocks, final_norm, out_head
finetune.py와 테스트가 이 이름으로 접근하니 바꾸지 마세요.
"""
import torch
import torch.nn as nn

try:
    from .attention import MultiHeadAttention
except ImportError:
    from attention import MultiHeadAttention


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        """
        TODO (3줄): 마지막 차원(feature)의 평균과 분산으로 정규화한 뒤 scale/shift를 적용합니다.

            out = scale * (x - mean) / sqrt(var + eps) + shift

        주의:
        - batch 차원이 아니라 **마지막 차원**을 정규화합니다. dim=-1, keepdim=True
        - 분산은 unbiased=False (편향 분산)를 씁니다. nn.LayerNorm과 수치를 맞추기 위함입니다.
        - `return x`로 두면 shape 테스트는 통과하지만 평균/표준편차 테스트에서 잡힙니다.
        """
        # 역할: 단어 벡터 하나의 칸들끼리 평균 0, 분산 1로 맞춘 뒤 scale/shift로 조정
        mean = x.mean(dim=-1, keepdim=True)                     # 마지막 축(칸들)의 평균
        var = x.var(dim=-1, keepdim=True, unbiased=False)       # 마지막 축의 분산 (n으로 나눔)
        return self.scale * (x - mean) / torch.sqrt(var + self.eps) + self.shift


class GELU(nn.Module):
    """[제공] 교재 4.3의 tanh 근사 GELU. ReLU와 달리 음수 입력에도 작은 기울기가 남습니다."""

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # TODO (약 5줄): self.layers를 nn.Sequential로 정의합니다.
        #
        #     (..., emb_dim) -> Linear -> (..., 4 * emb_dim) -> GELU -> Linear -> (..., emb_dim)
        #
        # 각 token 벡터를 독립적으로 4배 크기로 확장하고, 비선형 변환한 뒤, 원래 크기로 줄입니다.
        # 활성화 함수를 빼면 두 Linear가 하나의 선형 변환이 되어 비선형성 테스트에서 잡힙니다.
        
        # 역할: 단어마다 따로 4배로 넓혔다가 → GELU로 비선형 변환 → 원래 크기로 줄임
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),   # 확장: emb_dim → 4×emb_dim
            GELU(),                                           # 비선형 (없으면 Linear 두 개 = Linear 하나)
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),   # 축소: 4×emb_dim → emb_dim
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"], d_out=cfg["emb_dim"],
            context_length=cfg["context_length"], num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"], qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        """
        TODO (약 8줄): pre-LN + shortcut(residual) 구조입니다.

            attention 경로:  norm1 -> att -> drop_shortcut -> 입력을 더함
            FFN 경로:        norm2 -> ff  -> drop_shortcut -> 입력을 더함

        각 경로에 들어가기 직전의 x를 shortcut으로 보관했다가 마지막에 더합니다.
        shortcut을 빼도 shape 테스트는 통과하지만 residual 테스트에서 잡힙니다.
        """
        # 역할: pre-LN + shortcut. 원본을 보관 → (정규화 → 부품 → dropout) → 원본에 더하기를 두 번
        # attention 경로: 단어끼리 정보 주고받기
        shortcut = x                  # 원본 보관
        x = self.norm1(x)             # 크기 맞추기
        x = self.att(x)               # Day 5 MultiHeadAttention
        x = self.drop_shortcut(x)     # 학습 때만 일부 끄기
        x = x + shortcut              # 원본에 더하기

        # FeedForward 경로: 단어마다 혼자 정리하기
        shortcut = x                  # 지금 값을 다시 보관
        x = self.norm2(x)             # 크기 맞추기
        x = self.ff(x)                # FeedForward
        x = self.drop_shortcut(x)
        x = x + shortcut              # 보관한 값에 더하기
        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        """
        TODO (약 7줄): token ID에서 logits까지 계산합니다.

            in_idx (B, T)
            -> token embedding (B, T, C) + position embedding (T, C)   브로드캐스팅으로 더함
            -> drop_emb -> trf_blocks -> final_norm
            -> out_head -> logits (B, T, vocab_size)

        - 위치 인덱스는 0..T-1입니다. 입력과 같은 device에 만들어야 GPU에서 오류가 나지 않습니다.
        - logits는 softmax 전 점수입니다. loss는 train.py의 calc_loss_batch에서 계산합니다.
        """
        # 역할: token ID → (단어 뜻 + 위치) 벡터 → Block들 → 마지막 정규화 → vocab 크기 점수(logits)
        B, T = in_idx.shape                                          # 문장 수, 문장 길이
        tok_embeds = self.tok_emb(in_idx)                            # 단어 뜻 벡터     (B, T, C)
        pos_embeds = self.pos_emb(torch.arange(T, device=in_idx.device))  # 위치 0..T-1 벡터  (T, C)
        x = tok_embeds + pos_embeds                                  # 더하기 (B개 문장에 같은 위치 벡터가 더해짐)
        x = self.drop_emb(x)                                         # 학습 때만 일부 끔
        x = self.trf_blocks(x)                                       # TransformerBlock × n_layers (Day 4~6)
        x = self.final_norm(x)                                       # 마지막 LayerNorm
        logits = self.out_head(x)                                    # 위치마다 다음 token 점수  (B, T, V)
        return logits


def generate_text_simple(model, idx, max_new_tokens, context_size):
    """
    TODO (약 7줄): greedy 방식으로 max_new_tokens개를 이어 붙입니다.  (교재 4.7)

    max_new_tokens번 반복하면서:
      1) idx의 뒤쪽 context_size개만 잘라 model에 넣는다   (context window 초과 방지)
      2) 마지막 위치의 logits만 꺼낸다
      3) 가장 점수가 높은 token 하나를 고른다              (B, 1) 모양 유지
      4) idx 뒤에 이어 붙인다

    Args:    idx (B, T)
    Returns: (B, T + max_new_tokens)

    생성 중에는 gradient가 필요 없으므로 torch.no_grad()로 감쌉니다.
    temperature/top-k를 붙인 확장판은 train.py의 generate()로 제공됩니다.
    """
    # 역할: 한 번에 token 하나씩, 점수 1등을 골라 뒤에 이어 붙이기를 max_new_tokens번 반복
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]                  # 뒤쪽 context_size개만 (위치 벡터 개수 초과 방지)
        with torch.no_grad():                              # 생성은 학습이 아니라 기울기 계산 안 함
            logits = model(idx_cond)                       # (B, T, V)
        logits = logits[:, -1, :]                          # 마지막 위치의 점수만   (B, V)
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # 점수 1등 token        (B, 1)
        idx = torch.cat((idx, idx_next), dim=1)            # 뒤에 이어 붙이기        (B, T+1)
    return idx
