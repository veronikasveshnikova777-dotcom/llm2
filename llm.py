from pathlib import Path
import torch
from torch import nn
from tokenizers import Tokenizer

BASE = Path(__file__).resolve().parent
max_seq_len = 512
d_model, n_heads, d_ff, num_layers = 512, 16, 2048, 12

def load_tokenizer():
    return Tokenizer.from_file(str(BASE / 'book-tokenizer.json'))

class SimpleDecoderLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout=0.1,
            activation='gelu', batch_first=True, norm_first=True)
        self.decoder = nn.TransformerEncoder(layer, num_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init)
        self.lm_head.weight = self.token_emb.weight
        self.register_buffer('causal_mask', torch.ones(max_seq_len, max_seq_len, dtype=torch.bool).triu(1), persistent=False)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.MultiheadAttention):
            nn.init.normal_(m.in_proj_weight, std=0.02)
            nn.init.zeros_(m.in_proj_bias)

    def forward(self, input_ids, last_only=False):
        n = input_ids.size(1)
        if not 1 <= n <= max_seq_len:
            raise ValueError('Invalid context length')
        x = self.token_emb(input_ids) + self.pos_emb(torch.arange(n, device=input_ids.device))
        x = self.decoder(x, mask=self.causal_mask[:n, :n], is_causal=True)
        return self.lm_head(x[:, -1:, :] if last_only else x)
