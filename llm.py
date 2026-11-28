import torch
import torch.nn as nn
from tokenizers import Tokenizer
from pathlib import Path

# Загружаем обученный токенизатор
tokenizer = Tokenizer.from_file(str(Path(__file__).with_name("book-tokenizer.json")))
vocab_size = tokenizer.get_vocab_size()

# Параметры модели (подбираем под вашу видеокарту)
d_model = 512      # размерность эмбеддингов
n_heads = 16       # число голов внимания
d_ff = 2048        # размерность полносвязного слоя (FFN)
num_layers = 8     # число блоков декодера
max_seq_len = 256  # максимальная длина последовательности
 

class SimpleDecoderLM(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, d_ff, num_layers, max_seq_len):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids):
        # input_ids: (batch_size, seq_len)
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        positions = torch.arange(0, seq_len, device=device).unsqueeze(0).expand(batch_size, seq_len)
        x = self.token_emb(input_ids) + self.pos_emb(positions)

        # Казуальная маска, чтобы модель не «подсматривала» будущие токены
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=device)

        # Передаём x как tgt и memory с маской для авторегрессии
        hidden = self.decoder(tgt=x, memory=x, tgt_mask=causal_mask, memory_mask=causal_mask)
        logits = self.lm_head(hidden)  # (batch_size, seq_len, vocab_size)
        return logits


# Проверка на тестовом батче
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SimpleDecoderLM(vocab_size, d_model, n_heads, d_ff, num_layers, max_seq_len).to(device)

if __name__ == "__main__":
    print(f"Используем устройство: {device}")
    encoded = tokenizer.encode("Однажды в тихом лесу").ids
    input_ids = torch.tensor([encoded], dtype=torch.long, device=device)

    logits = model(input_ids)
    next_token_id = torch.argmax(logits[:, -1, :], dim=-1).item()
    print("Следующий токен:", tokenizer.decode([next_token_id]))