import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
from pathlib import Path
from llm import model, vocab_size

# Загружаем токенизатор и текст
BASE_DIR = Path(__file__).resolve().parent
tokenizer = Tokenizer.from_file(str(BASE_DIR / "book-tokenizer.json"))
with open(BASE_DIR / "book.txt", "r", encoding="utf-8") as f:
    text = f.read()

token_ids = tokenizer.encode(text).ids


class TextChunkDataset(Dataset):
    def __init__(self, ids, block_size):
        self.ids = ids
        self.block_size = block_size
        # Нарезаем на перекрывающиеся окна шагом block_size
        self.num_chunks = max(1, (len(ids) + block_size - 2) // block_size)

    def __len__(self):
        return self.num_chunks

    def __getitem__(self, idx):
        start = idx * self.block_size
        chunk = self.ids[start : start + self.block_size + 1]
        # Дополняем нулями, если последний кусок короче block_size + 1
        if len(chunk) < self.block_size + 1:
            chunk = chunk + [0] * (self.block_size + 1 - len(chunk))
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


# Настройки под 4 ГБ VRAM
block_size = 256
batch_size = 16
grad_accum_steps = 4  # эффективный батч = 64
epochs = 130
lr = 3e-4

dataset = TextChunkDataset(token_ids, block_size)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

checkpoint_path = BASE_DIR / "model_weights.pt"
if checkpoint_path.is_file():
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    print(f"Loaded existing weights from {checkpoint_path}")
else:
    print("No existing weights found; starting from a new model")

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
use_amp = device == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

model.train()
for epoch in range(epochs):
    total_loss = 0.0
    optimizer.zero_grad()

    for step, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x)  # (batch, seq_len, vocab_size)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss = loss / grad_accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum_steps

    avg_loss = total_loss / max(1, len(loader))
    print(f"Epoch {epoch + 1}/{epochs} | Loss: {avg_loss:.4f}")
    torch.save(model.state_dict(), checkpoint_path)