from pathlib import Path
 
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer


BASE_DIR = Path(__file__).resolve().parent
CORPUS_PATH = BASE_DIR / "book.txt"
TOKENIZER_PATH = BASE_DIR / "book-tokenizer.json"


if not CORPUS_PATH.is_file():
    raise FileNotFoundError(f"Corpus not found: {CORPUS_PATH}")

# Train a byte-pair encoding tokenizer directly on the text corpus.
tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = Whitespace()

trainer = BpeTrainer(
    vocab_size=15000,
    special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"],
)
tokenizer.train([str(CORPUS_PATH)], trainer)
tokenizer.save(str(TOKENIZER_PATH))

# Quick verification.
encoding = tokenizer.encode("Гарри Поттер")
print(f"Loaded corpus: {CORPUS_PATH}")
print(f"Saved tokenizer: {TOKENIZER_PATH}")
print(f"Tokens: {encoding.tokens}")