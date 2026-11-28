from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

BASE = Path(__file__).resolve().parent

def main():
    corpus = BASE / 'book.txt'
    target = BASE / 'book-tokenizer.json'
    if target.exists() or (BASE / 'model_weights.pt').exists() or (BASE / 'training_checkpoint.pt').exists():
        raise SystemExit('Back up and move existing tokenizer and weights before retraining.')
    tok = Tokenizer(models.BPE(unk_token='[UNK]'))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train([str(corpus)], trainers.BpeTrainer(vocab_size=15000, min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=['[PAD]', '[UNK]', '[BOS]', '[EOS]']))
    sample = 'Гарри Поттер. Необыкновенное слово!\n  Новый абзац.'
    assert tok.decode(tok.encode(sample).ids) == sample
    tok.save(str(target))
    print('Vocabulary:', tok.get_vocab_size(), '| Round-trip OK')

if __name__ == '__main__':
    main()
