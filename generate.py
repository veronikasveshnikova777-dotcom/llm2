import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from llm import model, tokenizer


BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = BASE_DIR / "model_weights.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if not CHECKPOINT_PATH.is_file():
    raise FileNotFoundError(f"Model weights not found: {CHECKPOINT_PATH}")

model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True))
model = model.to(DEVICE)
model.eval()


@torch.no_grad()
def generate_text(
    prompt: str,
    max_new_tokens: int = 50,
    temperature: float = 0.8,
    top_k: int | None = 40,
    block_size: int = 128,
    stream: bool = False,
) -> str:
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be positive or None")

    input_ids = tokenizer.encode(prompt).ids
    if not input_ids:
        raise ValueError("Prompt must contain at least one token")

    has_output = False
    if stream:
        prompt_text = tokenizer.decode(input_ids)
        print(prompt_text, end="", flush=True)
        has_output = bool(prompt_text)

    generated = torch.tensor([input_ids], dtype=torch.long, device=DEVICE)

    for _ in range(max_new_tokens):
        context = generated[:, -block_size:]
        logits = model(context)[:, -1, :] / temperature

        if top_k is not None:
            threshold = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
            logits = logits.masked_fill(logits < threshold, -float("inf"))

        probabilities = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1)
        generated = torch.cat((generated, next_token), dim=1)

        if stream:
            token_text = tokenizer.decode([next_token.item()])
            if token_text:
                print((" " if has_output else "") + token_text, end="", flush=True)
                has_output = True

    return tokenizer.decode(generated[0].tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with the trained language model")
    parser.add_argument("prompt", help="Text to continue")
    parser.add_argument("--tokens", type=int, default=100, help="Number of new tokens")
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    generate_text(args.prompt, args.tokens, args.temperature, args.top_k, stream=True)
    print()


if __name__ == "__main__":
    main()