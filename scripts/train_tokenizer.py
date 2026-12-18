import json
import time
from pathlib import Path

from cs336_basics.bpe_imp import train_bpe


def main():
    start = time.time()
    print("Training on TinyStories with a target vocabulary of 10,000 tokens...", flush=True)

    vocab, merges = train_bpe(
        input_path="data/TinyStoriesV2-GPT4-train.txt",
        vocab_size=10000,
        special_tokens=["<|endoftext|>"],
    )

    output_dir = Path("data/tinystories_tokenizer")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save vocabulary
    with open(output_dir / "vocab.json", "w") as f:
        json.dump(
            {str(k): v.hex() for k, v in vocab.items()},
            f,
        )

    # Save merges
    with open(output_dir / "merges.json", "w") as f:
        json.dump(
            [[a.hex(), b.hex()] for a, b in merges],
            f,
        )

    print(f"Vocabulary size: {len(vocab)}")
    print(f"Number of merges: {len(merges)}")
    print(f"Training time: {time.time() - start:.2f}s")


if __name__ == "__main__":
    main()