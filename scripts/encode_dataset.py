from itertools import islice
from pathlib import Path

import numpy as np

from cs336_basics.bpe_imp import BPETokenizer


SPECIAL_TOKEN = "<|endoftext|>"


def iter_documents(path):
    buffer = ""

    with open(path, "r", encoding="utf-8", newline="") as f:
        while chunk := f.read(1024 * 1024):
            buffer += chunk
            parts = buffer.split(SPECIAL_TOKEN)

            for part in parts[:-1]:
                yield part + SPECIAL_TOKEN

            buffer = parts[-1]

        if buffer:
            yield buffer


def encode_dataset(tokenizer, input_path, output_path):

    tokens = tokenizer.encode_iterable(
        iter_documents(input_path)
    )

    total_tokens = 0

    with open(output_path, "wb") as f:

        while True:
            batch = np.fromiter(
                islice(tokens, 1_000_000),
                dtype="<u2",
            )

            if batch.size == 0:
                break

            f.write(batch.tobytes())
            total_tokens += batch.size

            print(
                f"Encoded {total_tokens:,} tokens",
                flush=True,
            )

    print(f"Saved {total_tokens:,} tokens to {output_path}")


def main():
    tokenizer_dir = Path("data/tinystories_tokenizer")

    tokenizer = BPETokenizer.from_files(
        tokenizer_dir / "vocab.json",
        tokenizer_dir / "merges.json",
        special_tokens=[SPECIAL_TOKEN],
    )

    encode_dataset(
        tokenizer,
        "data/TinyStoriesV2-GPT4-train.txt",
        "data/train.bin",
    )

    encode_dataset(
        tokenizer,
        "data/TinyStoriesV2-GPT4-valid.txt",
        "data/valid.bin",
    )


if __name__ == "__main__":
    main()