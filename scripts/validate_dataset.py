from pathlib import Path
from itertools import islice

import numpy as np
import torch

from cs336_basics.bpe_imp import BPETokenizer
from cs336_basics.data_loader import get_batch
from encode_dataset import iter_documents


tokenizer = BPETokenizer.from_files(
    "data/tinystories_tokenizer/vocab.json",
    "data/tinystories_tokenizer/merges.json",
    special_tokens=["<|endoftext|>"],
)


def validate(binary_path, text_path):

    print(f"\nValidating {binary_path}")

    # 1. Validate binary file
    file_size = Path(binary_path).stat().st_size

    assert file_size > 0
    assert file_size % 2 == 0

    dataset = np.memmap(
        binary_path,
        dtype="<u2",
        mode="r",
    )

    print(f"Total tokens: {len(dataset):,}")
    print(f"File size: {file_size / 1e6:.2f} MB")

    # 2. Validate token range
    min_id = int(dataset.min())
    max_id = int(dataset.max())

    assert min_id >= 0
    assert max_id < len(tokenizer.vocab)

    print(f"Token ID range: [{min_id}, {max_id}]")

    # 3. Validate encoding and decoding
    original = "".join(
        islice(iter_documents(text_path), 3)
    )

    expected = tokenizer.encode(original)
    actual = dataset[:len(expected)].tolist()

    assert actual == expected
    assert tokenizer.decode(actual) == original

    print("Encoding and decoding: PASSED")

    # 4. Validate data loader
    x, y = get_batch(
        dataset,
        batch_size=4,
        context_length=128,
        device="cpu",
    )

    assert x.shape == (4, 128)
    assert y.shape == (4, 128)

    assert x.dtype == torch.long
    assert y.dtype == torch.long

    assert torch.equal(x[:, 1:], y[:, :-1])

    print("Data Loader: PASSED")
    print("All checks: PASSED")


validate(
    "data/train.bin",
    "data/TinyStoriesV2-GPT4-train.txt",
)

validate(
    "data/valid.bin",
    "data/TinyStoriesV2-GPT4-valid.txt",
)