from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
import json
import os
import regex as re
import heapq
import multiprocessing as mp
from collections import defaultdict
from cs336_basics.pretokenization_example import (
    find_chunk_boundaries,
)


def _count_chunk(args):
    path, start, end, special_tokens = args

    with open(path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8")

    if len(special_tokens) == 1:
        parts = text.split(special_tokens[0])
    else:
        parts = _split_by_special_tokens(
            text, special_tokens
        )

    specials = set(special_tokens)
    counts = Counter()

    for part in parts:
        if part not in specials:
            counts.update(
                match.group(0)
                for match in GPT2_PAT.finditer(part)
            )

    return counts


def _parallel_pretokenize(
    input_path,
    special_tokens,
    num_workers=4,
):
    file_size = os.path.getsize(input_path)

    # Small files or multiple special tokens
    if (
        file_size < 16 * 1024 * 1024
        or len(special_tokens) != 1
    ):
        counts = _count_chunk(
            (input_path, 0, file_size, special_tokens)
        )
    else:
        with open(input_path, "rb") as f:
            boundaries = find_chunk_boundaries(
                f,
                num_workers,
                special_tokens[0].encode("utf-8"),
            )

        jobs = [
            (input_path, start, end, special_tokens)
            for start, end in zip(
                boundaries[:-1], boundaries[1:]
            )
        ]

        counts = Counter()

        with mp.Pool(num_workers) as pool:
            for result in pool.imap_unordered(
                _count_chunk, jobs
            ):
                counts.update(result)

    return Counter({
        tuple(word.encode("utf-8")): freq
        for word, freq in counts.items()
    })


class _HeapEntry:
    def __init__(self, pair, count, vocab):
        self.pair = pair
        self.count = count
        self.key = (
            count,
            vocab[pair[0]],
            vocab[pair[1]],
        )

    def __lt__(self, other):
        return self.key > other.key

GPT2_PAT = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
  )

def _split_by_special_tokens(text: str, special_tokens: list[str]) -> list[str]:
  """按 special_tokens 切分文本，保留特殊 token 作为独立片段。"""
  if not text or not special_tokens:
    return [text] if text else []

  # 较长的 special token 排在前面，避免前缀误匹配
  sorted_specials = sorted(set(special_tokens), key=len, reverse=True)
  pattern = "(" + "|".join(re.escape(tok) for tok in sorted_specials) + ")"
  return [part for part in re.split(pattern, text) if part]


def _word_pair_counts(
    word_counts: Counter[tuple[int, ...]],
) -> Counter[tuple[int, int]]:
  """基于词频表统计相邻 token pair 的加权出现次数。"""
  pair_counts: Counter[tuple[int, int]] = Counter()
  for word, freq in word_counts.items():
    if len(word) < 2 or freq <= 0:
      continue
    for i in range(len(word) - 1):
      pair_counts[(word[i], word[i + 1])] += freq
  return pair_counts


def _merge_pair_in_word_counts(
    word_counts: Counter[tuple[int, ...]],
    pair: tuple[int, int],
    new_id: int,
) -> Counter[tuple[int, ...]]:
  """在词频表中把所有出现的 pair=(a, b) 替换为 new_id，并合并相同的词以减少后续扫描量。"""
  a, b = pair
  updated: Counter[tuple[int, ...]] = Counter()

  for word, freq in word_counts.items():
    if len(word) < 2:
      updated[word] += freq
      continue

    new_tokens: list[int] = []
    i = 0
    n = len(word)
    changed = False
    while i < n:
      if i < n - 1 and word[i] == a and word[i + 1] == b:
        new_tokens.append(new_id)
        i += 2
        changed = True
      else:
        new_tokens.append(word[i])
        i += 1

    updated[tuple(new_tokens) if changed else word] += freq

  return updated

def train_bpe(
    input_path,
    vocab_size,
    special_tokens=None,
):
    special_tokens = special_tokens or []

    vocab = {i: bytes([i]) for i in range(256)}

    for token in special_tokens:
        token_bytes = token.encode("utf-8")
        if token_bytes not in vocab.values():
            vocab[len(vocab)] = token_bytes

    print("Starting pre-tokenization...", flush=True)

    word_counts = _parallel_pretokenize(
        input_path,
        special_tokens,
        num_workers=4,
    )

    print(
        f"Unique pre-tokens: {len(word_counts)}",
        flush=True,
    )

    words = list(word_counts.keys())
    frequencies = list(word_counts.values())

    pair_counts = Counter()
    pair_to_words = defaultdict(set)

    # Build initial pair index
    for word_id, word in enumerate(words):
        for pair in zip(word, word[1:]):
            pair_counts[pair] += frequencies[word_id]
            pair_to_words[pair].add(word_id)

    heap = [
        _HeapEntry(pair, count, vocab)
        for pair, count in pair_counts.items()
    ]

    heapq.heapify(heap)

    merges = []

    while len(vocab) < vocab_size and heap:

        entry = heapq.heappop(heap)
        best_pair = entry.pair

        # Ignore stale heap entries
        if (
            pair_counts[best_pair] != entry.count
            or entry.count <= 0
        ):
            continue

        a, b = best_pair
        new_id = len(vocab)

        merges.append((vocab[a], vocab[b]))
        vocab[new_id] = vocab[a] + vocab[b]

        affected_words = list(pair_to_words[best_pair])
        touched_pairs = set()

        for word_id in affected_words:

            old_word = words[word_id]
            freq = frequencies[word_id]

            old_pairs = Counter(
                zip(old_word, old_word[1:])
            )

            # Merge selected pair
            new_word = []
            i = 0

            while i < len(old_word):
                if (
                    i + 1 < len(old_word)
                    and old_word[i] == a
                    and old_word[i + 1] == b
                ):
                    new_word.append(new_id)
                    i += 2
                else:
                    new_word.append(old_word[i])
                    i += 1

            new_word = tuple(new_word)
            words[word_id] = new_word

            new_pairs = Counter(
                zip(new_word, new_word[1:])
            )

            # Incrementally update pair counts
            for pair in old_pairs.keys() | new_pairs.keys():

                delta = (
                    new_pairs[pair] - old_pairs[pair]
                ) * freq

                if delta != 0:
                    pair_counts[pair] += delta
                    touched_pairs.add(pair)

                if pair in new_pairs:
                    pair_to_words[pair].add(word_id)
                else:
                    pair_to_words[pair].discard(word_id)

        # Update priority queue
        for pair in touched_pairs:
            if pair_counts[pair] > 0:
                heapq.heappush(
                    heap,
                    _HeapEntry(
                        pair,
                        pair_counts[pair],
                        vocab,
                    ),
                )
            else:
                del pair_counts[pair]

        if len(merges) % 500 == 0:
            print(
                f"Vocabulary: {len(vocab)}/{vocab_size}",
                flush=True,
            )

    return vocab, merges


class BPETokenizer:
  def __init__(
      self,
      vocab: dict[int, bytes],
      merges: list[tuple[bytes, bytes]],
      special_tokens: list[str] | None = None,
  ) -> None:
    self.vocab = dict(vocab)
    self.merges = list(merges)
    self.special_tokens = list(special_tokens) if special_tokens else []

    self.bytes_to_id: dict[bytes, int] = {b: idx for idx, b in self.vocab.items()}
    self.merge_ranks: dict[tuple[bytes, bytes], int] = {
        pair: rank for rank, pair in enumerate(self.merges)
    }

    # 若传入了 special_tokens 但 vocab 里还没收录，按需补齐映射
    next_id = (max(self.vocab.keys()) + 1) if self.vocab else 0
    for tok in self.special_tokens:
      tok_bytes = tok.encode("utf-8")
      if tok_bytes not in self.bytes_to_id:
        while next_id in self.vocab:
          next_id += 1
        self.vocab[next_id] = tok_bytes
        self.bytes_to_id[tok_bytes] = next_id
        next_id += 1

    self._special_bytes_to_id: dict[bytes, int] = {
        tok.encode("utf-8"): self.bytes_to_id[tok.encode("utf-8")]
        for tok in self.special_tokens
    }

  def _encode_normal_bytes(self, raw_bytes: bytes) -> list[int]:
    if not raw_bytes:
      return []

    tokens: list[bytes] = [bytes([b]) for b in raw_bytes]

    while len(tokens) >= 2:
      best_pair: tuple[bytes, bytes] | None = None
      best_rank: int | None = None

      for i in range(len(tokens) - 1):
        pair = (tokens[i], tokens[i + 1])
        rank = self.merge_ranks.get(pair)
        if rank is not None and (best_rank is None or rank < best_rank):
          best_rank = rank
          best_pair = pair

      if best_pair is None:
        break

      merged: list[bytes] = []
      i = 0
      n = len(tokens)
      while i < n:
        if (
            i < n - 1
            and tokens[i] == best_pair[0]
            and tokens[i + 1] == best_pair[1]
        ):
          merged.append(best_pair[0] + best_pair[1])
          i += 2
        else:
          merged.append(tokens[i])
          i += 1
      tokens = merged

    return [self.bytes_to_id[tok] for tok in tokens]

  def encode(self, text: str) -> list[int]:
    if not text:
      return []

    ids: list[int] = []
    parts = _split_by_special_tokens(text, self.special_tokens)

    for part in parts:
      part_bytes = part.encode("utf-8")

      if part_bytes in self._special_bytes_to_id:
        ids.append(self._special_bytes_to_id[part_bytes])
      else:
        # GPT-2 pre-tokenization before BPE merging.
        for match in GPT2_PAT.finditer(part):
          piece_bytes = match.group(0).encode("utf-8")
          ids.extend(self._encode_normal_bytes(piece_bytes))

    return ids
    # if not text:
    #   return []

    # ids: list[int] = []
    # parts = _split_by_special_tokens(text, self.special_tokens)

    # for part in parts:
    #   part_bytes = part.encode("utf-8")
    #   if part_bytes in self._special_bytes_to_id:
    #     ids.append(self._special_bytes_to_id[part_bytes])
    #   else:
    #     ids.extend(self._encode_normal_bytes(part_bytes))

    # return ids

  def encode_iterable(self, texts: Iterable[str]) -> Iterator[int]:
    for text in texts:
      for tid in self.encode(text):
        yield tid

  def decode(self, token_ids: list[int]) -> str:
    raw = b"".join(self.vocab[tid] for tid in token_ids)
    return raw.decode("utf-8", errors="replace")

  @classmethod
  def from_files(
      cls,
      vocab_filepath: str | os.PathLike,
      merges_filepath: str | os.PathLike,
      special_tokens: list[str] | None = None,
  ) -> BPETokenizer:
    """方便后续离线保存/加载词表与 merges 的辅助方法。"""
    with open(vocab_filepath, "r", encoding="utf-8") as f:
      raw_vocab = json.load(f)
    vocab = {int(k): bytes.fromhex(v) for k, v in raw_vocab.items()}

    with open(merges_filepath, "r", encoding="utf-8") as f:
      raw_merges = json.load(f)
    merges = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in raw_merges]

    return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)