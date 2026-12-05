from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
import json
import os
import regex as re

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
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str] | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
  """从语料文件训练字节级 BPE，返回 (vocab, merges)。"""
  special_tokens = special_tokens or []

  # 1. 初始化基础词表（0..255 单字节）
  vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
  existing_bytes = set(vocab.values())
  next_id = 256

  # 2. 加入特殊 token（不参与后续字节级合并）
  special_byte_set: set[bytes] = set()
  for tok in special_tokens:
    tok_bytes = tok.encode("utf-8")
    special_byte_set.add(tok_bytes)
    if tok_bytes not in existing_bytes:
      if len(vocab) >= vocab_size:
        break
      vocab[next_id] = tok_bytes
      existing_bytes.add(tok_bytes)
      next_id += 1

  # 3. 读取语料并按 special tokens 切分后统计词频
  with open(input_path, "r", encoding="utf-8") as f:
    text = f.read()

  chunks = _split_by_special_tokens(text, special_tokens)
  word_counts: Counter[tuple[int, ...]] = Counter()

#   for chunk in chunks:
#     chunk_bytes = chunk.encode("utf-8")
#     if chunk_bytes in special_byte_set:
#       # 特殊 token 保持整体，不拆成字节参与普通 pair 统计
#       continue
#     if chunk_bytes:
#       # 简单按空白字符做预分词切块，减少跨词无意义合并；若想更贴近 GPT-2 也可换正则预分词
#       for token_piece in re.findall(r"\S+\s*|\s+", chunk):
#         piece_bytes = token_piece.encode("utf-8")
#         if piece_bytes:
#           word_counts[tuple(piece_bytes)] += 1
  
  for chunk in chunks:
    chunk_bytes = chunk.encode("utf-8")

    if chunk_bytes in special_byte_set:
      # 特殊 token 保持整体，不拆成字节参与普通 pair 统计
      continue
    # to pass test, we need to use GPT2_PAT to pre-tokenize the chunk
    for match in GPT2_PAT.finditer(chunk):
      piece_bytes = match.group(0).encode("utf-8")
      if piece_bytes:
        word_counts[tuple(piece_bytes)] += 1


  merges: list[tuple[bytes, bytes]] = []

  # 4. 迭代合并直到词表达到 vocab_size
  while len(vocab) < vocab_size:
    pair_counts = _word_pair_counts(word_counts)
    if not pair_counts:
      break

    # 选最高频 pair；频次相同则按字节序列字典序打破平局（保证确定性）
    best_pair, _ = max(
        pair_counts.items(),
        key=lambda item: (item[1], vocab[item[0][0]], vocab[item[0][1]]),
    )

    bytes_a = vocab[best_pair[0]]
    bytes_b = vocab[best_pair[1]]
    new_id = next_id
    while new_id in vocab:
      new_id += 1
    next_id = new_id + 1

    merges.append((bytes_a, bytes_b))
    vocab[new_id] = bytes_a + bytes_b

    word_counts = _merge_pair_in_word_counts(word_counts, best_pair, new_id)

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