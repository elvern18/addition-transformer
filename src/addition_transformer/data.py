"""Hard-coded 13-char tokenizer and synthetic up-to-3-digit addition dataset."""

import random

import torch

VOCAB = "0123456789 +="
VOCAB_SIZE = len(VOCAB)  # 13
CHAR_TO_ID = {ch: i for i, ch in enumerate(VOCAB)}
ID_TO_CHAR = {i: ch for i, ch in enumerate(VOCAB)}

FULL_LEN = 17  # max: "999 + 999 = 1998 " (17 chars)
SEQ_LEN = 16   # x = seq[:-1], y = seq[1:]


def encode(text: str) -> list[int]:
    try:
        return [CHAR_TO_ID[ch] for ch in text]
    except KeyError as err:
        raise ValueError(f"Unsupported char {err}. Allowed: {VOCAB!r}") from err


def decode(ids) -> str:
    return "".join(ID_TO_CHAR[int(i)] for i in ids)


def encode_example(a: int, b: int) -> tuple[list[int], list[int], list[float], int]:
    prompt = f"{a} + {b} = "
    answer = f"{a + b} "  # single trailing space acts as stop (EOS) token
    full = (prompt + answer).ljust(FULL_LEN, " ")
    ids = encode(full)

    mask = [0.0] * SEQ_LEN
    start = len(prompt) - 1  # y is shifted left by 1 relative to full
    for i in range(start, start + len(answer)):
        mask[i] = 1.0
    return ids[:-1], ids[1:], mask, len(prompt)


def sample_operand(rng: random.Random) -> int:
    r = rng.random()
    if r < 0.15:
        return rng.randint(0, 9)
    if r < 0.40:
        return rng.randint(10, 99)
    return rng.randint(100, 999)


def make_splits(
    n_train: int = 80_000, n_val: int = 4_096, seed: int = 42
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    rng = random.Random(seed)
    seen: set[tuple[int, int]] = set()
    pairs: list[tuple[int, int]] = []
    target = n_train + n_val

    while len(pairs) < target:
        pair = (sample_operand(rng), sample_operand(rng))
        if pair in seen:
            continue
        seen.add(pair)
        pairs.append(pair)

    rng.shuffle(pairs)
    return pairs[:n_train], pairs[n_train:]


def build_tensors(
    pairs: list[tuple[int, int]], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xs, ys, ms = [], [], []
    for a, b in pairs:
        x, y, m, _ = encode_example(a, b)
        xs.append(x)
        ys.append(y)
        ms.append(m)
    return (
        torch.tensor(xs, dtype=torch.long, device=device),
        torch.tensor(ys, dtype=torch.long, device=device),
        torch.tensor(ms, dtype=torch.float32, device=device),
    )
