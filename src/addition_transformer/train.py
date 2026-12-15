"""Train and evaluate the ~10M addition Transformer on RTX 4070 SUPER (BF16 + torch.compile)."""

import math
import time

import torch
import torch.nn.functional as F

from src.addition_transformer.data import (
    FULL_LEN,
    SEQ_LEN,
    build_tensors,
    decode,
    encode,
    make_splits,
)
from src.addition_transformer.model import AdditionTransformer, ModelConfig, count_params


def lr_for_step(step: int, total: int, warmup: int, peak: float, min_lr: float) -> float:
    if step <= warmup:
        return peak * step / warmup
    frac = (step - warmup) / max(total - warmup, 1)
    return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * frac))


def compute_masked_loss(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    per_tok = F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none")
    return (per_tok * mask).sum() / mask.sum().clamp_min(1.0)


@torch.no_grad()
def eval_loss(model, vx: torch.Tensor, vy: torch.Tensor, vm: torch.Tensor) -> float:
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(vx)
        return float(compute_masked_loss(logits, vy, vm).item())


@torch.no_grad()
def evaluate_exact_match(model, pairs: list[tuple[int, int]], device: torch.device):
    bufs, plens = [], []
    for a, b in pairs:
        prompt = f"{a} + {b} = "
        bufs.append(encode(prompt.ljust(FULL_LEN, " ")))
        plens.append(len(prompt))

    buf = torch.tensor(bufs, dtype=torch.long, device=device)
    pos = torch.tensor(plens, dtype=torch.long, device=device) - 1
    rows = torch.arange(len(pairs), device=device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(5):  # max 4 answer digits + 1 stop space
            logits = model(buf[:, :SEQ_LEN])
            next_tok = logits[rows, pos].argmax(dim=-1)
            buf[rows, pos + 1] = next_tok
            pos = pos + 1

    out_list = buf.cpu().tolist()
    correct, errors = 0, []
    for (a, b), row, p in zip(pairs, out_list, plens):
        pred = decode(row[p : p + 5]).split(" ", 1)[0]
        truth = str(a + b)
        if pred == truth:
            correct += 1
        elif len(errors) < 10:
            errors.append((f"{a} + {b}", pred, truth))
    return correct / len(pairs), errors


@torch.no_grad()
def solve(model, prompt: str, device: torch.device) -> str:
    clean = prompt.rstrip()
    if not clean.endswith("="):
        clean += " ="
    clean += " "
    p = len(clean)
    buf = torch.tensor([encode(clean.ljust(FULL_LEN, " "))], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for step in range(5):
            logits = model(buf[:, :SEQ_LEN])
            buf[0, p + step] = logits[0, p - 1 + step].argmax(dim=-1)
    return decode(buf[0, p : p + 5].cpu().tolist()).split(" ", 1)[0]


def run_training(
    model,
    train_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    val_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    batch_size: int = 512,
    total_steps: int = 2500,
    eval_every: int = 250,
):
    tx, ty, tm = train_data
    vx, vy, vm = val_data
    n_train = tx.shape[0]
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.01, fused=True)
    perm = torch.randperm(n_train, device=tx.device)
    cursor = 0

    t_compile_start = time.perf_counter()
    t_steady_start = None
    for step in range(1, total_steps + 1):
        if cursor + batch_size > n_train:
            perm = torch.randperm(n_train, device=tx.device)
            cursor = 0
        idx = perm[cursor : cursor + batch_size]
        cursor += batch_size

        lr = lr_for_step(step, total_steps, warmup=150, peak=8e-4, min_lr=8e-5)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = compute_masked_loss(model(tx[idx]), ty[idx], tm[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1:
            torch.cuda.synchronize()
            compile_s = time.perf_counter() - t_compile_start
            t_steady_start = time.perf_counter()
            v_loss = eval_loss(model, vx, vy, vm)
            print(
                f"step {step:4d}/{total_steps} | train_loss={loss.item():.4f} | "
                f"val_loss={v_loss:.4f} | compile+step1={compile_s:.2f}s"
            )
        elif step % eval_every == 0:
            torch.cuda.synchronize()
            steady_s = time.perf_counter() - t_steady_start
            v_loss = eval_loss(model, vx, vy, vm)
            sps = (step - 1) / steady_s
            tps = sps * batch_size * SEQ_LEN
            print(
                f"step {step:4d}/{total_steps} | train_loss={loss.item():.4f} | "
                f"val_loss={v_loss:.4f} | {steady_s:5.1f}s ({sps:5.1f} steps/s, {tps/1e6:.2f}M tok/s)"
            )


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    gpu = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu} | PyTorch {torch.__version__} | BF16: {torch.cuda.is_bf16_supported()}")

    train_pairs, val_pairs = make_splits(n_train=80_000, n_val=4_096, seed=42)
    train_data = build_tensors(train_pairs, device)
    val_data = build_tensors(val_pairs, device)
    print(f"Train: {tuple(train_data[0].shape)} | Val: {tuple(val_data[0].shape)} (strictly disjoint)")

    raw_model = AdditionTransformer(ModelConfig()).to(device)
    n_params = count_params(raw_model)
    print(f"Total parameters: {n_params:,} ({n_params / 1e6:.2f}M)")

    compiled = torch.compile(raw_model)
    run_training(compiled, train_data, val_data, batch_size=512, total_steps=2500, eval_every=250)

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    print(f"\nPeak VRAM allocated: {peak_mb:.1f} MiB")

    raw_model.eval()
    acc, errors = evaluate_exact_match(raw_model, val_pairs, device)
    print(f"Held-out exact match ({len(val_pairs)} unseen pairs): {acc * 100:.2f}%")
    for expr, pred, truth in errors:
        print(f"  MISS: {expr} = {pred!r} (expected {truth!r})")

    print("\nSpot checks (including multi-carry edge cases):")
    for expr in ["0 + 0 =", "7 + 8 =", "42 + 58 =", "99 + 1 =", "123 + 456 =", "999 + 1 =", "999 + 999 ="]:
        print(f"  {expr:12s} {solve(raw_model, expr, device)}")


if __name__ == "__main__":
    main()
