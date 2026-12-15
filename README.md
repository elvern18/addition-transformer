# addition-transformer

Inspired by [How to Land a Job at a Frontier Lab](https://vladfeinberg.com/2026/05/10/how-to-land-a-job-at-a-frontier-lab.html).

> **Exercise:**
> Code a ~10M transformer using only jax, flax, optax in free colab using tpu.
> Hard code it to accept digits 0-9, space, +, =.
> Generate a dataset of simple up-to-3-digit numbers, have it learn addition.
> Should train quickly on T4 GPU (pad examples to fixed length)

This repo is the PyTorch version adapted to run locally on a single GPU. Instead of using actual math operands, the transformer learns to predict the answer tokens directly from the characters of each addition equation.

## Steps

1. **Create synthetic data / examples of addition equations** (`src/addition_transformer/data.py`)
   - Hard-coded 13-character vocabulary: `0–9`, `' '`, `'+'`, `'='`
   - Fixed-length sequences & masking: each example is right-padded with `' '` to `17` tokens (longest case `"999 + 999 = 1998 "` = 12 prompt + 4 answer digits + 1 stop space), then shifted by 1 into length-`16` `(x, y)` next-token pairs (`x = full[:-1]`, `y = full[1:]`), with a binary `mask` aligned to `y` so loss is only computed on the answer digits + stop space (ignoring the prompt and trailing pad)
   - `80,000` training pairs and `4,096` strictly disjoint validation pairs across 1-, 2-, and 3-digit numbers
2. **Build a simple 6-layer transformer** (`src/addition_transformer/model.py`)

```text
Token IDs (B, 16)   [vocab = 13: "0123456789 +="]
   │
   ├─► Token Embed (13 × 384) + Pos Embed (16 × 384)          11,136 params
   │
   ▼  × 6 Transformer Blocks (Pre-LN)                      10,036,224 params
┌────────────────────────────────────────────────────────┐
│  LayerNorm ─► Causal Self-Attention (6 heads × 64d)    │   589,824 / block
│       + Residual                                       │
│  LayerNorm ─► Linear(384 → 1408) ─► GELU ─► (384)      │ 1,081,344 / block
│       + Residual                                       │    +1,536 LN
└────────────────────────────────────────────────────────┘
   │
   ▼
LayerNorm ─► LM Head (384 × 13) ─► Logits                      5,760 params
────────────────────────────────────────────────────────────────────────────
TOTAL                                                     10,053,120 (10.05M)
```

3. **Train the model on the synthetic data** (`src/addition_transformer/train.py`)
   - `2,500` steps (`batch_size = 512`), `bfloat16` autocast, `torch.compile`, fused `AdamW` with warmup + cosine LR decay
4. **Run**

```bash
python -m src.addition_transformer.train
```

*(Or using a local `.venv`: `.venv/bin/python -m src.addition_transformer.train`)*

## Sample Run

> **Note:** Ran on my PC with an **RTX 4070 SUPER (12 GB VRAM)**.

```text
elvern@ElvPC:~/inference$ .venv/bin/python -m src.addition_transformer.train
GPU: NVIDIA GeForce RTX 4070 SUPER | PyTorch 2.14.0+cu130 | BF16: True
Train: (80000, 16) | Val: (4096, 16) (strictly disjoint)
Total parameters: 10,053,120 (10.05M)
W1215 16:50:22.471000 3062500 .venv/lib/python3.12/site-packages/torch/_inductor/utils.py:1806] [0/0] Not enough SMs to use max_autotune_gemm mode
step    1/2500 | train_loss=2.6676 | val_loss=2.6260 | compile+step1=11.16s
step  250/2500 | train_loss=0.1404 | val_loss=0.1850 |   8.7s ( 28.8 steps/s, 0.24M tok/s)
step  500/2500 | train_loss=0.0275 | val_loss=0.0275 |  13.7s ( 36.5 steps/s, 0.30M tok/s)
step  750/2500 | train_loss=0.0105 | val_loss=0.0114 |  18.7s ( 40.0 steps/s, 0.33M tok/s)
step 1000/2500 | train_loss=0.0173 | val_loss=0.0141 |  23.7s ( 42.1 steps/s, 0.34M tok/s)
step 1250/2500 | train_loss=0.0027 | val_loss=0.0027 |  28.7s ( 43.5 steps/s, 0.36M tok/s)
step 1500/2500 | train_loss=0.0003 | val_loss=0.0009 |  33.7s ( 44.4 steps/s, 0.36M tok/s)
step 1750/2500 | train_loss=0.0001 | val_loss=0.0004 |  38.7s ( 45.2 steps/s, 0.37M tok/s)
step 2000/2500 | train_loss=0.0001 | val_loss=0.0003 |  43.6s ( 45.8 steps/s, 0.38M tok/s)
step 2250/2500 | train_loss=0.0001 | val_loss=0.0002 |  48.7s ( 46.2 steps/s, 0.38M tok/s)
step 2500/2500 | train_loss=0.0001 | val_loss=0.0002 |  53.8s ( 46.5 steps/s, 0.38M tok/s)

Peak VRAM allocated: 908.8 MiB
Held-out exact match (4096 unseen pairs): 99.98%
  MISS: 92 + 993 = '1075' (expected '1085')

Spot checks (including multi-carry edge cases):
  0 + 0 =      0
  7 + 8 =      15
  42 + 58 =    100
  99 + 1 =     100
  123 + 456 =  579
  999 + 1 =    1000
  999 + 999 =  1998
```
