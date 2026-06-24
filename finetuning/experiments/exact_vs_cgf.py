"""Probe: exact softmax vs CGF softmax under an identical recipe.

Isolates the cost of the CGF approximation from the architecture/recipe. No
checkpoints are saved. Multi-seed; report the mean (CUDA matmul is
nondeterministic, so a single seed is a draw from a ~2 pp-wide distribution).

Run from inside finetuning/:
  uv run python -m experiments.exact_vs_cgf --softmax exact
  uv run python -m experiments.exact_vs_cgf --softmax cgf --coeff 0.65
"""
import argparse

import torch

from cgf_bert.config import EPOCHS, LR
from cgf_bert.data import load_tokenizer, tokenize_mrpc
from cgf_bert.engine import train_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--softmax", choices=["exact", "cgf"], default="exact")
    parser.add_argument("--coeff", type=float, default=None, help="CGF VARIANCE_COEFF (cgf only)")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--no-frozen", dest="frozen", action="store_false", default=True)
    parser.add_argument("--no-decay", dest="decay", action="store_false", default=True)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recipe = (f"softmax={args.softmax} coeff={args.coeff} epochs={args.epochs} lr={args.lr} "
              f"frozen={args.frozen} decay={args.decay} warmup={args.warmup_ratio}")
    print(f"Using device: {device}  {recipe}")

    tokenizer = load_tokenizer()
    train_ds, val_ds = tokenize_mrpc(tokenizer)

    results = {}
    for seed in args.seeds:
        results[seed] = train_run(seed, train_ds, val_ds, device=device,
                                  softmax=args.softmax, coeff=args.coeff,
                                  frozen=args.frozen, epochs=args.epochs, lr=args.lr,
                                  decay=args.decay, warmup_ratio=args.warmup_ratio)

    accs = [results[s]["accuracy"] for s in args.seeds]
    f1s = [results[s]["f1"] for s in args.seeds]
    print(f"\n=== RESULT  [{recipe}] ===")
    for s in args.seeds:
        print(f"seed {s}: acc={results[s]['accuracy']:.4f} f1={results[s]['f1']:.4f}")
    print(f"mean acc={sum(accs)/len(accs):.4f}  range={min(accs):.4f}-{max(accs):.4f}  "
          f"mean f1={sum(f1s)/len(f1s):.4f}")


if __name__ == "__main__":
    main()
