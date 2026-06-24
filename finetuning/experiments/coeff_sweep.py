"""Sweep the CGF variance coefficient under the reference recipe.

Multi-seed and paired across coefficients (same seed set for every coefficient)
so the comparison is not seed-luck. Under CE fine-tuning the robust optimum is
0.65 (the basin is narrow — 0.60 and 0.70 collapse on some seed). Note KD makes
the principled 0.5 best; this sweep characterizes the CE-only landscape.

Run from inside finetuning/:
  uv run python -m experiments.coeff_sweep --coeffs 0.6 0.65 0.7 0.75
"""
import argparse
import statistics as st

import torch

from cgf_bert.config import EPOCHS, LR
from cgf_bert.data import load_tokenizer, tokenize_mrpc
from cgf_bert.engine import train_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coeffs", type=float, nargs="+",
                        default=[0.5, 0.6, 0.65, 0.7, 0.75, 0.85])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123, 2024, 1])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}  CGF coeff sweep (reference recipe, {args.epochs}ep) "
          f"coeffs={args.coeffs} seeds={args.seeds}")

    tokenizer = load_tokenizer()
    train_ds, val_ds = tokenize_mrpc(tokenizer)

    summary = {}
    for coeff in args.coeffs:
        print(f"\n##### coeff={coeff} #####")
        accs = [train_run(s, train_ds, val_ds, device=device, softmax="cgf", coeff=coeff,
                          frozen=True, epochs=args.epochs, lr=args.lr, decay=True)["accuracy"]
                for s in args.seeds]
        summary[coeff] = (st.mean(accs), st.pstdev(accs), min(accs), max(accs))
        print(f"  coeff={coeff} MEAN acc={summary[coeff][0]:.4f} std={summary[coeff][1]:.4f} "
              f"range={summary[coeff][2]:.4f}-{summary[coeff][3]:.4f}")

    print("\n=== COEFFICIENT SWEEP (reference recipe) ===")
    print(f"{'coeff':>6} {'mean':>8} {'std':>8} {'min':>8} {'max':>8}")
    for c in args.coeffs:
        m, sd, lo, hi = summary[c]
        print(f"{c:>6} {m:>8.4f} {sd:>8.4f} {lo:>8.4f} {hi:>8.4f}")


if __name__ == "__main__":
    main()
