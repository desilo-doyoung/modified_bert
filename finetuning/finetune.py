"""Step: cross-entropy fine-tune BERT on MRPC under the reference recipe.

Trains either the CGF-softmax model (the FHE-friendly baseline) or the
exact-softmax model (used as the distillation teacher). Writes the
best-validation checkpoint.

Examples (run from inside finetuning/):
  # exact-softmax teacher for distillation
  uv run python finetune.py --softmax exact -o ../checkpoints_teacher/teacher.pt
  # CGF baseline at the CE-optimal coefficient
  uv run python finetune.py --softmax cgf --coeff 0.65
"""
import argparse
from pathlib import Path

import torch

from cgf_bert import softmax as softmax_mod
from cgf_bert.config import BATCH_SIZE, EPOCHS, LR, MAX_LENGTH
from cgf_bert.data import load_tokenizer, make_loader, tokenize_mrpc
from cgf_bert.engine import build_model, fit, save_checkpoint, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="CE fine-tune FHE-friendly BERT on MRPC.")
    parser.add_argument("--softmax", choices=["cgf", "exact"], default="cgf",
                        help="attention softmax: cgf (FHE-friendly) or exact (teacher)")
    parser.add_argument("--coeff", type=float, default=None,
                        help="override CGF VARIANCE_COEFF (cgf only)")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--freeze-embeddings", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lr-decay", action=argparse.BooleanOptionalAction, default=True,
                        help="linear LR decay with no warmup (reference recipe)")
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("-o", "--output", type=Path, default=Path("../checkpoints/mrpc_best.pt"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.softmax == "cgf" and args.coeff is not None:
        softmax_mod.VARIANCE_COEFF = args.coeff
    coeff = softmax_mod.VARIANCE_COEFF if args.softmax == "cgf" else None
    print(f"Using device: {device}  softmax={args.softmax} coeff={coeff} "
          f"epochs={args.epochs} lr={args.lr} frozen={args.freeze_embeddings} "
          f"decay={args.lr_decay}")

    tokenizer = load_tokenizer()
    train_ds, val_ds = tokenize_mrpc(tokenizer, args.max_length,
                                     args.max_train_samples, args.max_eval_samples)
    train_loader = make_loader(train_ds, args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = make_loader(val_ds, args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_model(device, softmax=args.softmax, frozen=args.freeze_embeddings)
    best, best_state = fit(model, train_loader, val_loader, device=device,
                           epochs=args.epochs, lr=args.lr, decay=args.lr_decay)

    save_checkpoint(args.output, best_state, best, vars(args))
    print(f"Best validation accuracy: {best['accuracy']:.4f}  F1: {best['f1']:.4f}")
    print(f"Saved best checkpoint -> {args.output}")


if __name__ == "__main__":
    main()
