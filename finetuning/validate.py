"""Step: score a fine-tuned checkpoint on the MRPC validation split.

Defaults to the cached exact-softmax teacher. To score a CGF student
checkpoint, pass ``--softmax cgf`` (and ``--coeff`` if it was trained off the
default).

Example (run from inside finetuning/):
  uv run python validate.py                                   # teacher (exact)
  uv run python validate.py --checkpoint ../checkpoints/mrpc_best.pt --softmax cgf
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn

from cgf_bert.config import BATCH_SIZE, MAX_LENGTH
from cgf_bert.data import load_tokenizer, make_loader, tokenize_mrpc_split
from cgf_bert.engine import evaluate, load_model_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="Validate a fine-tuned MRPC checkpoint.")
    parser.add_argument("--checkpoint", type=Path, default=Path("../checkpoints_teacher/teacher.pt"))
    parser.add_argument("--softmax", choices=["cgf", "exact"], default="exact",
                        help="softmax the checkpoint was trained with")
    parser.add_argument("--coeff", type=float, default=None, help="CGF VARIANCE_COEFF (cgf only)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}  checkpoint={args.checkpoint} softmax={args.softmax}")

    tokenizer = load_tokenizer()
    val_ds = tokenize_mrpc_split(tokenizer, "validation", args.max_length, args.max_eval_samples)
    val_loader = make_loader(val_ds, args.batch_size, shuffle=False, num_workers=args.num_workers)

    model, checkpoint = load_model_checkpoint(args.checkpoint, device,
                                              softmax=args.softmax, coeff=args.coeff)
    metrics = evaluate(model, val_loader, nn.CrossEntropyLoss(), device)

    epoch = checkpoint.get("epoch") if isinstance(checkpoint, dict) else None
    if epoch is not None:
        print(f"Checkpoint epoch: {epoch}")
    print(f"Validation loss: {metrics['loss']:.4f}")
    print(f"Validation accuracy: {metrics['accuracy']:.4f}")
    print(f"Validation F1: {metrics['f1']:.4f}")


if __name__ == "__main__":
    main()
