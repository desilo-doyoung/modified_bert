"""Step: knowledge distillation from an exact-softmax teacher into a CGF student.

This is the paper's accuracy-recovery method and the project's headline result:
at the principled coefficient c=0.5 with per-layer hidden-state matching
(beta=10), the CGF student matches exact softmax on MRPC
(10-seed mean 0.8595 vs exact 0.8630 — gap closed; see summary.md).

Loss = (1-alpha)*CE(student, labels)
     + alpha*T^2*KL(student/T, teacher/T)              # logit KD (Hinton)
     + beta * masked-MSE(student_hidden, teacher_hidden)  # the effective lever

Teacher and student share the BertMRPC architecture (only the attention softmax
differs), so per-layer hidden states are directly comparable. The teacher is
loaded from cache if present, else trained once under the reference recipe.

Example (run from inside finetuning/):
  uv run python distill.py --coeff 0.5 --beta 10 --seeds 42 7 123
"""
import argparse
import statistics as st
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from cgf_bert import softmax as softmax_mod
from cgf_bert.config import BATCH_SIZE, EPOCHS, LR, MAX_LENGTH
from cgf_bert.data import load_tokenizer, make_loader, tokenize_mrpc
from cgf_bert.engine import (
    build_model, evaluate, fit, load_model_checkpoint, move_batch,
    save_checkpoint, set_seed,
)


# --------------------------------------------------------------------------- #
# KD losses and the KD training step (plugged into engine.fit)
# --------------------------------------------------------------------------- #
def kd_loss(s_logits, t_logits, labels, temp, alpha):
    ce = F.cross_entropy(s_logits, labels)
    kd = F.kl_div(F.log_softmax(s_logits / temp, dim=-1),
                  F.softmax(t_logits / temp, dim=-1),
                  reduction="batchmean") * (temp * temp)
    return (1 - alpha) * ce + alpha * kd


def hidden_mse(s_hiddens, t_hiddens, attention_mask):
    """Mean over layers of the per-layer MSE between student and teacher hidden
    states, masked to visible (non-pad) tokens."""
    m = attention_mask.unsqueeze(-1).to(s_hiddens[0].dtype)  # [B, S, 1]
    denom = m.sum().clamp_min(1.0) * s_hiddens[0].size(-1)
    total = 0.0
    for sh, th in zip(s_hiddens, t_hiddens):
        total = total + (((sh - th) ** 2) * m).sum() / denom
    return total / len(s_hiddens)


def make_kd_step(teacher, alpha, temp, beta):
    def kd_step(student, batch, optimizer, scheduler, criterion, device):
        batch = move_batch(batch, device)
        ids, tt, am, labels = (batch["input_ids"], batch["token_type_ids"],
                               batch["attention_mask"], batch["labels"])
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            t_logits, t_hid, _ = teacher(ids, tt, am, return_hidden=True)
        s_logits, s_hid, _ = student(ids, tt, am, return_hidden=True)
        loss = kd_loss(s_logits, t_logits, labels, temp, alpha)
        if beta > 0:
            loss = loss + beta * hidden_mse(s_hid, t_hid, am)
        loss.backward()
        nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        return loss.item(), labels.size(0)
    return kd_step


# --------------------------------------------------------------------------- #
# Teacher
# --------------------------------------------------------------------------- #
def load_or_train_teacher(device, train_loader, val_loader, args):
    ckpt = Path(args.teacher_ckpt)
    if ckpt.exists():
        model, _ = load_model_checkpoint(ckpt, device, softmax="exact")
        model.eval()
        m = evaluate(model, val_loader, nn.CrossEntropyLoss(), device)
        print(f"[teacher] loaded {ckpt}  val_acc={m['accuracy']:.4f} f1={m['f1']:.4f}")
        return model

    print("[teacher] no cache; training exact-softmax teacher (reference recipe)")
    set_seed(args.teacher_seed)
    teacher = build_model(device, softmax="exact", frozen=args.frozen)
    best, best_state = fit(teacher, train_loader, val_loader, device=device,
                           epochs=args.epochs, lr=args.lr, decay=args.decay,
                           warmup_ratio=args.warmup_ratio, label="[teacher] ")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt)  # raw state_dict
    teacher.load_state_dict(best_state)
    teacher.to(device).eval()
    print(f"[teacher] best val_acc={best['accuracy']:.4f} f1={best['f1']:.4f} -> {ckpt}")
    return teacher


# --------------------------------------------------------------------------- #
# Student
# --------------------------------------------------------------------------- #
def run_student_seed(seed, teacher, device, train_ds, val_ds, args):
    set_seed(seed)
    softmax_mod.VARIANCE_COEFF = args.coeff  # student uses CGF at this coefficient
    student = build_model(device, softmax="cgf", frozen=args.frozen)
    train_loader = make_loader(train_ds, args.batch_size, shuffle=True)
    val_loader = make_loader(val_ds, args.batch_size, shuffle=False)

    best, best_state = fit(student, train_loader, val_loader, device=device,
                           epochs=args.epochs, lr=args.lr, decay=args.decay,
                           warmup_ratio=args.warmup_ratio,
                           train_step=make_kd_step(teacher, args.alpha, args.temp, args.beta),
                           label=f"  seed={seed} ")
    print(f"  seed={seed} BEST acc={best['accuracy']:.4f} f1={best['f1']:.4f}")
    return best, best_state


def main():
    parser = argparse.ArgumentParser(description="KD: exact-softmax teacher -> CGF student.")
    parser.add_argument("--coeff", type=float, default=0.5, help="student CGF VARIANCE_COEFF")
    parser.add_argument("--temp", type=float, default=2.0, help="KD temperature")
    parser.add_argument("--alpha", type=float, default=0.7, help="weight on logit-KD vs CE")
    parser.add_argument("--beta", type=float, default=10.0, help="weight on hidden-state MSE")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--frozen", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--decay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    parser.add_argument("--teacher-seed", type=int, default=42)
    parser.add_argument("--teacher-ckpt", default="../checkpoints_teacher/teacher.pt")
    parser.add_argument("-o", "--output", type=Path, default=Path("../checkpoints/mrpc_best.pt"),
                        help="save the best student (across seeds) here")
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}  KD coeff={args.coeff} T={args.temp} "
          f"alpha={args.alpha} beta={args.beta} epochs={args.epochs} lr={args.lr} "
          f"frozen={args.frozen} decay={args.decay} warmup={args.warmup_ratio}")

    tokenizer = load_tokenizer()
    train_ds, val_ds = tokenize_mrpc(tokenizer, args.max_length)
    teacher_val_loader = make_loader(val_ds, args.batch_size, shuffle=False)
    teacher_train_loader = make_loader(train_ds, args.batch_size, shuffle=True)
    teacher = load_or_train_teacher(device, teacher_train_loader, teacher_val_loader, args)

    results, best_state, best_acc, best_seed = {}, None, None, None
    for s in args.seeds:
        metrics, state = run_student_seed(s, teacher, device, train_ds, val_ds, args)
        results[s] = metrics
        if best_acc is None or metrics["accuracy"] > best_acc:
            best_acc, best_state, best_seed = metrics["accuracy"], state, s

    if best_state is not None:
        save_checkpoint(args.output, best_state, results[best_seed], vars(args))
        print(f"Saved best student (seed {best_seed}, acc={best_acc:.4f}) -> {args.output}")

    accs = [results[s]["accuracy"] for s in args.seeds]
    f1s = [results[s]["f1"] for s in args.seeds]
    print(f"\n=== KD STUDENT [coeff={args.coeff} T={args.temp} alpha={args.alpha} beta={args.beta}] ===")
    for s in args.seeds:
        print(f"seed {s}: acc={results[s]['accuracy']:.4f} f1={results[s]['f1']:.4f}")
    mean = st.mean(accs)
    std = st.pstdev(accs) if len(accs) > 1 else 0.0
    print(f"mean acc={mean:.4f}  std={std:.4f}  range={min(accs):.4f}-{max(accs):.4f}  "
          f"mean f1={st.mean(f1s):.4f}")
    print("baselines: exact=0.8630 | CGF+CE c=0.65=0.8194 | CGF+CE c=0.5=0.7273")


if __name__ == "__main__":
    main()
