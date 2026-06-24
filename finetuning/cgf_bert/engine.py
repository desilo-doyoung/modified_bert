"""The shared training/evaluation engine.

One ``fit`` loop drives every training script. The per-batch update is a
pluggable ``train_step`` so plain cross-entropy fine-tuning and knowledge
distillation reuse the same epoch/best-checkpoint machinery (the KD step is
defined in distill.py and passed in).
"""
import random
from pathlib import Path

import torch
import torch.nn as nn
from transformers import get_scheduler

from . import softmax as softmax_mod
from .config import BATCH_SIZE, EPOCHS, LR
from .data import make_loader
from .model import BertMRPC, load_weights, make_exact


# --------------------------------------------------------------------------- #
# Reproducibility / model setup
# --------------------------------------------------------------------------- #
def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def freeze_embeddings(model):
    for module in (model.word_embeddings, model.position_embeddings,
                   model.token_type_embeddings, model.embedding_ln):
        for param in module.parameters():
            param.requires_grad = False
    return model


def build_model(device, softmax="cgf", coeff=None, frozen=True):
    """Build a fresh weight-loaded BertMRPC with the chosen attention softmax."""
    if coeff is not None:
        softmax_mod.VARIANCE_COEFF = coeff
    model = load_weights(BertMRPC())
    if softmax == "exact":
        make_exact(model)
    if frozen:
        freeze_embeddings(model)
    return model.to(device)


# --------------------------------------------------------------------------- #
# Optimizer / scheduler
# --------------------------------------------------------------------------- #
def build_optimizer(model, lr):
    params = filter(lambda p: p.requires_grad, model.parameters())
    return torch.optim.AdamW(params, lr=lr)


def build_scheduler(optimizer, num_training_steps, decay=True, warmup_ratio=0.0):
    if not decay:
        return None
    return get_scheduler("linear", optimizer=optimizer,
                         num_warmup_steps=int(warmup_ratio * num_training_steps),
                         num_training_steps=num_training_steps)


# --------------------------------------------------------------------------- #
# Per-batch steps and the epoch loop
# --------------------------------------------------------------------------- #
def move_batch(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def ce_train_step(model, batch, optimizer, scheduler, criterion, device):
    """Plain cross-entropy update. Returns (loss, batch_size)."""
    batch = move_batch(batch, device)
    optimizer.zero_grad(set_to_none=True)
    logits = model(batch["input_ids"], batch["token_type_ids"], batch["attention_mask"])
    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite logits encountered during training")
    loss = criterion(logits, batch["labels"])
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss encountered during training")
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    return loss.item(), batch["labels"].size(0)


def run_epoch(model, loader, optimizer, scheduler, criterion, device, train_step):
    model.train()
    total_loss, total = 0.0, 0
    for batch in loader:
        loss, bs = train_step(model, batch, optimizer, scheduler, criterion, device)
        total_loss += loss * bs
        total += bs
    return total_loss / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total, correct = 0.0, 0, 0
    tp = fp = fn = 0
    for batch in loader:
        batch = move_batch(batch, device)
        logits = model(batch["input_ids"], batch["token_type_ids"], batch["attention_mask"])
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite logits encountered during evaluation")
        labels = batch["labels"]
        loss = criterion(logits, labels)
        preds = logits.argmax(dim=-1)

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total += bs
        correct += (preds == labels).sum().item()
        tp += ((preds == 1) & (labels == 1)).sum().item()
        fp += ((preds == 1) & (labels == 0)).sum().item()
        fn += ((preds == 0) & (labels == 1)).sum().item()

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1), "f1": f1}


def is_better(metrics, best_metrics):
    if best_metrics is None:
        return True
    if metrics["accuracy"] != best_metrics["accuracy"]:
        return metrics["accuracy"] > best_metrics["accuracy"]
    return metrics["f1"] > best_metrics["f1"]


# --------------------------------------------------------------------------- #
# The single training loop everything shares
# --------------------------------------------------------------------------- #
def fit(model, train_loader, val_loader, *, device, epochs=EPOCHS, lr=LR,
        decay=True, warmup_ratio=0.0, criterion=None, train_step=None,
        label="", verbose=True):
    """Train with best-checkpoint selection on the validation set.

    Returns ``(best_metrics, best_state_dict)`` where ``best_state_dict`` is a
    CPU copy of the weights at the best validation epoch.
    """
    criterion = criterion if criterion is not None else nn.CrossEntropyLoss()
    train_step = train_step or ce_train_step
    optimizer = build_optimizer(model, lr)
    scheduler = build_scheduler(optimizer, epochs * len(train_loader), decay, warmup_ratio)

    best, best_state = None, None
    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, scheduler, criterion, device, train_step)
        metrics = evaluate(model, val_loader, criterion, device)
        if verbose:
            print(f"{label}epoch={epoch}/{epochs} train_loss={train_loss:.4f} "
                  f"val_acc={metrics['accuracy']:.4f} val_f1={metrics['f1']:.4f}")
        if is_better(metrics, best):
            best = dict(metrics)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return best, best_state


def train_run(seed, train_ds, val_ds, *, device, softmax="cgf", coeff=None,
              frozen=True, epochs=EPOCHS, lr=LR, decay=True, warmup_ratio=0.0,
              batch_size=BATCH_SIZE, label=None):
    """Seed -> fresh model -> fit. The per-seed unit shared by the experiments.

    Seeds before building the model and the (shuffled) loaders so runs are
    reproducible up to CUDA matmul nondeterminism.
    """
    set_seed(seed)
    model = build_model(device, softmax=softmax, coeff=coeff, frozen=frozen)
    train_loader = make_loader(train_ds, batch_size, shuffle=True)
    val_loader = make_loader(val_ds, batch_size, shuffle=False)
    best, _ = fit(model, train_loader, val_loader, device=device, epochs=epochs,
                  lr=lr, decay=decay, warmup_ratio=warmup_ratio,
                  label=label if label is not None else f"  seed={seed} ")
    print(f"  seed={seed} BEST acc={best['accuracy']:.4f} f1={best['f1']:.4f}")
    return best


# --------------------------------------------------------------------------- #
# Checkpoint I/O
# --------------------------------------------------------------------------- #
def save_checkpoint(path, state_dict, metrics, args_dict=None, epoch=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": epoch, "model_state_dict": state_dict,
                "metrics": metrics, "args": args_dict}, path)


def extract_state_dict(checkpoint):
    """Pull the weights out of either a rich checkpoint dict or a raw state_dict."""
    if isinstance(checkpoint, dict):
        return checkpoint.get("model_state_dict", checkpoint)
    return checkpoint


def load_model_checkpoint(path, device, softmax="cgf", coeff=None):
    """Load a checkpoint into a fresh BertMRPC with the chosen softmax."""
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    if coeff is not None:
        softmax_mod.VARIANCE_COEFF = coeff
    model = BertMRPC()
    if softmax == "exact":
        make_exact(model)
    model.load_state_dict(extract_state_dict(checkpoint))
    model.to(device)
    return model, checkpoint
