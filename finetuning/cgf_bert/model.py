"""The BERT-base model (``BertMRPC``) wired to a swappable attention softmax,
plus a loader that copies HF ``bert-base-uncased`` weights into it.

Each layer's softmax defaults to the module-level ``cgf_softmax`` but can be
overridden per instance via ``layer.softmax_fn`` (see ``make_exact``), so an
exact-softmax teacher and a CGF student coexist in one process.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertForNextSentencePrediction

from .config import BERT_REPO
from .softmax import cgf_softmax, exact_softmax


class BertLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(768, 768)
        self.key = nn.Linear(768, 768)
        self.value = nn.Linear(768, 768)
        self.attn_out = nn.Linear(768, 768)
        self.attn_ln = nn.LayerNorm(768, eps=1e-12)
        self.ff1 = nn.Linear(768, 3072)
        self.ff2 = nn.Linear(3072, 768)
        self.ff_ln = nn.LayerNorm(768, eps=1e-12)

    def forward(self, x, mask):
        batch_size, seq_len, _ = x.shape

        def split_heads(tensor):
            return tensor.view(batch_size, seq_len, 12, 64).transpose(1, 2)

        query = split_heads(self.query(x))
        key = split_heads(self.key(x))
        value = split_heads(self.value(x))

        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(64)
        # Per-instance softmax override (e.g. exact softmax for a distillation
        # teacher); defaults to the module-level cgf_softmax.
        softmax_fn = getattr(self, "softmax_fn", None) or cgf_softmax
        probs = softmax_fn(scores, mask=mask, dim=-1)

        ctx = torch.matmul(probs, value).transpose(1, 2).contiguous().view(batch_size, seq_len, 768)
        x = self.attn_ln(self.attn_out(ctx) + x)
        x = self.ff_ln(self.ff2(F.gelu(self.ff1(x))) + x)
        return x


class BertMRPC(nn.Module):
    def __init__(self):
        super().__init__()
        self.word_embeddings = nn.Embedding(30522, 768, padding_idx=0)
        self.position_embeddings = nn.Embedding(512, 768)
        self.token_type_embeddings = nn.Embedding(2, 768)
        self.embedding_ln = nn.LayerNorm(768, eps=1e-12)

        self.layers = nn.ModuleList([BertLayer() for _ in range(12)])
        self.pooler = nn.Linear(768, 768)
        self.classifier = nn.Linear(768, 2)

    def forward(self, input_ids, token_type_ids, attention_mask, return_hidden=False):
        seq_len = input_ids.size(1)
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        # Boolean visible mask (True = real token); unambiguous for the
        # softmax's visible-position selection. Numerically identical to an
        # additive 0/-inf mask whenever any padding is present.
        mask = attention_mask[:, None, None, :].bool()

        x = self.embedding_ln(
            self.word_embeddings(input_ids)
            + self.position_embeddings(pos)
            + self.token_type_embeddings(token_type_ids)
        )

        hiddens = []
        for layer in self.layers:
            x = layer(x, mask)
            if return_hidden:
                hiddens.append(x)

        cls = torch.tanh(self.pooler(x[:, 0]))
        logits = self.classifier(cls)
        if return_hidden:
            return logits, hiddens, cls
        return logits


def make_exact(model):
    """Switch every layer's attention to exact softmax (used for the teacher /
    the exact-softmax ceiling). Returns the model for chaining."""
    for layer in model.layers:
        layer.softmax_fn = exact_softmax
    return model


def load_weights(model):
    """Copy pretrained HF ``bert-base-uncased`` weights into ``model``. Returns
    the model for chaining."""
    sd = BertForNextSentencePrediction.from_pretrained(BERT_REPO).state_dict()

    new_sd = {
        "word_embeddings.weight": sd["bert.embeddings.word_embeddings.weight"],
        "position_embeddings.weight": sd["bert.embeddings.position_embeddings.weight"],
        "token_type_embeddings.weight": sd["bert.embeddings.token_type_embeddings.weight"],
        "embedding_ln.weight": sd["bert.embeddings.LayerNorm.weight"],
        "embedding_ln.bias": sd["bert.embeddings.LayerNorm.bias"],
        "pooler.weight": sd["bert.pooler.dense.weight"],
        "pooler.bias": sd["bert.pooler.dense.bias"],
        "classifier.weight": sd["cls.seq_relationship.weight"],
        "classifier.bias": sd["cls.seq_relationship.bias"],
    }

    for i in range(12):
        prefix = f"bert.encoder.layer.{i}"
        new_sd.update({
            f"layers.{i}.query.weight": sd[f"{prefix}.attention.self.query.weight"],
            f"layers.{i}.query.bias": sd[f"{prefix}.attention.self.query.bias"],
            f"layers.{i}.key.weight": sd[f"{prefix}.attention.self.key.weight"],
            f"layers.{i}.key.bias": sd[f"{prefix}.attention.self.key.bias"],
            f"layers.{i}.value.weight": sd[f"{prefix}.attention.self.value.weight"],
            f"layers.{i}.value.bias": sd[f"{prefix}.attention.self.value.bias"],
            f"layers.{i}.attn_out.weight": sd[f"{prefix}.attention.output.dense.weight"],
            f"layers.{i}.attn_out.bias": sd[f"{prefix}.attention.output.dense.bias"],
            f"layers.{i}.attn_ln.weight": sd[f"{prefix}.attention.output.LayerNorm.weight"],
            f"layers.{i}.attn_ln.bias": sd[f"{prefix}.attention.output.LayerNorm.bias"],
            f"layers.{i}.ff1.weight": sd[f"{prefix}.intermediate.dense.weight"],
            f"layers.{i}.ff1.bias": sd[f"{prefix}.intermediate.dense.bias"],
            f"layers.{i}.ff2.weight": sd[f"{prefix}.output.dense.weight"],
            f"layers.{i}.ff2.bias": sd[f"{prefix}.output.dense.bias"],
            f"layers.{i}.ff_ln.weight": sd[f"{prefix}.output.LayerNorm.weight"],
            f"layers.{i}.ff_ln.bias": sd[f"{prefix}.output.LayerNorm.bias"],
        })

    model.load_state_dict(new_sd)
    return model
