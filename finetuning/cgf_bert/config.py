"""Shared constants and the reference-recipe defaults.

The reference recipe (5 epochs, frozen embeddings, linear LR decay without
warmup, lr 5e-5, batch 16, best-checkpoint selection) is the recipe that takes
an exact-softmax BERT to ~86% on MRPC. See README.md.
"""

BERT_REPO = "google-bert/bert-base-uncased"

MAX_LENGTH = 128
BATCH_SIZE = 16
LR = 5e-5
EPOCHS = 5
