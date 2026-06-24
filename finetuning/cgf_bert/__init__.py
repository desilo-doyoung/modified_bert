"""FHE-friendly BERT with a division-free CGF softmax — reusable library.

The runnable steps live as top-level scripts (finetune.py, distill.py,
validate.py) and under experiments/; they import from this package.
"""
from .config import BATCH_SIZE, BERT_REPO, EPOCHS, LR, MAX_LENGTH
from .model import BertLayer, BertMRPC, load_weights, make_exact
from .softmax import cgf_softmax, exact_softmax

__all__ = [
    "BERT_REPO", "MAX_LENGTH", "BATCH_SIZE", "LR", "EPOCHS",
    "BertMRPC", "BertLayer", "load_weights", "make_exact",
    "cgf_softmax", "exact_softmax",
]
