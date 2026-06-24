"""GLUE/MRPC tokenization and DataLoader construction."""
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast

from .config import BATCH_SIZE, BERT_REPO, MAX_LENGTH

COLUMNS = ["input_ids", "token_type_ids", "attention_mask", "labels"]


def load_tokenizer():
    return BertTokenizerFast.from_pretrained(BERT_REPO)


def _encode(dataset, tokenizer, max_length):
    def tokenize_batch(batch):
        encoded = tokenizer(
            batch["sentence1"],
            batch["sentence2"],
            max_length=max_length,
            padding="max_length",
            truncation=True,
        )
        encoded["labels"] = batch["label"]
        return encoded

    dataset = dataset.map(tokenize_batch, batched=True, remove_columns=dataset.column_names)
    dataset.set_format(type="torch", columns=COLUMNS)
    return dataset


def tokenize_mrpc(tokenizer, max_length=MAX_LENGTH, max_train_samples=None, max_eval_samples=None):
    """Tokenize the MRPC train + validation splits -> (train_ds, val_ds)."""
    raw = load_dataset("nyu-mll/glue", "mrpc")
    train, validation = raw["train"], raw["validation"]
    if max_train_samples is not None:
        train = train.select(range(min(max_train_samples, len(train))))
    if max_eval_samples is not None:
        validation = validation.select(range(min(max_eval_samples, len(validation))))
    return _encode(train, tokenizer, max_length), _encode(validation, tokenizer, max_length)


def tokenize_mrpc_split(tokenizer, split="validation", max_length=MAX_LENGTH, max_samples=None):
    """Tokenize a single MRPC split (used by validate.py)."""
    dataset = load_dataset("nyu-mll/glue", "mrpc", split=split)
    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    return _encode(dataset, tokenizer, max_length)


def make_loader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
