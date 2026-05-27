from datasets import load_from_disk
import json
import lightning as L
import os
import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer


os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.set_float32_matmul_precision("high")
torch.multiprocessing.set_sharing_strategy("file_system")


def tokenize(tokenizer):
    def tokfn(sample):
        encoding = tokenizer(sample["text"], return_offsets_mapping=True)
        return encoding

    return tokfn


def token_label_aligner(tokenizer, tag2i):
    def align(sample, idx):
        encoding = tokenizer(sample["text"], return_offsets_mapping=True)
        encoding["labels"] = get_subtoken_labels(sample, encoding, tag2i)
        encoding["idx"] = idx
        return encoding

    return align


def follows(token_start, ann):
    return ann is not None and ann["end"] <= token_start


def get_subtoken_labels(batch, encoding, tag2i):
    """
        >>> encoding (example)
    {'input_ids': [101, 12594, 51432, 48502, 10251, 37628, 18797, 17043, 48367, 10253, 38607, 10136, 10110, 22009, 83617, 26536, 10174, 11735, 53174, 56886, 117, 10172, 14166, 29166, 46525, 11478, 71338, 22575, 117,
     18728, 14861, 22698, 28240, 11478, 10847, 14934, 10147, 13135, 102], 'token_type_ids': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 'att
    ention_mask': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], 'offset_mapping': [(0, 0), (0, 5), (6, 9), (9, 11), (11, 13), (13, 18), (18, 2
    2), (23, 26), (26, 30), (30, 32), (33, 40), (40, 42), (43, 45), (46, 49), (50, 52), (52, 56), (56, 57), (58, 60), (60, 63), (63, 68), (68, 69), (70, 73), (74, 77), (77, 80), (80, 84), (84, 86), (87, 93), (93, 97
    ), (97, 98), (99, 104), (105, 108), (108, 111), (111, 114), (114, 116), (117, 120), (120, 122), (122, 123), (123, 127), (0, 0)]}
    """
    label_batches = batch["annotations"]
    aligned_labels_batches = []
    for i, annotations in enumerate(label_batches):
        if annotations is None:
            annotations = []
        annotations = sorted(annotations, key=lambda ann: ann["start"])
        aligned_labels = []
        head_ann, tail_ann = None, []
        if annotations:
            head_ann, *tail_ann = annotations
        for start, end in encoding.offset_mapping[i]:
            if start == end == 0:
                aligned_labels.append(-100)
            else:
                # skips through past annotations
                while follows(start, head_ann) and tail_ann:
                    head_ann, *tail_ann = tail_ann
                if (
                    head_ann is None
                    or end <= head_ann["start"]
                    or follows(start, head_ann)
                ):
                    tag = "O"
                elif start == head_ann["start"]:
                    tag = f"B-{head_ann['tag']}"
                else:
                    tag = f"I-{head_ann['tag']}"
                aligned_labels.append(tag2i[tag])
        aligned_labels_batches.append(aligned_labels)
    return aligned_labels_batches


def collate_fn(data):
    input_ids = [x["input_ids"][:512] for x in data]
    attention_mask = [x["attention_mask"][:512] for x in data]
    labels = [x["labels"][:512] for x in data]
    return {
        "input_ids": pad_sequence(input_ids, batch_first=True),
        "attention_mask": pad_sequence(attention_mask, batch_first=True),
        "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
    }


class NerDataModule(L.LightningDataModule):
    def __init__(
        self,
        dataset="data/training_nl_120",
        tokenized_dataset="data/training_nl_120_dmbert",
        tagset="resources/tagset.json",
        batch_size=4,
        num_workers=15,
        pretrained_model="distilbert/distilbert-base-multilingual-cased",
    ):
        super().__init__()
        self.dataset = dataset
        self.tokenized_dataset = tokenized_dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pretrained_model = pretrained_model
        self.datacols = ["input_ids", "attention_mask", "labels"]
        self.predict_cols = [
            "input_ids",
            "attention_mask",
            "labels",
            "offset_mapping",
            "idx",
        ]
        with open(tagset) as f:
            self.tag2i = json.load(f)
        self.tokenize = token_label_aligner(
            AutoTokenizer.from_pretrained(pretrained_model), self.tag2i
        )

    def prepare_data(self):
        if not os.path.exists(self.tokenized_dataset):
            dataset = load_from_disk(self.dataset)
            dataset = dataset.map(self.tokenize, with_indices=True, batched=True)
            dataset.save_to_disk(self.tokenized_dataset)

    def setup(self, stage: str = "fit"):
        tokenized = load_from_disk(self.tokenized_dataset)

        if stage == "fit":
            tokenized["train"].set_format(type="torch", columns=self.datacols)
            tokenized["validation"].set_format(type="torch", columns=self.datacols)
            self.train_data = tokenized["train"]
            self.val_data = tokenized["validation"]

        if stage == "test":
            tokenized["test"].set_format(type="torch", columns=self.datacols)
            self.test_data = tokenized["test"]

        if stage == "predict":
            tokenized["train"].set_format(type="torch", columns=self.predict_cols)
            self.predict_data = tokenized["train"]

    def train_dataloader(self):
        return DataLoader(
            self.train_data,
            batch_size=self.batch_size,
            collate_fn=collate_fn,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_data,
            batch_size=self.batch_size,
            collate_fn=collate_fn,
            num_workers=self.num_workers,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_data,
            batch_size=self.batch_size,
            collate_fn=collate_fn,
            num_workers=self.num_workers,
        )

    def predict_dataloader(self):
        return DataLoader(
            self.predict_data,
            batch_size=self.batch_size,
            collate_fn=self.collate_fn,
            num_workers=self.num_workers,
        )


class InferenceDataModule(L.LightningDataModule):
    def __init__(
        self,
        dataset="data/testing_nl_150",
        tagset="resources/tagset.json",
        batch_size=4,
        num_workers=16,
        pretrained_model="CLTL/MedRoBERTa.nl",
    ):
        super().__init__()
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pretrained_model = pretrained_model
        self.predict_cols = [
            "input_ids",
            "attention_mask",
            "filename",
            "label",
            "offset_mapping",
        ]
        with open(tagset) as f:
            self.tag2i = json.load(f)
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model)

    def setup(self, stage: str = "predict"):
        ds = load_from_disk(self.dataset)

        if stage == "predict":
            self.predict_data = ds

    def predict_dataloader(self):
        return DataLoader(
            self.predict_data,
            batch_size=self.batch_size,
            collate_fn=self.collate_fn,
            num_workers=self.num_workers,
        )

    def collate_fn(self, batch):
        encoding = [
            self.tokenizer(
                sample["text"], return_offsets_mapping=True, return_tensors="pt"
            )
            for sample in batch
        ]
        input_ids = [x["input_ids"][0][:512] for x in encoding]
        attention_mask = [x["attention_mask"][0][:512] for x in encoding]
        start_offsets = [x["offset_mapping"][0][:, 0][:512] for x in encoding]
        end_offsets = [x["offset_mapping"][0][:, 1][:512] for x in encoding]
        padded = {
            "input_ids": pad_sequence(input_ids, batch_first=True),
            "attention_mask": pad_sequence(attention_mask, batch_first=True),
            "start_offsets": pad_sequence(start_offsets, batch_first=True),
            "end_offsets": pad_sequence(end_offsets, batch_first=True),
            "filename": [sample["filename"] for sample in batch],
            "label": [sample["label"] for sample in batch],
            "text": [sample["text"] for sample in batch],
            "text_offset": [sample["text_offset"] for sample in batch],
        }
        return padded
