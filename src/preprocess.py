"""
Extract dataset from training data
"""

import click
from datasets import concatenate_datasets, Dataset, DatasetDict
from glob import glob, iglob
from itertools import accumulate, takewhile
import numpy as np
import os
import random
import re
import logging
from transformers import AutoTokenizer
import zipfile as z


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

random.seed(42)

id_pattern = re.compile(r"\d\d\d\d")
entity_types = ("disease", "procedure", "symptom")
ann_pattern = re.compile(r"(\w+) (\d+) (\d+)")


def get_annotations(ann_file):
    annotations = []
    with open(ann_file) as f:
        for line in f.readlines():
            m = re.search(ann_pattern, line)
            if line.startswith("#") or m is None:
                continue
            annotations.append(
                {
                    "start": int(m.group(2)),
                    "end": int(m.group(3)),
                    "tag": m.group(1),
                }
            )
    return annotations


def update_offsets(ann, decrease):
    return {
        "start": ann["start"] - decrease,
        "end": ann["end"] - decrease,
        "tag": ann["tag"],
    }


def split_annotations(sequence_annotations, subsequence_lengths):
    ks = accumulate(subsequence_lengths)
    subsequence_annotations = []
    i = 0
    for k in ks:
        anns = [
            update_offsets(ann, i)
            for ann in sequence_annotations
            if i <= ann["start"] < k
        ]
        if not anns:
            anns = [{}]
        subsequence_annotations.append(anns)
        i = k
    return subsequence_annotations


def doc_ids(datadir):
    for filename in iglob(f"{datadir}/*disease/txt/*"):
        file_id = re.search(id_pattern, os.path.basename(filename))
        if file_id is not None:
            yield file_id[0]


def load_text(filename):
    with open(filename) as f:
        return f.readlines()


def mask_non_matching_or_empty(texts):
    # check that all three texts have the same line count
    if len(set([len(text) for text in texts])) > 1:
        return []
    return [
        len(set(parallel_sequences)) == 1 and len(parallel_sequences[0].strip()) > 0
        for parallel_sequences in zip(*texts)
    ]


def merge_parallel(annotations):
    return [ann for type_anns in annotations for ann in type_anns if ann]


def filter_matching_text_annotations(texts, annotations):
    matching_lines = mask_non_matching_or_empty(texts)
    text_seqs = np.array(texts[0])[matching_lines].tolist()
    merged_anns = [
        merge_parallel(seq_annotations) for seq_annotations in zip(*annotations)
    ]
    annotation_seqs = [
        anns
        for anns, matching_text in zip(merged_anns, matching_lines)
        if matching_text
    ]
    return text_seqs, annotation_seqs


def filter_matching(texts_dict):
    # keep non-matching lines separate for different labels
    # bring matching lines under a common label
    texts = list(texts_dict.values())
    matching_lines = mask_non_matching_or_empty(texts)
    text_seqs = np.array(texts[0])[matching_lines].tolist()
    result = {"shared": text_seqs}
    different_lines = [not x for x in matching_lines]
    result |= {
        k: [
            seq for seq in np.array(v)[different_lines].tolist() if len(seq.strip()) > 0
        ]
        for k, v in texts_dict.items()
    }
    return result


def annotation_files(datadir, entity_type, doc_id, annotations_dir=None):
    if annotations_dir is None:
        return glob(f"{datadir}/*{entity_type}/ann/*{doc_id}*")
    else:
        return glob(f"{annotations_dir}/*{entity_type}/*{doc_id}*")


def filter_overlapping(seq_annotations):
    updated_annotations = []
    for annotations in seq_annotations:
        filtered = []
        if annotations[0]:
            annotations = sorted(annotations, key=lambda x: (x["start"], x["end"]))
            filtered.append(annotations[0])
            for ann in annotations[1:]:
                if filtered[-1]["end"] <= ann["start"]:
                    filtered.append(ann)
        updated_annotations.append(filtered)
    return updated_annotations


def extract_dataset(datadir, max_token_length, annotations_dir=None):
    if "-" in os.path.basename(datadir):
        lang = os.path.basename(datadir).split("-")[1]
    else:
        lang = "synth"
    logging.info(f"Extracting dataset from {datadir} for language: {lang}.")

    def gen():
        for doc_id in iter(doc_ids(datadir)):
            annotations = [
                get_annotations(ann_file)
                for entity_type in entity_types
                for ann_file in iglob(f"{datadir}/*{entity_type}/ann/*{doc_id}*")
            ]
            if annotations_dir is not None:
                synth_annotations = [
                    get_annotations(ann_file)
                    for entity_type in entity_types
                    for ann_file in iglob(
                        f"{annotations_dir}/*{entity_type}/*{doc_id}*"
                    )
                ]
                # NB synthetic annotations do not cover all types for all files.
                # Consequently, they are not necessarily aligned to types next
                for i, _ in enumerate(entity_types):
                    if i < len(synth_annotations):
                        annotations[i].extend(synth_annotations[i])
            texts = [
                load_text(filename)
                for entity_type in entity_types
                for filename in iglob(f"{datadir}/*{entity_type}/txt/*{doc_id}*")
            ]
            sequence_annotations = [
                split_annotations(type_annotations, [len(seq) for seq in text])
                for type_annotations, text in zip(annotations, texts)
            ]
            texts, sequence_annotations = filter_matching_text_annotations(
                texts, sequence_annotations
            )
            texts, sequence_annotations = chunk(
                texts, sequence_annotations, max_token_length
            )
            sequence_annotations = filter_overlapping(sequence_annotations)
            for sequence, seq_annotations in zip(texts, sequence_annotations):
                if not seq_annotations:
                    seq_annotations = None
                yield {
                    "text": sequence.strip(),
                    "annotations": seq_annotations,
                    "doc": doc_id,
                    "lang": lang,
                }

    return gen


def extract_inference_dataset(datadir, max_token_length):
    lang = os.path.basename(datadir).split("-")[1]
    logging.info(f"Extracting inference dataset from {datadir} for language: {lang}.")

    def gen():
        for doc_id in iter(doc_ids(datadir)):
            texts = {}
            docnames = {}
            for entity_type in entity_types:
                filenames = glob(f"{datadir}/*{entity_type}/txt/*{doc_id}*")
                if filenames:
                    texts[entity_type] = load_text(filenames[0])
                    docnames[entity_type] = os.path.basename(filenames[0])
                    docnames["shared"] = docnames[entity_type].replace(
                        entity_type, "shared"
                    )

            texts = filter_matching(texts)

            for entity_type in texts:
                for text in texts[entity_type]:
                    text = chunk_text(text, max_token_length)
                    for sequence in text:
                        yield {
                            "text": sequence.strip(),
                            "filename": docnames[entity_type],
                            "label": entity_type.upper(),
                        }

    return gen


def extract_testing_dataset(
    input, max_token_length, language, batch_name="batch1", tokenizer=None
):
    ptrn = re.compile(r"MultiClinNER-(\w\w)-test-(\w+)_batch")
    logging.info(f"Extracting testing dataset from {input} for language: {language}.")
    zip_handle = z.ZipFile(input)
    zipmembers = [
        x.filename
        for x in zip_handle.infolist()
        if not x.is_dir()
        and re.search(ptrn, x.filename) is not None
        and batch_name in x.filename
    ]
    chunk_fn = chunk_by_word_length(max_token_length)
    if tokenizer is not None:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer)
        chunk_fn = chunk_with_tokenizer(tokenizer)

    def gen():
        for doc in zipmembers:
            m = re.search(ptrn, doc)
            if m is None:
                continue
            lang, label = m[1], m[2]
            if language is not None and language != lang:
                continue
            with zip_handle.open(doc, "r") as f:
                text = [t.decode("utf-8").strip() for t in f.readlines()]
                text, seq_offsets = chunk_text(text, chunk_fn)
                for offset, sequence in zip(seq_offsets, text):
                    yield {
                        "text": sequence.strip(),
                        "text_offset": offset,
                        "filename": os.path.basename(doc).split(".")[0],
                        "label": label.upper(),
                    }

    return gen


def sequence_offsets(seqs):
    return [0] + list(accumulate(len(seq) + 1 for seq in seqs[:-1]))


def chunk_text(sequences, chunk_fn):
    chunked_seqs = []
    offset = 0
    chunk_offsets = []
    for sequence in sequences:
        if len(sequence) > 0:
            text_chunks, offsets = chunk_fn(sequence)
            chunked_seqs += text_chunks
            chunk_offsets += offsets
        offset += len(sequence) + 1  # +1 for line return
    return chunked_seqs, chunk_offsets


def chunk_by_word_length(max_length):
    def chunk_fn(sequence):
        words = sequence.split()
        if any(len(w) > 100 for w in words):
            return []
        text_chunks = [
            " ".join(words[i : i + max_length])
            for i in range(0, len(words), max_length)
        ]
        offsets = [offset + off for off in sequence_offsets(text_chunks)]
        return text_chunks, offsets

    return chunk_fn


def chunk_with_tokenizer(tokenizer, max_subtokens=512):
    def chunk_fn(sequence):
        max_subtoken_length = (
            max_subtokens - 2
        )  # leave padding space for special tokens
        encoding = tokenizer(sequence, return_offsets_mapping=True)
        chunks = []
        input_ids = encoding["input_ids"]
        word_ids = encoding.word_ids()
        wid = 0
        i = 0
        offsets = []
        while len(input_ids) > max_subtoken_length:
            # sequence should be at most max_subtoken_length long,
            # we look for the last word_id and set it to start the next sequence
            next_w = word_ids[max_subtoken_length - 1]
            if next_w == wid:
                # single word exceeds max length
                w_length = len(list(takewhile(lambda w: w == wid, word_ids)))
                input_ids = input_ids[w_length:]
                word_ids = word_ids[w_length:]
                wid += 1
            else:
                w_length = len(
                    list(
                        takewhile(
                            lambda w: w == next_w,
                            reversed(word_ids[:max_subtoken_length]),
                        )
                    )
                )
                seq_length = max_subtoken_length - w_length
                input_ids = input_ids[seq_length:]
                word_ids = word_ids[seq_length:]
                chunks.append(
                    sequence[
                        encoding["offset_mapping"][i][0] : encoding["offset_mapping"][
                            i + seq_length - 1
                        ][1]
                    ]
                )
                offsets.append(encoding["offset_mapping"][i][0])
                i += seq_length
                wid = next_w
        if word_ids:
            offsets.append(encoding["offset_mapping"][i][0])
            chunks.append(sequence[encoding["offset_mapping"][i][0] :])
        return chunks, offsets

    return chunk_fn


def chunk(sequences, sequence_annotations, max_length):
    chunked_seqs, chunked_anns = [], []
    for sequence, annotations in zip(sequences, sequence_annotations):
        words = sequence.split()
        text_chunks = [
            " ".join(words[i : i + max_length])
            for i in range(0, len(words), max_length)
        ]
        chunked_seqs += text_chunks
        chunk_lengths = [len(x) + 1 for x in text_chunks]  # +1 for whitespace
        ann_chunks = split_annotations(annotations, chunk_lengths)
        chunked_anns += ann_chunks
    return chunked_seqs, chunked_anns


def split_data(dataset, split_ratio):
    d = {}
    file_ids = dataset.unique("doc")
    k = int(len(file_ids) * split_ratio)
    random.shuffle(file_ids)
    d["validation"] = dataset.filter(lambda x: x["doc"] in file_ids[:k])
    if split_ratio == 0:  # dummy validation data comes from train data
        d["validation"] = dataset.filter(lambda x: x["doc"] in file_ids[:32])
    d["train"] = dataset.filter(lambda x: x["doc"] in file_ids[k:])
    return DatasetDict(d)


def get_stats(dataset):
    annotated_sequences = dataset["train"].filter(
        lambda x: x["annotations"] is not None
    )
    nb_annotated_sequences = len(annotated_sequences)

    def get_count(x):
        x["annotation_count"] = len(x["annotations"])
        return x

    dataset_with_counts = annotated_sequences.map(get_count)
    total_annotations = sum(dataset_with_counts["annotation_count"][:])
    return f"Annotated sequences: {nb_annotated_sequences} out of {len(dataset['train'])}\nTotal annotations: {total_annotations}"


@click.group()
def preprocess():
    pass


@preprocess.command()
@click.option(
    "-i",
    "--input",
    type=click.Path(),
    default="MultiClinAI-training_data_v1.1-260225/MultiClinNER/",
)
@click.option("-o", "--output", type=click.Path(), default="data/training")
@click.option("-s", "--synthetic_annotations", type=click.Path(), default=None)
@click.option("-r", "--split-ratio", type=click.FLOAT, default=0.1)
@click.option("-j", "--output-json", is_flag=True)
@click.option("-m", "--max-token-length", default=120)
@click.option("-l", "--language", default=None)
def training(
    input,
    output,
    synthetic_annotations,
    split_ratio,
    output_json,
    max_token_length,
    language,
):
    if language is None:
        lang_datasets = [
            Dataset.from_generator(extract_dataset(traindir, max_token_length))
            for traindir in glob(f"{input}/*NER*/*train")
        ]
        dataset = concatenate_datasets(lang_datasets)
        language = "all"
    else:
        traindir = glob(f"{input}/*NER-{language}/*train")[0]
        if synthetic_annotations is not None:
            dataset = Dataset.from_generator(
                extract_dataset(traindir, max_token_length, synthetic_annotations)
            )
            language += "+synth"
        else:
            dataset = Dataset.from_generator(
                extract_dataset(traindir, max_token_length)
            )

    output = f"{output}_{language}_{max_token_length}"
    if output_json:
        dataset.to_json(f"{output}.json")

    dataset = split_data(dataset, split_ratio)
    logging.info(get_stats(dataset))

    os.makedirs(output, exist_ok=True)
    dataset.save_to_disk(output)


@preprocess.command()
@click.option(
    "-i",
    "--input",
    type=click.Path(),
    default="MultiClinAI-training+NER_test_bg_v1.2_260318/MultiClinNER/",
)
@click.option("-o", "--output", type=click.Path(), default="data/inference")
@click.option("-j", "--output-json", is_flag=True)
@click.option("-m", "--max-token-length", default=150)
@click.option("-l", "--language", default=None)
def predict(
    input,
    output,
    output_json,
    max_token_length,
    language,
):
    if language is None:
        lang_datasets = [
            Dataset.from_generator(
                extract_inference_dataset(traindir, max_token_length)
            )
            for traindir in glob(f"{input}/*NER*/*test")
        ]
        dataset = concatenate_datasets(lang_datasets)
        language = "all"
    else:
        traindir = glob(f"{input}/*NER-{language}/*test")[0]
        dataset = Dataset.from_generator(
            extract_inference_dataset(traindir, max_token_length)
        )

    output = f"{output}_{language}_{max_token_length}"
    if output_json:
        dataset.to_json(f"{output}.json")

    os.makedirs(output, exist_ok=True)
    dataset.save_to_disk(output)


@preprocess.command()
@click.option(
    "-i",
    "--input",
    type=click.Path(),
    default="MultiClinAI-training+NER_test_bg_v1.2.1_260320.zip",
)
@click.option("-o", "--output", type=click.Path(), default="data/testing")
@click.option("-j", "--output-json", is_flag=True)
@click.option("-m", "--max-token-length", default=150)
@click.option("-l", "--language", default=None)
@click.option("-n", "--batch-name", default="batch1")
@click.option(
    "-t",
    "--tokenizer",
    default=None,
    help="tokenizer name; chunk with tokenizer instead of word length",
)
def testing(
    input, output, output_json, max_token_length, language, batch_name, tokenizer
):
    dataset = Dataset.from_generator(
        extract_testing_dataset(
            input,
            max_token_length,
            language,
            batch_name=batch_name,
            tokenizer=tokenizer,
        )
    )
    if language is None:
        language = "all"
    output = f"{output}_{batch_name}_{language}"
    if tokenizer is None:
        output += f"_{max_token_length}"
    else:
        output += f"_{tokenizer}"
    if output_json:
        dataset.to_json(f"{output}.json")
    os.makedirs(output, exist_ok=True)
    dataset.save_to_disk(output)


if __name__ == "__main__":
    preprocess()
