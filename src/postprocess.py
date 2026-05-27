import csv
from lightning.pytorch.callbacks import BasePredictionWriter
import lightning as L
import numpy as np
import os

i2tag = {1: "DISEASE", 3: "SYMPTOM", 5: "PROCEDURE"}
tag2i = {"DISEASE": 1, "SYMPTOM": 3, "PROCEDURE": 5}


class PredictionWriter(BasePredictionWriter):

    def __init__(self, output_path):
        super().__init__("batch")
        self.output_path = output_path
        self.predictions = {tag: [] for tag in tag2i}

    def write_on_batch_end(
        self,
        trainer,
        pl_module,
        prediction,
        batch_indices,
        batch,
        batch_idx,
        dataloader_idx,
    ):
        if prediction.size(dim=0) > 1:
            batch_entities = get_entities(
                prediction.cpu().numpy(),
                batch["start_offsets"].cpu().numpy(),
                batch["end_offsets"].cpu().numpy(),
                batch["label"],
                batch["filename"],
                batch["text"],
                batch["text_offset"],
            )
            for tag, elist in batch_entities.items():
                self.predictions[tag] += elist
        else:
            print(
                f"Error for {batch['filename']}, text offset: {batch['text_offset']}\n{batch['text']}"
            )

    def on_predict_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        output_dir = os.path.dirname(self.output_path)
        os.makedirs(output_dir, exist_ok=True)
        for tag in self.predictions:
            write_predictions(
                self.output_path.replace(".tsv", f"_{tag.lower()}.tsv"),
                self.predictions[tag],
            )


def write_predictions(output_path, predictions):
    with open(output_path, "w", newline="") as csvfile:
        fieldnames = ["filename", "label", "start_span", "end_span", "text"]
        writer = csv.DictWriter(csvfile, delimiter="\t", fieldnames=fieldnames)
        writer.writeheader()
        for prediction in predictions:
            writer.writerow(prediction)


def get_entities(
    batch_predictions,
    start_offsets,
    end_offsets,
    trg_labels,
    filenames,
    texts,
    text_offsets,
):
    entities = {tag: [] for tag in tag2i}
    for i in range(0, len(batch_predictions)):
        prediction = batch_predictions[i, :]
        batch_entities = get_instance_entities(
            prediction,
            start_offsets[i, :],
            end_offsets[i, :],
            texts[i],
            filenames[i],
            trg_labels[i],
            text_offsets[i],
        )
        for tag, elist in batch_entities.items():
            entities[tag] += elist

    return entities


def get_filename(filename, label, trg_label):
    if label == trg_label:
        return filename
    else:
        return filename.replace(trg_label.lower(), label.lower())


def get_instance_entities(
    prediction, start_offsets, end_offsets, text, filename, trg_label_str, text_offset
):
    entities = {tag: [] for tag in tag2i}
    trg_label = tag2i[trg_label_str]
    start_indices = np.flatnonzero(prediction == trg_label)
    all_starts = np.append(np.flatnonzero(prediction % 2 == 1), prediction.shape[0])
    if start_indices.size == 0:
        return entities
    end_slices = np.append(start_indices[1:], prediction.shape[0])
    for inds in np.transpose(np.vstack((start_indices, end_slices))):
        next_start = min(inds[1], all_starts[np.flatnonzero(all_starts > inds[0])[0]])
        subpred = prediction[inds[0] : next_start]
        end_index = (
            inds[0] + np.flatnonzero(np.isin(subpred, [trg_label, trg_label + 1]))[-1]
        )
        start_span = start_offsets[inds[0]].item()
        end_span = end_offsets[end_index].item()
        if end_span == 0:
            end_span = end_offsets[inds[0]].item()
        if end_span == start_span:
            continue
        entities[trg_label_str].append(
            {
                "filename": filename,
                "label": trg_label_str,
                "start_span": text_offset + start_span,
                "end_span": text_offset + end_span,
                "text": text[start_span:end_span],
            }
        )
    return entities
