import lightning as L
import torch
from torchmetrics import F1Score
from transformers import AutoTokenizer, AutoModelForTokenClassification


def define_model(num_labels, pretrained_model):
    model = AutoModelForTokenClassification.from_pretrained(
        pretrained_model,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,
    )
    model.train()
    return model


class NerModule(L.LightningModule):
    def __init__(
        self,
        learning_rate=4e-5,
        pretrained_model="distilbert/distilbert-base-multilingual-cased",
        batch_size=4,
        num_labels=7,
    ):
        super().__init__()
        self.num_labels = num_labels
        self.learning_rate = float(learning_rate)
        self.tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model, add_prefix_space=True
        )
        self.model = define_model(self.num_labels, pretrained_model)
        self.batch_size = batch_size
        self.loss_fn = torch.nn.CrossEntropyLoss()
        self.micro_f1 = F1Score(
            task="multiclass",
            num_classes=self.num_labels,
            average="micro",
            ignore_index=-100,
        )
        self.micro_f1_nozero = F1Score(
            task="multiclass",
            num_classes=self.num_labels,
            average="micro",
            ignore_index=-100,
        )
        self.save_hyperparameters()

    def forward(self, **inputs):
        return self.model(**inputs)

    def training_step(self, batch, batch_idx):
        outputs = self(**batch)
        loss = outputs[0]
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        outputs = self(**batch)
        logits = outputs["logits"]
        loss = outputs[0]
        self.log("val_loss", loss)
        predictions, true_labels = torch.argmax(logits, 2), batch["labels"]
        self.micro_f1(predictions, true_labels)

        predictions, true_labels = self.correct_zero_predictions(batch, logits)
        if predictions.numel():
            self.micro_f1_nozero(predictions, true_labels)
            self.log("micro_f1_nozero", self.micro_f1_nozero)
        self.log("micro_f1", self.micro_f1)

    def test_step(self, batch, batch_idx):
        outputs = self(**batch)
        logits = outputs["logits"]
        predictions, true_labels = self.correct_zero_predictions(batch, logits)
        self.micro_f1(predictions, true_labels)
        self.log("micro_f1", self.micro_f1)

    def correct_zero_predictions(self, batch, logits):
        predictions = torch.argmax(logits, 2)
        true_labels = batch["labels"]
        # filter out cases where both predictions and true label are 0
        m1 = torch.where(predictions > 0, True, False)
        m2 = torch.where(true_labels > 0, True, False)
        m = torch.logical_or(m1, m2)
        predictions = predictions[m]
        true_labels = true_labels[m]
        return predictions, true_labels

    def predict_step(self, batch, batch_idx):
        try:
            outputs = self(**batch)
            logits = outputs["logits"]
            predictions = torch.argmax(logits, 2)
            return predictions
        except Exception:
            return torch.tensor([batch_idx])

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        return optimizer
