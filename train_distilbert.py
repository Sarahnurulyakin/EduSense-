"""Skrip standalone untuk fine-tuning DistilBERT (`distilbert-base-uncased`).

Meniru eksperimen UTS CPMK 0502. Jalankan di Google Colab GPU atau lokal dengan
koneksi internet untuk mengunduh bobot `distilbert-base-uncased`.
Hasil disimpan ke `agen_evaluasi_nlp/models/distilbert_sentimen` dan akan otomatis
dipakai oleh `AgenEvaluasiPembelajaran`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from .config import (
    DATA_PATH,
    DEFAULT_MAX_LEN,
    DISTILBERT_DIR,
    DISTILBERT_HF_NAME,
    ID2LABEL,
    LABEL2ID,
    LABELS,
    SEED,
)


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss_fn = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(outputs.logits.device))
        loss = loss_fn(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss


def main() -> None:
    set_seed(SEED)
    df = pd.read_csv(DATA_PATH, keep_default_na=False)
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)
    df["labels"] = df["sentiment"].map(LABEL2ID).astype(int)

    tok = AutoTokenizer.from_pretrained(DISTILBERT_HF_NAME)

    def to_ds(split: str) -> Dataset:
        d = df[df["split"] == split][["text", "labels"]].reset_index(drop=True)
        return Dataset.from_pandas(d)

    ds = DatasetDict({s: to_ds(s) for s in ["train", "dev", "test"]})
    ds = ds.map(
        lambda b: tok(b["text"], truncation=True, max_length=DEFAULT_MAX_LEN),
        batched=True,
    )

    y_train = np.array(ds["train"]["labels"])
    class_weights = torch.tensor(
        [len(y_train) / (len(LABELS) * np.sum(y_train == i)) for i in range(len(LABELS))],
        dtype=torch.float,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        DISTILBERT_HF_NAME,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    def compute_metrics(p):
        pred = np.argmax(p.predictions, axis=1)
        return {
            "accuracy": accuracy_score(p.label_ids, pred),
            "macro_f1": f1_score(p.label_ids, pred, average="macro"),
        }

    args = TrainingArguments(
        output_dir=str(DISTILBERT_DIR / "_ckpt"),
        num_train_epochs=4,
        learning_rate=2e-5,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        seed=SEED,
        report_to="none",
        logging_strategy="epoch",
    )

    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["dev"],
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
        class_weights=class_weights,
    )
    trainer.train()

    out = trainer.predict(ds["test"])
    pred = np.argmax(out.predictions, axis=1)
    print(
        f"DistilBERT Test | Accuracy: {accuracy_score(out.label_ids, pred):.4f} "
        f"| Macro-F1: {f1_score(out.label_ids, pred, average='macro'):.4f}"
    )

    DISTILBERT_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(DISTILBERT_DIR))
    tok.save_pretrained(str(DISTILBERT_DIR))
    print(f"Model DistilBERT disimpan ke: {DISTILBERT_DIR}")


if __name__ == "__main__":
    main()
