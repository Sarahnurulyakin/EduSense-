"""Melatih model lokal untuk Agen Evaluasi Pembelajaran (offline-ready).

Model yang dilatih dan disimpan ke `agen_evaluasi_nlp/models/`:
1. `minilm_sentimen.joblib` : Pre-trained Transformer `all-MiniLM-L6-v2` + Logistic Regression
2. `svm_sentimen.joblib`    : TF-IDF (1-2 gram) + Calibrated Linear SVM (baseline cepat)
3. `aspect_clf.joblib`      : TF-IDF + Linear SVM untuk deteksi otomatis 22 aspek EduRABSA
4. `eval_metrics.json`      : Metrik evaluasi asli pada data uji EduRABSA
"""

from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .config import (
    ASPECT_MODEL_PATH,
    DATA_PATH,
    LABEL2ID,
    LABELS,
    METRICS_PATH,
    MINILM_HF_NAME,
    MINILM_MODEL_PATH,
    MODELS_DIR,
    SEED,
    SVM_MODEL_PATH,
)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Memuat dataset dari: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, keep_default_na=False)
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)
    df["label"] = df["sentiment"].map(LABEL2ID).astype(int)

    tr = df[df["split"] == "train"].reset_index(drop=True)
    dv = df[df["split"] == "dev"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)

    X_tr, y_tr = tr["text"].tolist(), tr["label"].to_numpy()
    X_dv, y_dv = dv["text"].tolist(), dv["label"].to_numpy()
    X_te, y_te = te["text"].tolist(), te["label"].to_numpy()

    metrics: dict = {
        "dataset": {
            "total": int(len(df)),
            "train": int(len(tr)),
            "dev": int(len(dv)),
            "test": int(len(te)),
            "unique_reviews": int(df["review"].nunique()),
            "num_categories": int(df["category"].nunique()),
        },
        "models": {},
    }

    # 1. TF-IDF + Calibrated Linear SVM
    print("\n[1/3] Melatih TF-IDF + Calibrated Linear SVM...")
    t0 = time.time()
    best_c, best_dev_f1 = 1.0, -1.0
    for C in [0.3, 1.0, 2.0]:
        pipe_tmp = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
                ("svc", LinearSVC(C=C, class_weight="balanced", random_state=SEED)),
            ]
        )
        pipe_tmp.fit(X_tr, y_tr)
        f1_dv = f1_score(y_dv, pipe_tmp.predict(X_dv), average="macro")
        if f1_dv > best_dev_f1:
            best_c, best_dev_f1 = C, f1_dv

    svm_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            (
                "clf",
                CalibratedClassifierCV(
                    LinearSVC(C=best_c, class_weight="balanced", random_state=SEED),
                    cv=3,
                ),
            ),
        ]
    )
    svm_pipe.fit(X_tr, y_tr)
    pred_svm = svm_pipe.predict(X_te)
    acc_svm = accuracy_score(y_te, pred_svm)
    f1_svm = f1_score(y_te, pred_svm, average="macro")
    dt_svm = round(time.time() - t0, 2)
    joblib.dump({"pipeline": svm_pipe, "best_c": best_c}, SVM_MODEL_PATH)
    print(f"    SVM selesai ({dt_svm}s) | C={best_c} | Acc={acc_svm:.4f} | Macro-F1={f1_svm:.4f}")
    metrics["models"]["svm"] = {
        "name": "TF-IDF + Calibrated Linear SVM",
        "accuracy": round(float(acc_svm), 4),
        "macro_f1": round(float(f1_svm), 4),
        "train_seconds": dt_svm,
        "report": classification_report(
            y_te, pred_svm, target_names=LABELS, output_dict=True, zero_division=0
        ),
    }

    # 2. Pre-trained Transformer all-MiniLM-L6-v2 + Logistic Regression
    print(f"\n[2/3] Melatih {MINILM_HF_NAME} + Logistic Regression...")
    t0 = time.time()
    encoder = SentenceTransformer(MINILM_HF_NAME, local_files_only=True)
    emb_tr = encoder.encode(X_tr, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    emb_dv = encoder.encode(X_dv, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    emb_te = encoder.encode(X_te, batch_size=64, show_progress_bar=False, normalize_embeddings=True)

    best_c_lr, best_f1_lr = 1.0, -1.0
    for C in [0.5, 1.0, 2.0, 4.0]:
        lr_tmp = LogisticRegression(
            C=C, max_iter=1000, class_weight="balanced", random_state=SEED
        )
        lr_tmp.fit(emb_tr, y_tr)
        f1_dv = f1_score(y_dv, lr_tmp.predict(emb_dv), average="macro")
        if f1_dv > best_f1_lr:
            best_c_lr, best_f1_lr = C, f1_dv

    lr_clf = LogisticRegression(
        C=best_c_lr, max_iter=1000, class_weight="balanced", random_state=SEED
    )
    lr_clf.fit(emb_tr, y_tr)
    pred_lr = lr_clf.predict(emb_te)
    acc_lr = accuracy_score(y_te, pred_lr)
    f1_lr = f1_score(y_te, pred_lr, average="macro")
    dt_lr = round(time.time() - t0, 2)
    joblib.dump(
        {"encoder_name": MINILM_HF_NAME, "classifier": lr_clf, "best_c": best_c_lr},
        MINILM_MODEL_PATH,
    )
    print(f"    MiniLM selesai ({dt_lr}s) | C={best_c_lr} | Acc={acc_lr:.4f} | Macro-F1={f1_lr:.4f}")
    metrics["models"]["minilm"] = {
        "name": "all-MiniLM-L6-v2 + Logistic Regression",
        "accuracy": round(float(acc_lr), 4),
        "macro_f1": round(float(f1_lr), 4),
        "train_seconds": dt_lr,
        "report": classification_report(
            y_te, pred_lr, target_names=LABELS, output_dict=True, zero_division=0
        ),
    }

    # 3. Aspect auto-detector (22 kategori EduRABSA)
    print("\n[3/3] Melatih detektor kategori aspek otomatis...")
    t0 = time.time()
    aspect_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("svc", LinearSVC(C=1.0, class_weight="balanced", random_state=SEED)),
        ]
    )
    aspect_pipe.fit(X_tr, tr["category"].tolist())
    acc_asp = accuracy_score(te["category"].tolist(), aspect_pipe.predict(X_te))
    dt_asp = round(time.time() - t0, 2)
    joblib.dump(aspect_pipe, ASPECT_MODEL_PATH)
    print(f"    Detektor aspek selesai ({dt_asp}s) | Acc test={acc_asp:.4f}")
    metrics["aspect_detector"] = {
        "name": "TF-IDF + Linear SVM (22 kategori)",
        "accuracy": round(float(acc_asp), 4),
        "train_seconds": dt_asp,
    }

    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSemua model dan metrik berhasil disimpan ke: {MODELS_DIR}")


if __name__ == "__main__":
    main()
