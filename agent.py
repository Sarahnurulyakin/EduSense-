"""Modul inti Agen Evaluasi Pembelajaran (Perceive -> Tools -> Decide -> Act)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .config import (
    ASPECT_MODEL_PATH,
    DEFAULT_AMBANG_KEKUATAN,
    DEFAULT_AMBANG_KELUHAN,
    DEFAULT_MAX_LEN,
    DEFAULT_MIN_DATA,
    DISTILBERT_DIR,
    ID2LABEL,
    LABELS,
    METRICS_PATH,
    MINILM_HF_NAME,
    MINILM_MODEL_PATH,
    REKOMENDASI_ASPEK,
    SVM_MODEL_PATH,
)


class AgenEvaluasiPembelajaran:
    """Agen NLP untuk menganalisis sentimen ulasan mahasiswa dan menyusun rekomendasi evaluasi.

    Backend model yang didukung (dipilih otomatis atau manual):
    - ``distilbert``: DistilBERT hasil fine-tuning (sesuai desain UTS CPMK 0502)
    - ``minilm``: Pre-trained Transformer ``all-MiniLM-L6-v2`` + Logistic Regression (lokal/offline)
    - ``svm``: Baseline TF-IDF + Calibrated Linear SVM (sangat cepat)
    """

    def __init__(self, backend: str = "auto", max_len: int = DEFAULT_MAX_LEN) -> None:
        self.max_len = max_len
        self.backend = self._pilih_backend(backend)
        self.model_label = ""
        self._encoder = None
        self._clf = None
        self._tokenizer = None
        self._hf_model = None
        self._device = "cpu"
        self._aspect_clf = None

        self._muat_model()
        self._muat_model_aspek()

    @staticmethod
    def backend_tersedia() -> list[str]:
        tersedia: list[str] = []
        if DISTILBERT_DIR.exists() and (DISTILBERT_DIR / "config.json").exists():
            tersedia.append("distilbert")
        if MINILM_MODEL_PATH.exists():
            tersedia.append("minilm")
        if SVM_MODEL_PATH.exists():
            tersedia.append("svm")
        return tersedia

    def _pilih_backend(self, requested: str) -> str:
        tersedia = self.backend_tersedia()
        if not tersedia:
            raise FileNotFoundError(
                "Belum ada model terlatih di folder agen_evaluasi_nlp/models/. "
                "Jalankan `python -m agen_evaluasi_nlp.train_local_models` terlebih dahulu."
            )
        if requested == "auto":
            return tersedia[0]
        if requested not in tersedia:
            raise ValueError(f"Backend '{requested}' tidak tersedia. Pilihan: {tersedia}")
        return requested

    def _muat_model(self) -> None:
        if self.backend == "distilbert":
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._tokenizer = AutoTokenizer.from_pretrained(str(DISTILBERT_DIR))
            self._hf_model = AutoModelForSequenceClassification.from_pretrained(
                str(DISTILBERT_DIR)
            ).to(self._device)
            self._hf_model.eval()
            self.model_label = "DistilBERT (fine-tuned, distilbert-base-uncased)"

        elif self.backend == "minilm":
            from sentence_transformers import SentenceTransformer

            artifact = joblib.load(MINILM_MODEL_PATH)
            self._encoder = SentenceTransformer(
                artifact.get("encoder_name", MINILM_HF_NAME),
                local_files_only=True,
            )
            self._clf = artifact["classifier"]
            self.model_label = "Transformer all-MiniLM-L6-v2 + Logistic Regression"

        elif self.backend == "svm":
            artifact = joblib.load(SVM_MODEL_PATH)
            self._clf = artifact["pipeline"]
            self.model_label = "TF-IDF (1-2 gram) + Calibrated Linear SVM"

    def _muat_model_aspek(self) -> None:
        if ASPECT_MODEL_PATH.exists():
            self._aspect_clf = joblib.load(ASPECT_MODEL_PATH)

    def muat_metrik(self) -> dict[str, Any]:
        if METRICS_PATH.exists():
            return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        return {}

    # ------------------------------------------------------------------
    # TOOLS
    # ------------------------------------------------------------------
    def _prediksi_proba(self, teks: list[str], batch_size: int = 64) -> np.ndarray:
        if not teks:
            return np.empty((0, len(LABELS)))

        if self.backend == "distilbert":
            import torch

            outputs = []
            with torch.no_grad():
                for i in range(0, len(teks), batch_size):
                    enc = self._tokenizer(
                        teks[i : i + batch_size],
                        truncation=True,
                        max_length=self.max_len,
                        padding=True,
                        return_tensors="pt",
                    ).to(self._device)
                    logits = self._hf_model(**enc).logits
                    probs = torch.softmax(logits, dim=1).cpu().numpy()
                    outputs.append(probs)
            return np.vstack(outputs)

        if self.backend == "minilm":
            emb = self._encoder.encode(
                teks,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            return self._clf.predict_proba(emb)

        # svm baseline
        return self._clf.predict_proba(teks)

    def tool_sentimen(self, teks: list[str]) -> tuple[list[str], list[float], np.ndarray]:
        """Tool klasifikasi sentimen: mengembalikan (label, keyakinan, probabilitas)."""
        proba = self._prediksi_proba(teks)
        idx = proba.argmax(axis=1)
        labels = [ID2LABEL[int(k)] for k in idx]
        confs = [round(float(v), 4) for v in proba.max(axis=1)]
        return labels, confs, proba

    def tool_deteksi_aspek(self, teks: str) -> str:
        """Tool deteksi kategori aspek otomatis (jika pengguna tidak mengisi kategori)."""
        if self._aspect_clf is None or not teks.strip():
            return "COURSE#OVERALL"
        return str(self._aspect_clf.predict([teks])[0])

    def tool_kata_berpengaruh(
        self, teks: str, kelas_idx: int, n: int = 4
    ) -> list[tuple[str, float]]:
        """Tool explainability: leave-one-out occlusion untuk melihat pengaruh tiap kata."""
        kata = teks.split()
        if len(kata) < 2:
            return []
        dasar = float(self._prediksi_proba([teks])[0][kelas_idx])
        varian = [" ".join(kata[:i] + kata[i + 1 :]) for i in range(len(kata))]
        turun = dasar - self._prediksi_proba(varian)[:, kelas_idx]
        urutan = np.argsort(-turun)[:n]
        return [(kata[i], round(float(turun[i]), 3)) for i in urutan if turun[i] > 0.001]

    def tool_cek_keandalan(self, teks: str, proba: np.ndarray) -> list[str]:
        """Tool guardrail: mendeteksi kondisi ketika prediksi model kurang dapat dipercaya."""
        peringatan: list[str] = []
        kata = re.findall(r"[A-Za-z']+", teks)
        if len(kata) < 3:
            peringatan.append("Teks terlalu pendek (< 3 kata), hasil mungkin kurang bermakna.")
        if len(kata) >= 6 and not any(w.lower() in ENGLISH_STOP_WORDS for w in kata):
            peringatan.append(
                "Teks terdeteksi kemungkinan bukan berbahasa Inggris. Model dilatih pada data berbahasa Inggris (EduRABSA)."
            )
        if float(proba.max()) < 0.60:
            peringatan.append(
                "Keyakinan model rendah (< 60%), disarankan ditinjau secara manual oleh dosen."
            )
        if len(kata) > self.max_len - 2:
            peringatan.append(
                f"Teks sangat panjang (> {self.max_len - 2} kata) dan sebagian informasi berisiko terpotong."
            )
        return peringatan

    # ------------------------------------------------------------------
    # PERCEIVE -> REASON -> DECIDE -> ACT
    # ------------------------------------------------------------------
    def analisis_ulasan(self, teks: str, kategori: str | None = None) -> dict[str, Any]:
        """Menganalisis satu ulasan mahasiswa secara lengkap."""
        teks_bersih = teks.strip()
        if not teks_bersih:
            raise ValueError("Teks ulasan tidak boleh kosong.")

        labels, confs, proba_arr = self.tool_sentimen([teks_bersih])
        proba = proba_arr[0]
        kelas_idx = int(proba.argmax())
        aspek = kategori.strip() if kategori and kategori.strip() else self.tool_deteksi_aspek(teks_bersih)
        peringatan = self.tool_cek_keandalan(teks_bersih, proba)
        kata_pengaruh = self.tool_kata_berpengaruh(teks_bersih, kelas_idx)
        rekomendasi = (
            REKOMENDASI_ASPEK.get(aspek, REKOMENDASI_ASPEK["COURSE#OVERALL"])
            if labels[0] == "negative"
            else "Pertahankan kualitas aspek ini dan pantau konsistensi pada semester berikutnya."
            if labels[0] == "positive"
            else "Tinjau ulasan lebih lanjut karena bersifat netral atau memuat sentimen campuran."
        )

        return {
            "teks": teks_bersih,
            "label": labels[0],
            "keyakinan": float(confs[0]),
            "proba": {lbl: round(float(proba[i]), 4) for i, lbl in enumerate(LABELS)},
            "aspek": aspek,
            "peringatan": peringatan,
            "kata_berpengaruh": kata_pengaruh,
            "rekomendasi": rekomendasi,
            "model": self.model_label,
        }

    def evaluasi_batch(
        self,
        ulasan: pd.DataFrame,
        min_data: int = DEFAULT_MIN_DATA,
        ambang_keluhan: float = DEFAULT_AMBANG_KELUHAN,
        ambang_kekuatan: float = DEFAULT_AMBANG_KEKUATAN,
        n_kutipan: int = 2,
    ) -> dict[str, Any]:
        """Menjalankan pipeline agen penuh pada sekumpulan ulasan mahasiswa."""
        if "text" not in ulasan.columns:
            raise ValueError("DataFrame wajib memiliki kolom 'text'.")

        d = ulasan.copy()
        d["text"] = d["text"].fillna("").astype(str).str.strip()
        d = d[d["text"] != ""].reset_index(drop=True)
        if d.empty:
            raise ValueError("Tidak ada teks ulasan valid untuk dievaluasi.")

        jejak: list[str] = []

        # 1. Tool deteksi aspek otomatis bila kolom category tidak tersedia
        if "category" not in d.columns or d["category"].isna().all():
            d["category"] = [self.tool_deteksi_aspek(t) for t in d["text"].tolist()]
            jejak.append("1. tool_deteksi_aspek: kategori aspek diprediksi otomatis untuk seluruh ulasan.")
        else:
            d["category"] = d["category"].fillna("").astype(str).str.strip()
            kosong_mask = d["category"] == ""
            if kosong_mask.any():
                d.loc[kosong_mask, "category"] = [
                    self.tool_deteksi_aspek(t) for t in d.loc[kosong_mask, "text"].tolist()
                ]
            jejak.append("1. persepsi: menggunakan kategori aspek dari input pengguna.")

        # 2. Tool sentimen
        labels, confs, proba = self.tool_sentimen(d["text"].tolist())
        d["pred"] = labels
        d["conf"] = confs
        d["perlu_tinjauan"] = proba.max(axis=1) < 0.60
        jejak.append(
            f"2. tool_sentimen ({self.backend}): {len(d)} ulasan diklasifikasi "
            f"({int(d['perlu_tinjauan'].sum())} berkeyakinan < 60%)."
        )

        # 3. Pengelompokan & Keputusan
        ada_label_nyata = bool(
            "sentiment" in d.columns and d["sentiment"].isin(LABELS).all()
        )
        rows: list[dict[str, Any]] = []
        for kat, g in d.groupby("category"):
            n = len(g)
            neg = float((g["pred"] == "negative").mean())
            neu = float((g["pred"] == "neutral").mean())
            pos = float((g["pred"] == "positive").mean())

            if n < min_data:
                status = "BELUM CUKUP BUKTI"
            elif neg >= ambang_keluhan:
                status = "PRIORITAS PERBAIKAN"
            elif pos >= ambang_kekuatan:
                status = "KEKUATAN"
            else:
                status = "DIPANTAU"

            kutipan = g[g["pred"] == "negative"].nlargest(n_kutipan, "conf")["text"].tolist()
            rekom = REKOMENDASI_ASPEK.get(kat, "Lakukan peninjauan lebih lanjut pada aspek ini.")

            row: dict[str, Any] = {
                "aspek": kat,
                "jumlah": n,
                "negatif_%": round(100.0 * neg, 1),
                "netral_%": round(100.0 * neu, 1),
                "positif_%": round(100.0 * pos, 1),
                "status": status,
                "kutipan_negatif": kutipan,
                "rekomendasi": rekom if status == "PRIORITAS PERBAIKAN" else "",
            }
            if ada_label_nyata:
                nyata_neg = float((g["sentiment"] == "negative").mean())
                row["negatif_nyata_%"] = round(100.0 * nyata_neg, 1)
                row["selisih_poin"] = round(abs(row["negatif_%"] - row["negatif_nyata_%"]), 1)
            rows.append(row)

        laporan = (
            pd.DataFrame(rows)
            .sort_values(["negatif_%", "jumlah"], ascending=[False, False])
            .reset_index(drop=True)
        )

        n_prioritas = int((laporan["status"] == "PRIORITAS PERBAIKAN").sum())
        n_kekuatan = int((laporan["status"] == "KEKUATAN").sum())
        n_dipantau = int((laporan["status"] == "DIPANTAU").sum())
        n_kurang = int((laporan["status"] == "BELUM CUKUP BUKTI").sum())

        jejak.append(f"3. pengelompokan: {len(laporan)} kategori aspek ditemukan.")
        jejak.append(
            f"4. keputusan: {n_prioritas} prioritas perbaikan, {n_kekuatan} kekuatan, "
            f"{n_dipantau} dipantau, {n_kurang} belum cukup bukti."
        )

        ringkasan: dict[str, Any] = {
            "total_ulasan": int(len(d)),
            "jumlah_aspek": int(len(laporan)),
            "n_prioritas": n_prioritas,
            "n_kekuatan": n_kekuatan,
            "n_dipantau": n_dipantau,
            "n_belum_cukup": n_kurang,
            "pct_positif": round(100.0 * float((d["pred"] == "positive").mean()), 1),
            "pct_netral": round(100.0 * float((d["pred"] == "neutral").mean()), 1),
            "pct_negatif": round(100.0 * float((d["pred"] == "negative").mean()), 1),
            "n_tinjauan_manual": int(d["perlu_tinjauan"].sum()),
            "model": self.model_label,
            "backend": self.backend,
            "ada_label_nyata": ada_label_nyata,
        }

        if ada_label_nyata:
            cukup = laporan[laporan["jumlah"] >= min_data]
            if len(cukup) >= 2:
                ringkasan["mae_keluhan_poin"] = round(float(cukup["selisih_poin"].mean()), 1)
                corr = cukup["negatif_%"].corr(cukup["negatif_nyata_%"])
                ringkasan["korelasi_keluhan"] = round(float(corr), 3) if pd.notna(corr) else None
            ringkasan["akurasi_batch"] = round(
                float((d["pred"] == d["sentiment"]).mean()), 4
            )

        return {
            "detail": d,
            "laporan": laporan,
            "ringkasan": ringkasan,
            "jejak_agen": jejak,
        }

    def buat_laporan_markdown(self, hasil: dict[str, Any]) -> str:
        """Aksi output: menyusun laporan evaluasi pembelajaran dalam format Markdown."""
        r = hasil["ringkasan"]
        lap: pd.DataFrame = hasil["laporan"]

        lines = [
            "# Laporan Evaluasi Pembelajaran — Agen NLP",
            "",
            f"- **Model aktif:** {r['model']}",
            f"- **Total ulasan dianalisis:** {r['total_ulasan']}",
            f"- **Distribusi sentimen:** Positif {r['pct_positif']}% | Netral {r['pct_netral']}% | Negatif {r['pct_negatif']}%",
            f"- **Ulasan perlu tinjauan manual (keyakinan < 60%):** {r['n_tinjauan_manual']}",
            f"- **Ringkasan status aspek:** {r['n_prioritas']} Prioritas Perbaikan | {r['n_kekuatan']} Kekuatan | {r['n_dipantau']} Dipantau | {r['n_belum_cukup']} Belum Cukup Bukti",
            "",
            "## Aspek Prioritas Perbaikan",
            "",
        ]

        prioritas = lap[lap["status"] == "PRIORITAS PERBAIKAN"]
        if prioritas.empty:
            lines.append("Tidak ada aspek yang melewati ambang batas keluhan.")
        else:
            for _, row in prioritas.iterrows():
                lines.append(
                    f"### {row['aspek']} ({row['negatif_%']}% negatif dari {row['jumlah']} ulasan)"
                )
                lines.append(f"- **Rekomendasi:** {row['rekomendasi']}")
                if row["kutipan_negatif"]:
                    lines.append("- **Contoh keluhan mahasiswa:**")
                    for q in row["kutipan_negatif"]:
                        lines.append(f"  - \"{q}\"")
                lines.append("")

        lines.extend(
            [
                "## Ringkasan Seluruh Aspek",
                "",
                "| Aspek | Jumlah | Negatif (%) | Netral (%) | Positif (%) | Status |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for _, row in lap.iterrows():
            lines.append(
                f"| {row['aspek']} | {row['jumlah']} | {row['negatif_%']} | "
                f"{row['netral_%']} | {row['positif_%']} | {row['status']} |"
            )

        lines.extend(["", "## Jejak Langkah Agen", ""])
        for step in hasil["jejak_agen"]:
            lines.append(f"- {step}")

        return "\n".join(lines)
