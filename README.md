# Agen Evaluasi Pembelajaran (UAS NLP)

Implementasi produk **NLP Agent** untuk menganalisis sentimen ulasan mahasiswa berdasarkan dataset **EduRABSA** dan menyusun laporan evaluasi otomatis beserta rekomendasi perbaikan untuk dosen maupun program studi.

- **Nama:** Sarah Nurul Yakin
- **NIM:** 1237050014
- **Kelas:** NLP-A — UIN Sunan Gunung Djati Bandung

## Arsitektur Agen

1. **Persepsi (Input):** Teks ulasan tunggal atau kumpulan ulasan batch (CSV).
2. **Pengetahuan (Tools):**
   - `tool_sentimen`: Klasifikasi sentimen 3 kelas (`negative`, `neutral`, `positive`) dengan dukungan *pluggable backend*:
     - **DistilBERT (fine-tuned)** (`models/distilbert_sentimen`) — sesuai desain UTS CPMK 0502.
     - **Pre-trained Transformer `all-MiniLM-L6-v2` + Logistic Regression** (`models/minilm_sentimen.joblib`) — berjalan offline/lokal.
     - **TF-IDF + Calibrated Linear SVM** (`models/svm_sentimen.joblib`) — baseline cepat.
   - `tool_deteksi_aspek`: Deteksi otomatis 22 kategori aspek EduRABSA.
   - `tool_kata_berpengaruh`: Explainability (*leave-one-out occlusion*).
   - `tool_cek_keandalan`: *Guardrail* peringatan (teks pendek, non-Inggris, keyakinan < 60%, teks terlalu panjang).
3. **Keputusan (Policy Engine):** Agregasi sentimen per aspek dan penetapan status (`PRIORITAS PERBAIKAN`, `KEKUATAN`, `DIPANTAU`, `BELUM CUKUP BUKTI`).
4. **Aksi (Output):** Laporan evaluasi interaktif (Streamlit), kutipan keluhan, rekomendasi tindakan, serta ekspor laporan Markdown dan CSV.

## Cara Menjalankan

### 1. Latih model lokal (sudah dijalankan)
```bash
python -m agen_evaluasi_nlp.train_local_models
```

### 2. Jalankan Website Terintegrasi (Direkomendasikan)
Dari folder `NLP`:
```bash
python agen_evaluasi_nlp/web_app.py
```
Atau klik dua kali file `JALANKAN_WEBSITE.bat` di folder `NLP`, lalu buka `http://127.0.0.1:8000`.

### 3. Alternatif: Antarmuka Streamlit
Dari folder `NLP`:
```bash
streamlit run agen_evaluasi_nlp/app.py
```
*(Jika sudah berada di dalam folder `agen_evaluasi_nlp`, cukup jalankan `streamlit run app.py`.)*

### 4. (Opsional) Fine-tuning DistilBERT sesuai notebook UTS
Jalankan di lingkungan dengan akses internet / GPU (mis. Google Colab):
```bash
python -m agen_evaluasi_nlp.train_distilbert
```
Hasilnya akan otomatis terdeteksi di `agen_evaluasi_nlp/models/distilbert_sentimen` dan diprioritaskan oleh agen.

## Notebooks (`notebooks/`)

- `notebooks/UAS_EduSense_AI_Demo.ipynb` — Notebook demo alur *NLP Agent* UAS (analisis tunggal, *occlusion*, *guardrail*, evaluasi *batch*, dan grafik perbandingan model).
- `notebooks/CPMK_0502_UTS_NLP_Agen_Evaluasi.ipynb` — Notebook eksperimen UTS CPMK 0502 (DistilBERT *fine-tuned*).
- `notebooks/Asesmen_CPMK0501_1237050014_Sarah_Nurul_Yakin.ipynb` — Notebook eksperimen CPMK 0501 (Word Embedding + BiLSTM & TF-IDF + Linear SVM).
