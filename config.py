"""Konfigurasi global untuk Agen Evaluasi Pembelajaran."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_PATH = PROJECT_DIR / "EduRABSA_ASQE_sentimen.csv"
MODELS_DIR = BASE_DIR / "models"

DISTILBERT_DIR = MODELS_DIR / "distilbert_sentimen"
MINILM_MODEL_PATH = MODELS_DIR / "minilm_sentimen.joblib"
SVM_MODEL_PATH = MODELS_DIR / "svm_sentimen.joblib"
ASPECT_MODEL_PATH = MODELS_DIR / "aspect_clf.joblib"
METRICS_PATH = MODELS_DIR / "eval_metrics.json"

MINILM_HF_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DISTILBERT_HF_NAME = "distilbert-base-uncased"

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

SENTIMENT_COLORS = {
    "negative": "#E45756",
    "neutral": "#9D9D9D",
    "positive": "#54A24B",
}

STATUS_COLORS = {
    "PRIORITAS PERBAIKAN": "#E45756",
    "DIPANTAU": "#F58518",
    "KEKUATAN": "#54A24B",
    "BELUM CUKUP BUKTI": "#9D9D9D",
}

# Ambang batas kebijakan agen (default, dapat diubah pengguna di antarmuka)
DEFAULT_MIN_DATA = 10
DEFAULT_AMBANG_KELUHAN = 0.40
DEFAULT_AMBANG_KEKUATAN = 0.70
DEFAULT_MAX_LEN = 64
SEED = 42

# Hasil evaluasi historis dari notebook CPMK 0501 & UTS CPMK 0502 (EduRABSA test set)
HISTORICAL_BENCHMARKS = [
    {
        "model": "Word Embedding + BiLSTM (CPMK 0501)",
        "accuracy": 0.6964,
        "macro_f1": 0.5928,
        "source": "Notebook CPMK 0501",
    },
    {
        "model": "TF-IDF + Linear SVM (CPMK 0501)",
        "accuracy": 0.8000,
        "macro_f1": 0.6495,
        "source": "Notebook CPMK 0501",
    },
    {
        "model": "DistilBERT fine-tuned (UTS CPMK 0502)",
        "accuracy": 0.8450,
        "macro_f1": 0.7360,
        "source": "Notebook UTS CPMK 0502 (Colab GPU)",
    },
]

# Rekomendasi tindakan untuk dosen/prodi berdasarkan kategori aspek EduRABSA
REKOMENDASI_ASPEK = {
    "COURSE#WORKLOAD": "Tinjau ulang distribusi tugas dan tenggat waktu per minggu agar beban belajar proporsional dengan SKS.",
    "COURSE#ASSESSMENT": "Evaluasi rubrik penilaian, kesesuaian soal ujian dengan CPMK, serta transparansi umpan balik nilai.",
    "COURSE#COURSE MATERIALS": "Perbarui slide, modul, atau referensi bacaan agar lebih jelas, terstruktur, dan mudah diakses.",
    "COURSE#DIFFICULTY": "Tambahkan sesi latihan bertahap, contoh soal terarah, atau kelas asistensi untuk materi sulit.",
    "COURSE#CONTENT": "Selaraskan cakupan materi dengan kebutuhan praktis dan perbaiki alur pengajaran antar topik.",
    "COURSE#LEARNING ACTIVITY": "Variasikan metode belajar aktif (diskusi, praktikum, studi kasus) dan jelaskan panduan kegiatan.",
    "COURSE#TECHNOLOGY & TOOLS": "Pastikan LMS, perangkat praktikum, dan tutorial penggunaan alat tersedia dan stabil.",
    "COURSE#OVERALL": "Lakukan evaluasi menyeluruh terhadap RPS, metode penyampaian, dan pengalaman belajar kelas.",
    "STAFF#TEACHING": "Tingkatkan kejelasan penjelasan, struktur penyampaian materi, dan interaksi tanya-jawab di kelas.",
    "STAFF#ATTITUDE": "Bangun komunikasi yang lebih suportif, terbuka terhadap pertanyaan, dan menghargai mahasiswa.",
    "STAFF#HELPFULNESS": "Sediakan jadwal konsultasi/office hours yang jelas dan percepat respons terhadap pertanyaan mahasiswa.",
    "STAFF#PERSONAL TRAITS": "Pertahankan profesionalisme serta konsistensi perilaku mengajar selama perkuliahan.",
    "STAFF#KNOWLEDGE & SKILLS": "Perkaya contoh kasus terkini dan perdalam penguasaan teknis pada topik inti mata kuliah.",
    "STAFF#OVERALL": "Lakukan refleksi bersama dosen pengampu menggunakan kutipan umpan balik spesifik dari mahasiswa.",
    "UNIVERSITY#CAMPUS & FACILITIES": "Laporkan kendala fasilitas (ruang kelas, Wi-Fi, laboratorium) kepada unit sarana dan prasarana.",
    "UNIVERSITY#INFORMATION & SERVICES": "Perjelas prosedur layanan akademik, jadwal informasi, dan kanal bantuan bagi mahasiswa.",
    "UNIVERSITY#SOCIAL ENGAGEMENT & ACTIVITIES": "Tingkatkan kualitas serta publikasi kegiatan kemahasiswaan dan ruang kolaborasi.",
    "UNIVERSITY#PROGRAMME": "Tinjau kurikulum program studi, keselarasan prasyarat mata kuliah, dan bimbingan akademik.",
    "UNIVERSITY#CULTURE & DIVERSITY": "Perkuat lingkungan belajar yang inklusif, aman, dan menghargai keberagaman mahasiswa.",
    "UNIVERSITY#OPPORTUNITIES": "Perluas informasi magang, penelitian, beasiswa, dan kegiatan pengembangan karier.",
    "UNIVERSITY#COST": "Evaluasi keterjangkauan biaya pendidikan/materi pendukung dan perjelas informasi beasiswa.",
    "UNIVERSITY#OVERALL": "Koordinasikan masukan tingkat institusi ke rapat evaluasi program studi dan fakultas.",
}

# Contoh uji cepat untuk demonstrasi di antarmuka dan presentasi
CONTOH_UJI = [
    ("Positif jelas", "The professor explains everything clearly and is always willing to help"),
    ("Negatif jelas", "The workload is way too heavy and the exams are unfair"),
    ("Negasi", "Not a bad lecturer at all"),
    ("Kalimat campuran", "Great lecturer but far too much homework"),
    ("Teks singkat", "Yes."),
    ("Bahasa Indonesia", "Dosennya baik sekali dan materinya mudah dipahami oleh mahasiswa"),
]
