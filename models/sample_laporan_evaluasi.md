# Laporan Evaluasi Pembelajaran — Agen NLP

- **Model aktif:** Transformer all-MiniLM-L6-v2 + Logistic Regression
- **Total ulasan dianalisis:** 1266
- **Distribusi sentimen:** Positif 56.0% | Netral 17.6% | Negatif 26.4%
- **Ulasan perlu tinjauan manual (keyakinan < 60%):** 464
- **Ringkasan status aspek:** 4 Prioritas Perbaikan | 8 Kekuatan | 8 Dipantau | 2 Belum Cukup Bukti

## Aspek Prioritas Perbaikan

### COURSE#WORKLOAD (55.2% negatif dari 29 ulasan)
- **Rekomendasi:** Tinjau ulang distribusi tugas dan tenggat waktu per minggu agar beban belajar proporsional dengan SKS.
- **Contoh keluhan mahasiswa:**
  - "freaked out amount of work"
  - "becomes unbearable readings"

### COURSE#COURSE MATERIALS (45.0% negatif dari 40 ulasan)
- **Rekomendasi:** Perbarui slide, modul, atau referensi bacaan agar lebih jelas, terstruktur, dan mudah diakses.
- **Contoh keluhan mahasiswa:**
  - "horrible : / Book"
  - "completely unhelpful PD videos"

### COURSE#ASSESSMENT (43.4% negatif dari 76 ulasan)
- **Rekomendasi:** Evaluasi rubrik penilaian, kesesuaian soal ujian dengan CPMK, serta transparansi umpan balik nilai.
- **Contoh keluhan mahasiswa:**
  - "basically impossible to study for Her tests"
  - "basically impossible to study for Her tests"

### STAFF#ATTITUDE (41.7% negatif dari 48 ulasan)
- **Rekomendasi:** Bangun komunikasi yang lebih suportif, terbuka terhadap pertanyaan, dan menghargai mahasiswa.
- **Contoh keluhan mahasiswa:**
  - "problem his attitude"
  - "went crazy with reporting TAs"

## Ringkasan Seluruh Aspek

| Aspek | Jumlah | Negatif (%) | Netral (%) | Positif (%) | Status |
|---|---:|---:|---:|---:|---|
| UNIVERSITY#COST | 6 | 66.7 | 16.7 | 16.7 | BELUM CUKUP BUKTI |
| COURSE#TECHNOLOGY & TOOLS | 3 | 66.7 | 0.0 | 33.3 | BELUM CUKUP BUKTI |
| COURSE#WORKLOAD | 29 | 55.2 | 37.9 | 6.9 | PRIORITAS PERBAIKAN |
| COURSE#COURSE MATERIALS | 40 | 45.0 | 17.5 | 37.5 | PRIORITAS PERBAIKAN |
| COURSE#ASSESSMENT | 76 | 43.4 | 28.9 | 27.6 | PRIORITAS PERBAIKAN |
| STAFF#ATTITUDE | 48 | 41.7 | 4.2 | 54.2 | PRIORITAS PERBAIKAN |
| COURSE#OVERALL | 127 | 37.0 | 15.7 | 47.2 | DIPANTAU |
| STAFF#TEACHING | 198 | 33.3 | 14.1 | 52.5 | DIPANTAU |
| COURSE#LEARNING ACTIVITY | 57 | 31.6 | 21.1 | 47.4 | DIPANTAU |
| UNIVERSITY#INFORMATION & SERVICES | 31 | 25.8 | 16.1 | 58.1 | DIPANTAU |
| COURSE#CONTENT | 74 | 24.3 | 50.0 | 25.7 | DIPANTAU |
| COURSE#DIFFICULTY | 80 | 22.5 | 25.0 | 52.5 | DIPANTAU |
| STAFF#OVERALL | 122 | 18.9 | 4.1 | 77.0 | KEKUATAN |
| STAFF#PERSONAL TRAITS | 42 | 16.7 | 11.9 | 71.4 | KEKUATAN |
| UNIVERSITY#SOCIAL ENGAGEMENT & ACTIVITIES | 49 | 16.3 | 34.7 | 49.0 | DIPANTAU |
| STAFF#HELPFULNESS | 31 | 16.1 | 6.5 | 77.4 | KEKUATAN |
| UNIVERSITY#OVERALL | 98 | 12.2 | 10.2 | 77.6 | KEKUATAN |
| UNIVERSITY#PROGRAMME | 21 | 9.5 | 9.5 | 81.0 | KEKUATAN |
| UNIVERSITY#CAMPUS & FACILITIES | 95 | 8.4 | 11.6 | 80.0 | KEKUATAN |
| STAFF#KNOWLEDGE & SKILLS | 16 | 6.2 | 0.0 | 93.8 | KEKUATAN |
| UNIVERSITY#CULTURE & DIVERSITY | 13 | 0.0 | 30.8 | 69.2 | DIPANTAU |
| UNIVERSITY#OPPORTUNITIES | 10 | 0.0 | 20.0 | 80.0 | KEKUATAN |

## Jejak Langkah Agen

- 1. persepsi: menggunakan kategori aspek dari input pengguna.
- 2. tool_sentimen (minilm): 1266 ulasan diklasifikasi (464 berkeyakinan < 60%).
- 3. pengelompokan: 22 kategori aspek ditemukan.
- 4. keputusan: 4 prioritas perbaikan, 8 kekuatan, 8 dipantau, 2 belum cukup bukti.