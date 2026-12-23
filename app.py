"""Antarmuka Web Interaktif (Streamlit) untuk Agen Evaluasi Pembelajaran."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agen_evaluasi_nlp.agent import AgenEvaluasiPembelajaran
from agen_evaluasi_nlp.config import (
    CONTOH_UJI,
    DATA_PATH,
    DEFAULT_AMBANG_KEKUATAN,
    DEFAULT_AMBANG_KELUHAN,
    DEFAULT_MIN_DATA,
    HISTORICAL_BENCHMARKS,
    METRICS_PATH,
    SENTIMENT_COLORS,
    STATUS_COLORS,
)

st.set_page_config(
    page_title="Agen Evaluasi Pembelajaran — NLP",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Styling ringan agar tampilan bersih dan profesional
st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #1E3A8A 0%, #0F766E 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero-card h1 { margin: 0; font-size: 1.75rem; color: white; }
    .hero-card p { margin: 0.35rem 0 0 0; opacity: 0.92; font-size: 0.96rem; }
    .badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        color: white;
    }
    .quote-box {
        border-left: 4px solid #E45756;
        background: #FEF2F2;
        padding: 0.55rem 0.85rem;
        border-radius: 0 8px 8px 0;
        margin: 0.35rem 0;
        color: #1F2937;
        font-style: italic;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_agent(backend: str) -> AgenEvaluasiPembelajaran:
    return AgenEvaluasiPembelajaran(backend=backend)


@st.cache_data
def load_edurabsa_test() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, keep_default_na=False)
    df = df[df["text"].str.strip() != ""]
    return df[df["split"] == "test"][["text", "category", "sentiment"]].reset_index(drop=True)


# ------------------------------------------------------------------
# HEADER
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <h1>🎓 Agen Evaluasi Pembelajaran (NLP Agent)</h1>
        <p>Analisis sentimen ulasan mahasiswa berbasis pre-trained Transformer, deteksi aspek otomatis, explainability, dan rekomendasi perbaikan untuk dosen & program studi.</p>
        <p style="font-size:0.84rem; opacity:0.85; margin-top:0.5rem;">Sarah Nurul Yakin (1237050014) · NLP-A · UIN Sunan Gunung Djati Bandung</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# SIDEBAR KONFIGURASI AGEN
# ------------------------------------------------------------------
tersedia = AgenEvaluasiPembelajaran.backend_tersedia()
if not tersedia:
    st.error(
        "Model belum ditemukan di `agen_evaluasi_nlp/models/`. "
        "Jalankan perintah: `python -m agen_evaluasi_nlp.train_local_models`"
    )
    st.stop()

backend_labels = {
    "distilbert": "DistilBERT (fine-tuned)",
    "minilm": "all-MiniLM-L6-v2 + Logistic Regression",
    "svm": "TF-IDF + Calibrated Linear SVM",
}

with st.sidebar:
    st.header("⚙️ Pengaturan Agen")
    selected_backend = st.selectbox(
        "Model sentimen aktif",
        options=tersedia,
        format_func=lambda k: backend_labels.get(k, k),
    )
    agent = load_agent(selected_backend)
    st.caption(f"Backend aktif: `{agent.model_label}`")

    st.divider()
    st.subheader("Ambang Keputusan (Policy)")
    ambang_keluhan = (
        st.slider("Prioritas Perbaikan (% negatif ≥)", 10, 80, int(DEFAULT_AMBANG_KELUHAN * 100), 5)
        / 100.0
    )
    ambang_kekuatan = (
        st.slider("Kekuatan (% positif ≥)", 40, 95, int(DEFAULT_AMBANG_KEKUATAN * 100), 5) / 100.0
    )
    min_data = st.number_input("Minimal ulasan per aspek", min_value=1, max_value=100, value=DEFAULT_MIN_DATA)

    st.divider()
    st.markdown(
        """
        **Alur Kerja Agen:**
        1. **Persepsi** — Terima ulasan tunggal / CSV batch
        2. **Pengetahuan** — Tool sentimen, deteksi aspek, occlusion, & guardrail
        3. **Keputusan** — Agregasi & penetapan status per aspek
        4. **Aksi** — Laporan prioritas, kutipan, & rekomendasi
        """
    )

# ------------------------------------------------------------------
# TABS
# ------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(
    [
        "🔍 Analisis Ulasan Tunggal",
        "📊 Evaluasi Batch (Semester)",
        "🧠 Arsitektur & Performa Model",
    ]
)

# ==================== TAB 1: ANALISIS TUNGGAL ====================
with tab1:
    st.subheader("Uji Agen pada Satu Ulasan Mahasiswa")
    st.write("Pilih contoh cepat atau ketik ulasan berbahasa Inggris Anda sendiri:")

    if "input_ulasan" not in st.session_state:
        st.session_state["input_ulasan"] = CONTOH_UJI[0][1]

    cols = st.columns(len(CONTOH_UJI))
    for col, (label, contoh) in zip(cols, CONTOH_UJI):
        if col.button(label, use_container_width=True):
            st.session_state["input_ulasan"] = contoh

    teks_input = st.text_area(
        "Teks ulasan mahasiswa:",
        value=st.session_state["input_ulasan"],
        height=110,
        placeholder="Type a student review in English...",
    )
    kategori_opsional = st.text_input(
        "Kategori aspek (opsional — kosongkan agar dideteksi otomatis oleh agen):",
        value="",
        placeholder="Contoh: COURSE#WORKLOAD atau STAFF#TEACHING",
    )

    if st.button("🚀 Analisis dengan Agen", type="primary"):
        if not teks_input.strip():
            st.warning("Silakan isi teks ulasan terlebih dahulu.")
        else:
            hasil = agent.analisis_ulasan(teks_input, kategori=kategori_opsional or None)
            warna = SENTIMENT_COLORS[hasil["label"]]

            c1, c2 = st.columns([1.2, 1.0])
            with c1:
                st.markdown(
                    f"""
                    <div style="border:1px solid #E5E7EB; border-radius:12px; padding:1rem 1.2rem; background:white;">
                        <div style="font-size:0.85rem; color:#6B7280;">Hasil Prediksi Sentimen</div>
                        <div style="margin:0.4rem 0;">
                            <span class="badge" style="background:{warna}; font-size:1.05rem;">
                                {hasil['label'].upper()}
                            </span>
                            <span style="margin-left:0.6rem; font-weight:600; color:#111827;">
                                Keyakinan: {hasil['keyakinan']*100:.1f}%
                            </span>
                        </div>
                        <div style="margin-top:0.6rem; font-size:0.9rem; color:#374151;">
                            <b>Aspek terdeteksi:</b> <code>{hasil['aspek']}</code>
                        </div>
                        <div style="margin-top:0.45rem; font-size:0.9rem; color:#374151;">
                            <b>Rekomendasi agen:</b> {hasil['rekomendasi']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if hasil["peringatan"]:
                    for p in hasil["peringatan"]:
                        st.warning(f"⚠️ **Guardrail Agen:** {p}")

            with c2:
                prob_df = pd.DataFrame(
                    {
                        "Sentimen": list(hasil["proba"].keys()),
                        "Probabilitas": [v * 100 for v in hasil["proba"].values()],
                    }
                )
                fig = px.bar(
                    prob_df,
                    x="Probabilitas",
                    y="Sentimen",
                    orientation="h",
                    color="Sentimen",
                    color_discrete_map=SENTIMENT_COLORS,
                    range_x=[0, 100],
                    text=prob_df["Probabilitas"].map(lambda x: f"{x:.1f}%"),
                    title="Distribusi Probabilitas 3 Kelas",
                )
                fig.update_layout(height=230, showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig, use_container_width=True)

            st.markdown("#### 🔎 Kata Paling Berpengaruh (Leave-One-Out Occlusion)")
            if hasil["kata_berpengaruh"]:
                kw_df = pd.DataFrame(
                    hasil["kata_berpengaruh"], columns=["Kata", "Penurunan Probabilitas"]
                )
                fig_kw = px.bar(
                    kw_df,
                    x="Penurunan Probabilitas",
                    y="Kata",
                    orientation="h",
                    text=kw_df["Penurunan Probabilitas"].map(lambda x: f"-{x:.3f}"),
                    color_discrete_sequence=["#2563EB"],
                )
                fig_kw.update_layout(
                    height=220,
                    yaxis={"categoryorder": "total ascending"},
                    margin=dict(l=10, r=10, t=10, b=10),
                )
                st.plotly_chart(fig_kw, use_container_width=True)
            else:
                st.info("Tidak ada satu kata tunggal yang menurunkan probabilitas secara signifikan.")

# ==================== TAB 2: EVALUASI BATCH ====================
with tab2:
    st.subheader("Evaluasi Kumpulan Ulasan Mahasiswa per Aspek")
    sumber = st.radio(
        "Pilih sumber data ulasan:",
        ["Gunakan data uji resmi EduRABSA (1.266 temuan)", "Unggah file CSV sendiri"],
        horizontal=True,
    )

    df_batch: pd.DataFrame | None = None
    if sumber.startswith("Gunakan"):
        df_batch = load_edurabsa_test()
    else:
        uploaded = st.file_uploader(
            "Unggah CSV (wajib memiliki kolom `text`; kolom `category` & `sentiment` opsional)",
            type=["csv"],
        )
        if uploaded is not None:
            df_batch = pd.read_csv(uploaded, keep_default_na=False)
            if "text" not in df_batch.columns:
                st.error("File CSV wajib memiliki kolom `text`.")
                df_batch = None

    if df_batch is not None and st.button("📋 Jalankan Evaluasi Agen", type="primary"):
        with st.spinner("Agen sedang menganalisis seluruh ulasan..."):
            out = agent.evaluasi_batch(
                df_batch,
                min_data=int(min_data),
                ambang_keluhan=ambang_keluhan,
                ambang_kekuatan=ambang_kekuatan,
            )

        r = out["ringkasan"]
        lap = out["laporan"]

        # KPI Cards
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Ulasan", f"{r['total_ulasan']:,}")
        k2.metric("Prioritas Perbaikan", r["n_prioritas"])
        k3.metric("Aspek Kekuatan", r["n_kekuatan"])
        k4.metric("Keluhan (Prediksi)", f"{r['pct_negatif']}%")
        k5.metric("Perlu Tinjauan Manual", r["n_tinjauan_manual"])

        if r["ada_label_nyata"]:
            st.success(
                f"✅ Validasi terhadap label manusia — Akurasi batch: **{r['akurasi_batch']*100:.1f}%** | "
                f"MAE % keluhan per aspek: **{r.get('mae_keluhan_poin', '-')} poin** | "
                f"Korelasi: **{r.get('korelasi_keluhan', '-')}**"
            )

        # Jejak langkah agen
        with st.expander("🧾 Lihat Jejak Langkah (Trace) Agen"):
            for step in out["jejak_agen"]:
                st.markdown(f"- {step}")

        # Visualisasi sentimen per aspek
        col_l, col_r = st.columns([1.2, 1.0])
        with col_l:
            chart_df = lap[lap["jumlah"] >= min_data].sort_values("negatif_%", ascending=True)
            if not chart_df.empty:
                fig_stack = go.Figure()
                for col_name, lbl, color in [
                    ("negatif_%", "Negatif", SENTIMENT_COLORS["negative"]),
                    ("netral_%", "Netral", SENTIMENT_COLORS["neutral"]),
                    ("positif_%", "Positif", SENTIMENT_COLORS["positive"]),
                ]:
                    fig_stack.add_trace(
                        go.Bar(
                            y=chart_df["aspek"],
                            x=chart_df[col_name],
                            name=lbl,
                            orientation="h",
                            marker_color=color,
                        )
                    )
                fig_stack.add_vline(
                    x=ambang_keluhan * 100,
                    line_dash="dash",
                    line_color="#111827",
                    annotation_text=f"Ambang {int(ambang_keluhan*100)}%",
                )
                fig_stack.update_layout(
                    barmode="stack",
                    title="Komposisi Sentimen per Aspek",
                    xaxis_title="Persentase (%)",
                    height=460,
                    margin=dict(l=10, r=10, t=40, b=20),
                )
                st.plotly_chart(fig_stack, use_container_width=True)

        with col_r:
            if r["ada_label_nyata"] and "negatif_nyata_%" in lap.columns:
                cmp_df = lap[lap["jumlah"] >= min_data].sort_values("negatif_nyata_%", ascending=True)
                fig_cmp = go.Figure()
                fig_cmp.add_trace(
                    go.Bar(
                        y=cmp_df["aspek"],
                        x=cmp_df["negatif_nyata_%"],
                        name="Nyata (Label Manusia)",
                        orientation="h",
                        marker_color="#9CA3AF",
                    )
                )
                fig_cmp.add_trace(
                    go.Bar(
                        y=cmp_df["aspek"],
                        x=cmp_df["negatif_%"],
                        name="Prediksi Agen",
                        orientation="h",
                        marker_color="#E45756",
                    )
                )
                fig_cmp.update_layout(
                    barmode="group",
                    title="% Negatif: Nyata vs Prediksi Agen",
                    xaxis_title="% Negatif",
                    height=460,
                    margin=dict(l=10, r=10, t=40, b=20),
                )
                st.plotly_chart(fig_cmp, use_container_width=True)
            else:
                pie_df = pd.DataFrame(
                    {
                        "Status": list(STATUS_COLORS.keys()),
                        "Jumlah": [
                            r["n_prioritas"],
                            r["n_dipantau"],
                            r["n_kekuatan"],
                            r["n_belum_cukup"],
                        ],
                    }
                )
                fig_pie = px.pie(
                    pie_df,
                    values="Jumlah",
                    names="Status",
                    color="Status",
                    color_discrete_map=STATUS_COLORS,
                    title="Proporsi Status Aspek",
                    hole=0.45,
                )
                fig_pie.update_layout(height=420)
                st.plotly_chart(fig_pie, use_container_width=True)

        # Kartu Prioritas Perbaikan & Kutipan
        st.markdown("### 🚨 Aspek Prioritas Perbaikan & Rekomendasi")
        prioritas = lap[lap["status"] == "PRIORITAS PERBAIKAN"]
        if prioritas.empty:
            st.info("Tidak ada aspek yang melewati ambang keluhan saat ini.")
        else:
            for _, row in prioritas.iterrows():
                with st.expander(
                    f"🔴 {row['aspek']} — {row['negatif_%']}% negatif ({row['jumlah']} ulasan)",
                    expanded=True,
                ):
                    st.markdown(f"**Rekomendasi tindakan:** {row['rekomendasi']}")
                    if row["kutipan_negatif"]:
                        st.markdown("**Kutipan ulasan negatif (keyakinan tertinggi):**")
                        for q in row["kutipan_negatif"]:
                            st.markdown(f'<div class="quote-box">"{q}"</div>', unsafe_allow_html=True)

        # Tabel lengkap
        st.markdown("### 📋 Tabel Laporan Lengkap per Aspek")
        kolom_tampil = ["aspek", "jumlah", "negatif_%", "netral_%", "positif_%", "status"]
        if "negatif_nyata_%" in lap.columns:
            kolom_tampil += ["negatif_nyata_%", "selisih_poin"]
        st.dataframe(lap[kolom_tampil], use_container_width=True, hide_index=True)

        # Tombol Unduh Laporan
        md_report = agent.buat_laporan_markdown(out)
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "⬇️ Unduh Laporan (Markdown)",
            data=md_report,
            file_name="laporan_evaluasi_pembelajaran.md",
            mime="text/markdown",
            use_container_width=True,
        )
        dl2.download_button(
            "⬇️ Unduh Tabel Aspek (CSV)",
            data=lap.drop(columns=["kutipan_negatif"]).to_csv(index=False),
            file_name="ringkasan_aspek_evaluasi.csv",
            mime="text/csv",
            use_container_width=True,
        )

# ==================== TAB 3: ARSITEKTUR & PERFORMA ====================
with tab3:
    st.subheader("Perbandingan Model pada Dataset EduRABSA (Test Set)")

    rows_bench = list(HISTORICAL_BENCHMARKS)
    if METRICS_PATH.exists():
        local_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        for key, info in local_metrics.get("models", {}).items():
            rows_bench.append(
                {
                    "model": f"{info['name']} (lokal)",
                    "accuracy": info["accuracy"],
                    "macro_f1": info["macro_f1"],
                    "source": "Evaluasi Lokal (UAS)",
                }
            )
    bench_df = pd.DataFrame(rows_bench)
    bench_df["Akurasi (%)"] = (bench_df["accuracy"] * 100).round(2)
    bench_df["Macro-F1"] = bench_df["macro_f1"].round(4)

    fig_b = px.bar(
        bench_df.melt(
            id_vars=["model", "source"],
            value_vars=["accuracy", "macro_f1"],
            var_name="Metrik",
            value_name="Skor",
        ),
        x="model",
        y="Skor",
        color="Metrik",
        barmode="group",
        text_auto=".3f",
        range_y=[0, 1],
        title="Perbandingan Akurasi & Macro-F1 Antar Pendekatan Model",
        color_discrete_sequence=["#2563EB", "#10B981"],
    )
    fig_b.update_layout(height=390, xaxis_title="", margin=dict(l=10, r=10, t=45, b=20))
    st.plotly_chart(fig_b, use_container_width=True)

    st.dataframe(
        bench_df[["model", "Akurasi (%)", "Macro-F1", "source"]].rename(
            columns={"model": "Model", "source": "Sumber"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### 🏗️ Komponen Arsitektur Agen")
    c1, c2, c3, c4 = st.columns(4)
    c1.info("**1. Persepsi**\n\nMenerima teks ulasan tunggal atau file CSV ulasan semester.")
    c2.info("**2. Pengetahuan / Tools**\n\nModel sentimen (Transformer / SVM), detektor aspek, occlusion, & guardrail.")
    c3.info("**3. Keputusan**\n\nAgregasi sentimen per aspek & aturan ambang batas (policy engine).")
    c4.info("**4. Aksi**\n\nLaporan eksekutif, status prioritas, kutipan keluhan, & rekomendasi prodi.")

    st.markdown("### ⚠️ Keterbatasan & Rencana Pengembangan")
    st.markdown(
        """
        - **Bahasa:** Data latih EduRABSA berbahasa Inggris; versi Indonesia disarankan menggunakan fine-tuning **IndoBERT**.
        - **Ketidakseimbangan kelas:** Kelas *neutral* (~8,6%) paling sedikit sehingga menjadi tantangan utama.
        - **Ambang keputusan:** Nilai default 40% (prioritas) dan 70% (kekuatan) perlu dikalibrasi bersama dosen/prodi.
        - **DistilBERT Fine-tuned:** Bobot terbaik dari UTS (`train_distilbert.py`) dapat langsung ditaruh di `agen_evaluasi_nlp/models/distilbert_sentimen` dan otomatis dipilih sebagai model utama.
        """
    )
