"""Skrip demo CLI untuk menguji Agen Evaluasi Pembelajaran secara cepat."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agen_evaluasi_nlp.agent import AgenEvaluasiPembelajaran
from agen_evaluasi_nlp.config import CONTOH_UJI, DATA_PATH


def main() -> None:
    agent = AgenEvaluasiPembelajaran(backend="auto")
    print("=" * 72)
    print("DEMO CLI — AGEN EVALUASI PEMBELAJARAN")
    print(f"Model aktif: {agent.model_label}")
    print("=" * 72)

    print("\n--- [1] Uji Perilaku pada Contoh Kalimat ---")
    for nama, teks in CONTOH_UJI:
        res = agent.analisis_ulasan(teks)
        kata = ", ".join(f"{w}(-{d:.2f})" for w, d in res["kata_berpengaruh"]) or "-"
        print(f"\n[{nama}] \"{teks}\"")
        print(
            f"  -> Sentimen: {res['label'].upper()} ({res['keyakinan']*100:.1f}%) "
            f"| Aspek: {res['aspek']}"
        )
        print(f"  -> Kata berpengaruh: {kata}")
        for p in res["peringatan"]:
            print(f"  -> [PERINGATAN] {p}")

    print("\n--- [2] Evaluasi Batch Data Uji EduRABSA ---")
    df = pd.read_csv(DATA_PATH, keep_default_na=False)
    df_test = df[(df["split"] == "test") & (df["text"].str.strip() != "")][
        ["text", "category", "sentiment"]
    ].reset_index(drop=True)

    hasil = agent.evaluasi_batch(df_test)
    print("\nJejak langkah agen:")
    for s in hasil["jejak_agen"]:
        print(" ", s)

    r = hasil["ringkasan"]
    print(
        f"\nRingkasan: Total={r['total_ulasan']} | Prioritas={r['n_prioritas']} | "
        f"Kekuatan={r['n_kekuatan']} | Akurasi batch={r.get('akurasi_batch', 0)*100:.1f}% | "
        f"MAE keluhan={r.get('mae_keluhan_poin', '-')} poin | Korelasi={r.get('korelasi_keluhan', '-')}"
    )

    out_md = ROOT_DIR / "agen_evaluasi_nlp" / "models" / "sample_laporan_evaluasi.md"
    out_md.write_text(agent.buat_laporan_markdown(hasil), encoding="utf-8")
    print(f"\nLaporan contoh tersimpan di: {out_md}")


if __name__ == "__main__":
    main()
