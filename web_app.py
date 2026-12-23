

from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent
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
    REKOMENDASI_ASPEK,
)

WEB_DIR = PACKAGE_DIR / "web"
INDEX_HTML = WEB_DIR / "index.html"

_AGENT_CACHE: dict[str, AgenEvaluasiPembelajaran] = {}
_AGENT_LOCK = threading.Lock()


def get_agent(backend: str = "auto") -> AgenEvaluasiPembelajaran:
    with _AGENT_LOCK:
        if backend not in _AGENT_CACHE:
            _AGENT_CACHE[backend] = AgenEvaluasiPembelajaran(backend=backend)
        return _AGENT_CACHE[backend]


def get_metadata() -> dict[str, Any]:
    tersedia = AgenEvaluasiPembelajaran.backend_tersedia()
    backend_labels = {
        "distilbert": "DistilBERT (fine-tuned)",
        "minilm": "all-MiniLM-L6-v2 + Logistic Regression",
        "svm": "TF-IDF + Calibrated Linear SVM",
    }
    local_metrics = (
        json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        if METRICS_PATH.exists()
        else {}
    )
    return {
        "backends": [
            {"id": b, "label": backend_labels.get(b, b)} for b in tersedia
        ],
        "default_backend": tersedia[0] if tersedia else None,
        "contoh_uji": [{"label": lbl, "text": txt} for lbl, txt in CONTOH_UJI],
        "aspects": sorted(REKOMENDASI_ASPEK.keys()),
        "defaults": {
            "min_data": DEFAULT_MIN_DATA,
            "ambang_keluhan": int(DEFAULT_AMBANG_KELUHAN * 100),
            "ambang_kekuatan": int(DEFAULT_AMBANG_KEKUATAN * 100),
        },
        "benchmarks": HISTORICAL_BENCHMARKS,
        "local_metrics": local_metrics,
    }


class AgentRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Ringkas log agar terminal tetap bersih
        return

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        def _json_default(obj: Any) -> Any:
            if hasattr(obj, "item"):
                return obj.item()
            raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

        body = json.dumps(payload, ensure_ascii=False, default=_json_default).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, path: Path) -> None:
        if not path.exists():
            self._send_json({"error": "Halaman tidak ditemukan"}, status=404)
            return
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send_html(INDEX_HTML)
            return
        if parsed.path == "/api/health":
            self._send_json({"status": "ok", "backends": AgenEvaluasiPembelajaran.backend_tersedia()})
            return
        if parsed.path == "/api/meta":
            try:
                self._send_json(get_metadata())
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return
        self._send_json({"error": f"Endpoint tidak ditemukan: {parsed.path}"}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            data = self._read_json_body()
        except Exception as exc:
            self._send_json({"error": f"Format JSON tidak valid: {exc}"}, status=400)
            return

        if parsed.path == "/api/analyze":
            try:
                teks = str(data.get("text", "")).strip()
                kategori = data.get("category") or None
                backend = str(data.get("backend", "auto"))
                if not teks:
                    self._send_json({"error": "Teks ulasan tidak boleh kosong."}, status=400)
                    return

                agent = get_agent(backend)
                res = agent.analisis_ulasan(teks, kategori=kategori)
                res["kata_berpengaruh"] = [
                    {"word": w, "drop": d} for w, d in res["kata_berpengaruh"]
                ]
                res["trace"] = [
                    f"Persepsi: menerima teks ({len(teks.split())} kata).",
                    f"tool_sentimen ({agent.backend}): prediksi {res['label'].upper()} ({res['keyakinan']*100:.1f}%).",
                    f"tool_deteksi_aspek: kategori {res['aspek']}.",
                    f"tool_kata_berpengaruh: {len(res['kata_berpengaruh'])} kata dominan diekstrak.",
                    f"tool_cek_keandalan: {len(res['peringatan'])} peringatan guardrail.",
                ]
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if parsed.path == "/api/batch":
            try:
                backend = str(data.get("backend", "auto"))
                source = str(data.get("source", "edurabsa_test"))
                min_data = int(data.get("min_data", DEFAULT_MIN_DATA))
                ambang_keluhan = float(data.get("ambang_keluhan", 40)) / 100.0
                ambang_kekuatan = float(data.get("ambang_kekuatan", 70)) / 100.0

                if source == "csv":
                    csv_text = str(data.get("csv_text", ""))
                    if not csv_text.strip():
                        self._send_json({"error": "Isi file CSV kosong."}, status=400)
                        return
                    df_batch = pd.read_csv(io.StringIO(csv_text), keep_default_na=False)
                else:
                    df = pd.read_csv(DATA_PATH, keep_default_na=False)
                    df = df[df["text"].str.strip() != ""]
                    df_batch = df[df["split"] == "test"][
                        ["text", "category", "sentiment"]
                    ].reset_index(drop=True)

                agent = get_agent(backend)
                out = agent.evaluasi_batch(
                    df_batch,
                    min_data=min_data,
                    ambang_keluhan=ambang_keluhan,
                    ambang_kekuatan=ambang_kekuatan,
                )
                md_report = agent.buat_laporan_markdown(out)
                csv_report = out["laporan"].drop(columns=["kutipan_negatif"]).to_csv(index=False)
                laporan_records = out["laporan"].to_dict(orient="records")

                self._send_json(
                    {
                        "ringkasan": out["ringkasan"],
                        "laporan": laporan_records,
                        "jejak_agen": out["jejak_agen"],
                        "markdown_report": md_report,
                        "csv_report": csv_report,
                    }
                )
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        self._send_json({"error": f"Endpoint tidak ditemukan: {parsed.path}"}, status=404)


def main() -> None:
    parser = argparse.ArgumentParser(description="Jalankan website Agen Evaluasi Pembelajaran")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    # Pre-load default agent di background agar server langsung siap diakses
    threading.Thread(target=lambda: get_agent("auto"), daemon=True).start()

    server = ThreadingHTTPServer((args.host, args.port), AgentRequestHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Website Agen Evaluasi Pembelajaran berjalan di: {url}")
    print("Tekan Ctrl+C untuk menghentikan server.")

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer dihentikan.")
        server.server_close()


if __name__ == "__main__":
    main()
