"""E-Nose Signal Lab -- GUI Qt Bersama (PySide6 + QML, Bab 6 Modul).

Mendaftarkan ``@QmlElement class Backend(QObject)`` pada modul QML
``com.its.enose`` versi ``1.0`` sesuai kontrak Tabel 6.2 Modul:
  - Mendukung seluruh berkas CSV terpadu di ``sample_data/`` (8 dataset).
  - Pemilih mesin komputasi ``Python (NumPy)`` vs ``Rust (PyO3)``.
  - Ekspor sinyal terfilter via ``saveCsv(path)`` (kolom: time_s,raw,baseline,filtered).
  - Eksekusi headless & tangkapan layar otomatis melalui ``ENOSE_SCREENSHOT``
    dan ``QT_QPA_PLATFORM=offscreen`` serta argumen CLI opsional.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

# Pastikan renderer software Qt Quick aktif saat mode offscreen / headless screenshot
if os.environ.get("QT_QPA_PLATFORM") == "offscreen" or os.environ.get("ENOSE_SCREENSHOT"):
    os.environ.setdefault("QT_QUICK_BACKEND", "software")
    os.environ.setdefault("QSG_RHI_BACKEND", "software")

import numpy as np  # noqa: E402
from PySide6.QtCore import Property, QObject, QTimer, QUrl, Signal, Slot  # noqa: E402
from PySide6.QtGui import QFont, QFontDatabase, QGuiApplication  # noqa: E402
from PySide6.QtQml import QQmlApplicationEngine, QmlElement  # noqa: E402
from PySide6.QtQuickControls2 import QQuickStyle  # noqa: E402

from enose_sps import backend as dsp_backend  # noqa: E402
from enose_sps import loaders, pipeline  # noqa: E402

QML_IMPORT_NAME = "com.its.enose"
QML_IMPORT_MAJOR_VERSION = 1

ENGINE_PY = "Python (NumPy)"
ENGINE_RS = "Rust (PyO3)"

_CLI_CONFIG: Dict[str, object] = {
    "file": "",
    "screenshot": "",
    "engine": ENGINE_PY,
    "channel": "0",
    "baseline": "none",
    "n_base": 10,
    "filter": "butter_lowpass",
    "size": 15,
    "cutoff": 0.10,
    "order": 4,
    "sigma": 3.0,
    "zero_phase": True,
    "window": "hann",
}


def _url_to_path(url_or_path: str) -> Path:
    s = str(url_or_path).strip()
    if s.startswith("file:"):
        return Path(QUrl(s).toLocalFile())
    return Path(s)


def _fmt_num(val: float) -> str:
    av = abs(val)
    if av == 0.0:
        return "0"
    if av >= 1.0e5 or (0.0 < av < 1.0e-3):
        return f"{val:.4e}"
    if abs(val - round(val)) < 1.0e-9 and av < 1.0e5:
        return f"{int(round(val))}"
    return f"{val:.4f}"


@QmlElement
class Backend(QObject):
    """Objek Backend QML ``com.its.enose 1.0`` sesuai Tabel 6.2 Modul."""

    metaChanged = Signal()
    dataChanged = Signal()
    statusChanged = Signal()
    engineChanged = Signal()

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._engines: List[str] = [ENGINE_PY]
        if dsp_backend.HAS_RUST_PYO3:
            self._engines.append(ENGINE_RS)

        req_eng = str(_CLI_CONFIG.get("engine", ENGINE_PY))
        self._backend_name: str = req_eng if req_eng in self._engines else self._engines[0]
        self._file_name: str = "(belum ada berkas)"
        self._file_path: Path | None = None
        self._status: str = "Siap — buka berkas CSV terpadu dari sample_data/."
        self._feature_text: str = ""
        self._channels: List[str] = []
        self._fs: float = 1.0
        self._axis_kind: str = "time_s"
        self._base_len: int = int(_CLI_CONFIG.get("n_base", 10))
        self._active_ch: int = 0

        self._time_np: np.ndarray = np.zeros(0, dtype=np.float64)
        self._data_np: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._last_raw_col: np.ndarray = np.zeros(0, dtype=np.float64)
        self._last_base_col: np.ndarray = np.zeros(0, dtype=np.float64)
        self._last_filt_col: np.ndarray = np.zeros(0, dtype=np.float64)

        self._arr: Dict[str, List[float]] = {
            "time": [],
            "raw": [],
            "filt": [],
            "specF": [],
            "specX": [],
            "specY": [],
            "respF": [],
            "respDb": [],
        }

    # ---------------- Properti Kontrak Tabel 6.2 ----------------
    @Property(str, notify=statusChanged)
    def status(self) -> str:
        return self._status

    @Property(str, notify=metaChanged)
    def fileName(self) -> str:
        return self._file_name

    @Property(str, notify=dataChanged)
    def featureText(self) -> str:
        return self._feature_text

    @Property(str, notify=engineChanged)
    def backendName(self) -> str:
        return self._backend_name

    @Property("QStringList", constant=True)
    def engines(self) -> List[str]:
        return self._engines

    @Property("QStringList", notify=metaChanged)
    def channels(self) -> List[str]:
        return self._channels

    @Property(float, notify=metaChanged)
    def fs(self) -> float:
        return float(self._fs)

    @Property("QVariantList", notify=dataChanged)
    def timeAxis(self) -> List[float]:
        return self._arr["time"]

    @Property("QVariantList", notify=dataChanged)
    def rawData(self) -> List[float]:
        return self._arr["raw"]

    @Property("QVariantList", notify=dataChanged)
    def filtData(self) -> List[float]:
        return self._arr["filt"]

    @Property("QVariantList", notify=dataChanged)
    def specF(self) -> List[float]:
        return self._arr["specF"]

    @Property("QVariantList", notify=dataChanged)
    def specX(self) -> List[float]:
        return self._arr["specX"]

    @Property("QVariantList", notify=dataChanged)
    def specY(self) -> List[float]:
        return self._arr["specY"]

    @Property("QVariantList", notify=dataChanged)
    def respF(self) -> List[float]:
        return self._arr["respF"]

    @Property("QVariantList", notify=dataChanged)
    def respDb(self) -> List[float]:
        return self._arr["respDb"]

    # ---------------- Properti Pelengkap Label Sumbu & CLI ----------------
    @Property(str, notify=metaChanged)
    def timeLabel(self) -> str:
        if self._axis_kind == "stored_sample_index" or self._axis_kind == "sample_idx":
            return "stored sample index (no Ts)"
        if self._axis_kind == "heater_V" or "voltage" in self._axis_kind.lower():
            return "heater voltage (V)"
        if "irregular" in self._axis_kind.lower():
            return "irregular timestamp (s)"
        return "time (s)"

    @Property(str, notify=metaChanged)
    def freqUnit(self) -> str:
        if self._axis_kind == "stored_sample_index" or self._axis_kind == "sample_idx":
            return "cycles/sample"
        if self._axis_kind == "heater_V" or "voltage" in self._axis_kind.lower():
            return "cycles/V"
        return "Hz"

    @Property(str, notify=metaChanged)
    def freqLabel(self) -> str:
        return f"frequency ({self.freqUnit})"

    @Property(str, constant=True)
    def sampleDirUrl(self) -> str:
        return QUrl.fromLocalFile(str(ROOT / "sample_data")).toString()

    @Property(str, constant=True)
    def exportDirUrl(self) -> str:
        out = ROOT / "results"
        out.mkdir(parents=True, exist_ok=True)
        return QUrl.fromLocalFile(str(out)).toString()

    @Property(str, constant=True)
    def initBaseline(self) -> str:
        return str(_CLI_CONFIG["baseline"])

    @Property(int, constant=True)
    def initNBase(self) -> int:
        return int(_CLI_CONFIG["n_base"])

    @Property(str, constant=True)
    def initFilter(self) -> str:
        return str(_CLI_CONFIG["filter"])

    @Property(int, constant=True)
    def initSize(self) -> int:
        return int(_CLI_CONFIG["size"])

    @Property(float, constant=True)
    def initCutoff(self) -> float:
        return float(_CLI_CONFIG["cutoff"])

    @Property(int, constant=True)
    def initOrder(self) -> int:
        return int(_CLI_CONFIG["order"])

    @Property(float, constant=True)
    def initSigma(self) -> float:
        return float(_CLI_CONFIG["sigma"])

    @Property(bool, constant=True)
    def initZeroPhase(self) -> bool:
        return bool(_CLI_CONFIG["zero_phase"])

    @Property(str, constant=True)
    def initWindow(self) -> str:
        return str(_CLI_CONFIG["window"])

    # ---------------- Metode / Slot Kontrak Tabel 6.2 + saveCsv ----------------
    @Slot(result=str)
    def initialFile(self) -> str:
        cfg_file = str(_CLI_CONFIG.get("file", "")).strip()
        if cfg_file:
            p = Path(cfg_file)
            if not p.is_absolute():
                p = (ROOT / p) if (ROOT / p).exists() else (ROOT / "sample_data" / p)
            if p.exists():
                return str(p.resolve())
        sdir = ROOT / "sample_data"
        preferred = sdir / "explosives__exp_003_Explosives.csv"
        if preferred.exists():
            return str(preferred.resolve())
        csvs = sorted(p for p in sdir.glob("*.csv") if p.name != "manifest.csv")
        return str(csvs[0].resolve()) if csvs else ""

    @Slot(result=str)
    def screenshotPath(self) -> str:
        return str(_CLI_CONFIG.get("screenshot", ""))

    @Slot(result=int)
    def resolveInitChannel(self) -> int:
        raw_ch = str(_CLI_CONFIG.get("channel", "0")).strip()
        if not self._channels:
            return 0
        if raw_ch in self._channels:
            return self._channels.index(raw_ch)
        for idx, cname in enumerate(self._channels):
            if cname.lower() == raw_ch.lower():
                return idx
        try:
            v = int(raw_ch)
            return max(0, min(v, len(self._channels) - 1))
        except ValueError:
            return 0

    @Slot(int)
    def setBaseLen(self, n_base: int) -> None:
        self._base_len = max(1, int(n_base))

    @Slot(str)
    def setEngine(self, name: str) -> None:
        s = str(name).strip()
        if s in self._engines and s != self._backend_name:
            self._backend_name = s
            self.engineChanged.emit()

    @Slot(str, result=bool)
    def openFile(self, url: str) -> bool:
        try:
            path = _url_to_path(url)
            if not path.exists():
                self._status = f"Berkas tidak ditemukan: {path}"
                self.statusChanged.emit()
                return False
            rec = loaders.read_unified_csv(path)
            if rec.data.ndim != 2 or rec.data.shape[0] < 2 or rec.data.shape[1] < 1:
                self._status = f"Format CSV tidak valid (butuh >=2 baris & >=1 kanal): {path.name}"
                self.statusChanged.emit()
                return False

            self._file_path = path
            self._file_name = path.name
            self._channels = list(rec.channels)
            self._fs = float(rec.fs) if rec.fs > 0 else 1.0
            self._axis_kind = str(rec.meta.get("axis", "time_s"))
            self._time_np = np.ascontiguousarray(rec.time, dtype=np.float64)
            self._data_np = np.ascontiguousarray(rec.data, dtype=np.float64)
            self._arr["time"] = self._time_np.tolist()
            self._active_ch = 0

            inv_note = " [PERINGATAN: berkas saturasi invalid]" if str(rec.meta.get("invalid", "")).lower() == "true" else ""
            irr_note = " [PERINGATAN: sampling tak seragam]" if "irregular" in self._axis_kind.lower() else ""
            self._status = (
                f"{self._file_name} ({rec.data.shape[0]} sampel, {rec.data.shape[1]} kanal){inv_note}{irr_note}"
            )
            self.metaChanged.emit()
            self.statusChanged.emit()
            return True
        except Exception as exc:  # pragma: no cover - proteksi UI
            self._status = f"Gagal memuat CSV: {exc}"
            self.statusChanged.emit()
            return False

    @Slot(int, str, str, int, float, int, float, bool, str)
    def process(
        self,
        ch: int,
        baseline: str,
        filt: str,
        size: int,
        cutoff: float,
        order: int,
        sigma: float,
        zero_phase: bool,
        win: str,
    ) -> None:
        if self._data_np.size == 0 or not self._channels:
            return
        ch_idx = max(0, min(int(ch), len(self._channels) - 1))
        self._active_ch = ch_idx
        x_col = self._data_np[:, ch_idx]
        be_key = "rust" if self._backend_name == ENGINE_RS else "python"

        try:
            out = pipeline.run(
                x_col,
                fs=self._fs,
                baseline=baseline,
                n_base=self._base_len,
                filt=filt,
                size=int(size),
                cutoff=float(cutoff),
                order=int(order),
                sigma=float(sigma),
                zero_phase=bool(zero_phase),
                spec_win=win,
                backend=be_key,
            )
        except ValueError as exc:
            self._status = f"Peringatan parameter ({self._channels[ch_idx]}): {exc}"
            self.statusChanged.emit()
            return

        self._last_raw_col = x_col.copy()
        self._last_base_col = out["raw_base"]
        self._last_filt_col = out["filtered"]

        self._arr["raw"] = self._last_base_col.tolist()
        self._arr["filt"] = self._last_filt_col.tolist()
        self._arr["specF"] = out["spec_f"].tolist()
        self._arr["specX"] = out["spec_x"].tolist()
        self._arr["specY"] = out["spec_y"].tolist()
        self._arr["respF"] = out["resp_f"].tolist()
        self._arr["respDb"] = out["resp_db"].tolist()

        feats = out["features"]
        taps_str = (
            f"{out['taps_b']} (non-lin)"
            if out["taps_a"] == 0
            else f"{out['taps_b']} / {out['taps_a']}"
        )
        rows = [
            ("peak", _fmt_num(feats["peak"])),
            ("t_peak", _fmt_num(feats["t_peak"])),
            ("steady_state", _fmt_num(feats["steady_state"])),
            ("area", _fmt_num(feats["area"])),
            ("max_slope", _fmt_num(feats["max_slope"])),
            ("min_slope", _fmt_num(feats["min_slope"])),
            ("rise_time_10_90", _fmt_num(feats["rise_time_10_90"])),
            ("energy", _fmt_num(feats["energy"])),
            ("spectral_centroid_bin", f"{out['spectral_centroid_bin']:.3f}"),
            ("SNR (raw vs filt) dB", f"{out['snr_db']:.3f}"),
            ("filter taps b / a", taps_str),
            ("compute time (ms)", f"{out['elapsed_ms']:.3f}"),
        ]
        self._feature_text = "\n".join(f"{k:<22s} {v:>11s}" for k, v in rows)

        ch_name = self._channels[ch_idx]
        self._status = f"{self._file_name} | channel {ch_name} | engine: {self._backend_name}"
        self.dataChanged.emit()
        self.statusChanged.emit()

    @Slot(str, result=bool)
    def saveCsv(self, path: str) -> bool:
        """Simpan sinyal aktif ke CSV dengan kolom: time_s,raw,baseline,filtered."""
        if self._time_np.size == 0 or self._last_filt_col.size == 0:
            self._status = "Tidak ada data terfilter untuk diekspor."
            self.statusChanged.emit()
            return False
        try:
            out_path = _url_to_path(path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            mat = np.column_stack([
                self._time_np,
                self._last_raw_col,
                self._last_base_col,
                self._last_filt_col,
            ])
            header = "time_s,raw,baseline,filtered"
            np.savetxt(out_path, mat, delimiter=",", header=header, comments="", fmt="%.10g")
            self._status = f"Berhasil ekspor CSV ({len(self._time_np)} baris) -> {out_path.name}"
            self.statusChanged.emit()
            return True
        except Exception as exc:
            self._status = f"Gagal ekspor CSV: {exc}"
            self.statusChanged.emit()
            return False


def _parse_bool(val: str | bool) -> bool:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on", "y"):
        return True
    if s in ("0", "false", "no", "off", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Nilai boolean tidak valid: {val}")


def _normalize_engine(val: str) -> str:
    s = val.strip().lower()
    if s in ("rust", "pyo3", "rust (pyo3)", "rs"):
        return ENGINE_RS
    return ENGINE_PY


def parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E-Nose Signal Lab (PySide6 + QML)")
    p.add_argument("csv_file", nargs="?", default="", help="Berkas CSV terpadu awal (opsional)")
    p.add_argument("--screenshot", default=os.environ.get("ENOSE_SCREENSHOT", ""), help="Simpan tangkapan layar ke PNG lalu keluar")
    p.add_argument("--engine", default="python", help="Mesin komputasi: python atau rust")
    p.add_argument("--channel", default="0", help="Nama kanal (mis. MOX1, G01) atau indeks 0-based")
    p.add_argument("--baseline", default="none", choices=list(pipeline.BASELINE_MODES))
    p.add_argument("--n-base", type=int, default=10)
    p.add_argument("--filter", default="butter_lowpass", choices=list(pipeline.FILTER_KEYS))
    p.add_argument("--size", type=int, default=15)
    p.add_argument("--cutoff", type=float, default=0.10, help="Cutoff sebagai fraksi Nyquist (0..1)")
    p.add_argument("--order", type=int, default=4)
    p.add_argument("--sigma", type=float, default=3.0)
    p.add_argument("--zero-phase", nargs="?", const=True, default=True, type=_parse_bool)
    p.add_argument("--no-zero-phase", dest="zero_phase", action="store_false")
    p.add_argument("--window", default="hann", choices=list(pipeline.SPECTRUM_WINDOWS))
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv
    args = parse_args(raw_argv)

    if args.screenshot:
        os.environ.setdefault("QT_QUICK_BACKEND", "software")
        os.environ.setdefault("QSG_RHI_BACKEND", "software")

    _CLI_CONFIG.update({
        "file": args.csv_file,
        "screenshot": args.screenshot,
        "engine": _normalize_engine(args.engine),
        "channel": str(args.channel),
        "baseline": args.baseline,
        "n_base": args.n_base,
        "filter": args.filter,
        "size": args.size,
        "cutoff": args.cutoff,
        "order": args.order,
        "sigma": args.sigma,
        "zero_phase": bool(args.zero_phase),
        "window": args.window,
    })

    QQuickStyle.setStyle("Basic")
    app = QGuiApplication([sys.argv[0]])
    app.setApplicationName("E-Nose Signal Lab")
    app.setOrganizationName("ITS")

    # Daftarkan font sistem secara eksplisit agar QT_QPA_PLATFORM=offscreen merender teks tajam
    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for fname in ("arial.ttf", "arialbd.ttf", "segoeui.ttf", "segoeuib.ttf", "consola.ttf", "consolab.ttf"):
        fpath = win_fonts / fname
        if fpath.exists():
            QFontDatabase.addApplicationFont(str(fpath))
    for linux_font in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ):
        if Path(linux_font).exists():
            QFontDatabase.addApplicationFont(linux_font)
    if "Arial" in QFontDatabase.families():
        app.setFont(QFont("Arial", 9))

    engine = QQmlApplicationEngine()
    qml_path = ROOT / "qml" / "Main.qml"
    engine.load(QUrl.fromLocalFile(str(qml_path.resolve())))
    if not engine.rootObjects():
        print(f"Gagal memuat QML: {qml_path}", file=sys.stderr)
        return 1

    win = engine.rootObjects()[0]

    if args.screenshot:
        shot_path = Path(args.screenshot)
        if not shot_path.is_absolute():
            shot_path = ROOT / shot_path
        shot_path.parent.mkdir(parents=True, exist_ok=True)

        def _capture_and_quit():
            app.processEvents()
            img = win.grabWindow()
            if img.isNull() or not img.save(str(shot_path)):
                print(f"Gagal menyimpan tangkapan layar ke {shot_path}", file=sys.stderr)
                app.exit(2)
                return
            print(f"Tangkapan layar tersimpan: {shot_path} ({img.width()}x{img.height()})")
            app.quit()

        QTimer.singleShot(500, _capture_and_quit)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
