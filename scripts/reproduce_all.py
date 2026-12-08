"""Skrip reproduksi satu perintah untuk seluruh proyek Tugas Individu SPS E-Nose.

Menjalankan secara berurutan:
  1. Verifikasi / ekstraksi raw_data/Datasets.zip -> raw_data/extracted/
  2. Unit test Rust (`cargo test --release` di rust/enose-dsp)
  3. Uji kesetaraan NumPy vs SciPy vs Rust + GUI Backend (`pytest -v`)
     -> results/pytest_individu.log (serta salinan ke results/pytest.log)
  4. Benchmark Python vs Rust (`scripts/benchmark.py`) -> results/benchmark.csv
  5. Ekspor CSV terpadu (`scripts/export_unified.py`) -> sample_data/
  6. Audit & analisis 8 dataset (`scripts/run_all_datasets.py`) -> results/
  7. Pembuatan 14 figur publikasi termasuk 2 tangkapan layar GUI headless
     (`scripts/make_figures.py`) -> report/figures/
  8. Ekspor data Gnuplot (`scripts/export_gnuplot_data.py`) + render seluruh
     skrip Gnuplot (`gnuplot gnuplot/run_all.gp`) -> results/gnuplot_figures/
  9. Kompilasi laporan LaTeX (`report/Laporan_SPS_ENose_Muhammad_Mihrojul_Huda_2042251068.tex` -> `report/Laporan_SPS_ENose_Muhammad_Mihrojul_Huda_2042251068.pdf`) via
     `tools/tectonic/tectonic.exe` + verifikasi otomatis nol `??` di seluruh halaman PDF.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd: list[str], cwd: Path = ROOT, log_file: Path | None = None) -> str:
    print(f"\n>>> [{' '.join(cmd)}]")
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text(proc.stdout, encoding="utf-8")
    tail = "\n".join(proc.stdout.strip().splitlines()[-15:])
    print(tail)
    if proc.returncode != 0:
        raise RuntimeError(f"Perintah gagal (exit {proc.returncode}): {' '.join(cmd)}")
    return proc.stdout


def ensure_extracted() -> None:
    out = ROOT / "raw_data" / "extracted"
    if (out / "Datasets").exists():
        print("Dataset sudah terekstrak di raw_data/extracted/Datasets.")
        return
    zpath = ROOT / "raw_data" / "Datasets.zip"
    if not zpath.exists():
        raise FileNotFoundError(f"Arsip mentah tidak ditemukan: {zpath}")
    print(f"Mengekstrak {zpath} -> {out} (mengabaikan __MACOSX & ._*) ...")
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            fn = info.filename
            if "__MACOSX" in fn or fn.split("/")[-1].startswith("._"):
                continue
            z.extract(info, out)


def find_gnuplot() -> str:
    exe = shutil.which("gnuplot")
    if exe:
        return exe
    win_default = Path(r"C:\Program Files\gnuplot\bin\gnuplot.exe")
    if win_default.exists():
        return str(win_default)
    raise FileNotFoundError("Executable gnuplot tidak ditemukan di PATH maupun C:\\Program Files\\gnuplot\\bin\\gnuplot.exe")


def verify_gnuplot_outputs() -> None:
    fig_dir = ROOT / "results" / "gnuplot_figures"
    expected = [
        "01_beef_smoothing.png",
        "02_pork_dft_window.png",
        "03_explosives_phase_comp.png",
        "04_polymer_onset_xcorr.png",
        "05_staircase_thermal.png",
        "06_calibration_dropout_drift.png",
        "07_nh3h2_regression.png",
        "08_fruit_irregular_dt.png",
        "09_benchmark_py_rust.png",
    ]
    for fn in expected:
        p = fig_dir / fn
        if not p.exists() or p.stat().st_size == 0:
            raise RuntimeError(f"Grafik Gnuplot hilang atau kosong: {p}")
    print(f"Verifikasi Gnuplot OK: seluruh {len(expected)} grafik PNG tersedia di {fig_dir}.")


def compile_and_verify_latex() -> None:
    tex = ROOT / "report" / "Laporan_SPS_ENose_Muhammad_Mihrojul_Huda_2042251068.tex"
    pdf = ROOT / "report" / "Laporan_SPS_ENose_Muhammad_Mihrojul_Huda_2042251068.pdf"
    if not tex.exists():
        raise FileNotFoundError(f"Berkas LaTeX tidak ditemukan: {tex}")

    local_tectonic = ROOT / "tools" / "tectonic" / "tectonic.exe"
    out_log = ""
    if local_tectonic.exists():
        out_log = run([str(local_tectonic), "-X", "compile", tex.name], cwd=ROOT / "report")
    else:
        exe = shutil.which("tectonic")
        if not exe:
            raise RuntimeError("Compiler tools/tectonic/tectonic.exe tidak ditemukan.")
        out_log = run([exe, "-X", "compile", tex.name], cwd=ROOT / "report")

    if "undefined references" in out_log.lower():
        raise RuntimeError("Terdapat undefined references pada log kompilasi LaTeX!")
    if not pdf.exists() or pdf.stat().st_size == 0:
        raise RuntimeError(f"PDF keluaran tidak terbentuk: {pdf}")

    # Verifikasi otomatis nol '??' pada seluruh halaman PDF menggunakan PySide6.QtPdf
    from PySide6.QtPdf import QPdfDocument

    doc = QPdfDocument()
    doc.load(str(pdf))
    n_pages = doc.pageCount()
    if n_pages <= 0:
        raise RuntimeError(f"Gagal membaca halaman PDF: {pdf}")
    bad_pages = []
    for p in range(n_pages):
        txt = doc.getAllText(p).text()
        if "??" in txt:
            bad_pages.append(p + 1)
    if bad_pages:
        raise RuntimeError(f"Ditemukan referensi '??' belum terselesaikan pada halaman: {bad_pages}")
    print(f"Verifikasi PDF OK: {pdf} ({n_pages} halaman, 0 referensi '??').")


def main() -> None:
    if "kicad" in Path(PY).as_posix().lower():
        raise RuntimeError(f"Dilarang memakai Python KiCad ({PY}); gunakan .\\.venv\\Scripts\\python.exe")

    ensure_extracted()

    # 1. Unit test Rust
    run(["cargo", "test", "--release"], cwd=ROOT / "rust" / "enose-dsp")

    # 2. Suite pytest (simpan ke results/pytest_individu.log dan results/pytest.log)
    pytest_log = ROOT / "results" / "pytest_individu.log"
    run([PY, "-m", "pytest", "-v", "python/tests/test_dsp.py"], log_file=pytest_log)
    shutil.copyfile(pytest_log, ROOT / "results" / "pytest.log")

    # 3. Benchmark, CSV terpadu, Analisis 8 dataset, & Figur laporan + GUI headless
    run([PY, "scripts/benchmark.py"])
    run([PY, "scripts/export_unified.py"])
    run([PY, "scripts/run_all_datasets.py"])
    run([PY, "scripts/make_figures.py"])

    # 4. Ekspor data Gnuplot & render seluruh grafik Gnuplot
    run([PY, "scripts/export_gnuplot_data.py"])
    gp_exe = find_gnuplot()
    run([gp_exe, "gnuplot/run_all.gp"])
    verify_gnuplot_outputs()

    # 5. Kompilasi LaTeX & verifikasi nol '??'
    compile_and_verify_latex()
    print("\n=== REPRODUKSI LENGKAP TUGAS INDIVIDU SELESAI (100% SUKSES & BERSIH) ===")


if __name__ == "__main__":
    main()
