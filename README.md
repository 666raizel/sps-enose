# Pengolahan Sinyal Electronic Nose (`sps-enose`) — Implementasi Python & Rust pada 8 Dataset Publik

**Penulis:** Muhammad Mihrojul Huda (NRP. `2042251068`)  
**Program Studi:** Teknologi Rekayasa Instrumentasi, Departemen Teknik Instrumentasi, Fakultas Vokasi, Institut Teknologi Sepuluh Nopember (ITS), Surabaya — 2026  
**Mata Kuliah:** Sistem Pengolahan Sinyal

---

## Peta Cepat Artefak Tugas

| Artefak | Tautan Langsung | Keterangan |
| :--- | :--- | :--- |
| **Laporan PDF** | [`report/Laporan_SPS_ENose_Muhammad_Mihrojul_Huda_2042251068.pdf`](report/Laporan_SPS_ENose_Muhammad_Mihrojul_Huda_2042251068.pdf) | Laporan lengkap terkompilasi (terverifikasi nol referensi `??`) |
| **Script LaTeX** | [`report/Laporan_SPS_ENose_Muhammad_Mihrojul_Huda_2042251068.tex`](report/Laporan_SPS_ENose_Muhammad_Mihrojul_Huda_2042251068.tex) | Kode sumber LaTeX laporan utama + figur di [`report/figures/`](report/figures/) |
| **Script & Hasil Gnuplot** | [`gnuplot/`](gnuplot/) ([`run_all.gp`](gnuplot/run_all.gp)) · [`results/gnuplot_figures/`](results/gnuplot_figures/) | 9 skrip Gnuplot mandiri (`01`–`09`), gaya [`common.gp`](gnuplot/common.gp), & 9 grafik PNG |
| **GUI Qt (E-Nose Signal Lab)** | [`python/gui/app.py`](python/gui/app.py) · [`qml/`](qml/) ([`Main.qml`](qml/Main.qml), [`Plot.qml`](qml/Plot.qml)) | Aplikasi PySide6 + Qt Quick/QML (`com.its.enose 1.0`, mode interaktif & headless) |
| **Kode Inti Python & Rust** | [`python/enose_sps/`](python/enose_sps/) · [`rust/enose-dsp/src/`](rust/enose-dsp/src/) · [`python/tests/test_dsp.py`](python/tests/test_dsp.py) | Pustaka DSP Python/NumPy & Rust murni (+ PyO3 & CLI) beserta 87 kasus uji |
| **Reproduksi Penuh (1 Perintah)** | [`scripts/reproduce_all.py`](scripts/reproduce_all.py) | Otomatisasi `cargo test`, `pytest`, analisis 8 dataset, figur, Gnuplot, & kompilasi PDF |

---

## Ringkasan Proyek

Repositori ini mengimplementasikan pustaka pengolahan sinyal digital (*Digital Signal Processing* / DSP) khusus *electronic nose* (e-nose) dari definisi matematisnya secara sejajar di **Python/NumPy** (`enose_sps.dsp`, tanpa memanggil `np.convolve`, `np.fft`, maupun SciPy) dan **Rust murni** (`rust/enose-dsp`, tanpa *crate* numerik eksternal), dijembatani melalui ekstensi **PyO3** (`enose_dsp`), biner CLI (`enose-cli`), aplikasi antarmuka grafis **E-Nose Signal Lab** (**PySide6 + Qt Quick/QML**, kontrak modul `com.its.enose 1.0`), paket skrip visualisasi mandiri **Gnuplot 6.0**, serta audit dan analisis komprehensif pada **8 dataset e-nose publik**:

1. **Beef cuts** — 12 lembar potongan daging sapi, 11 kanal MOS MQ, $N=2220$, $T_s = 60\text{ s}$.
2. **Pork adulteration** — 420 CSV (7 kelas komposisi), 8 kanal MQ (+ suhu, RH), $T_s = 2\text{ s}$, kuantisasi ADC kasar & audit panjang berkas (60 vs 120 baris).
3. **NH3/H2 gas mixture** — 35 campuran $\times 1501$ baris tersimpan, 10 fitur ternormalisasi tanpa $T_s$ (frekuensi dalam `cycles/sample`), regresi konsentrasi Ridge Leave-One-Out.
4. **Mixed explosives** — 420 rekaman HDF5, 6 kanal MOX (kanal 0 suhu dibuang), $N=300$, $T_s = 1\text{ s}$, pergeseran fasa filter kausal vs `filtfilt` & keputusan dini orde satu.
5. **Polymer vapour array** — rekaman kontinu 31,67 jam ($3800 \times 56$ kanal, $T_s = 30\text{ s}$, 47 siklus), deteksi onset turunan Savitzky–Golay, *matched filter* NCC, dan STFT.
6. **Staircase thermal modulation (OB)** — 99 sampel (11 bau $\times 9$ ulangan), 30 sensor MOS pada 15 langkah tegangan pemanas $2{,}6\text{--}5{,}4\text{ V}$ ($\Delta V = 0{,}2\text{ V}$, sumbu tegangan bukan waktu).
7. **Calibration chemicals** — 419 berkas TXT (2 batch lintas 4 bulan, 14 bahan kimia, 39 kanal gas), penyaringan 6 berkas saturasi $>1\%$, pembersihan dropout impulsif `-5000` dengan Hampel, serta analisis *drift* lintas-batch memakai koefisien Silhouette.
8. **Fruit & vegetable quality** — 40 CSV (18.174 baris, 10 komoditas, 3 MOS + 6 kanal NIR AS7263), audit 3 anomali skema kolom & selisih *timestamp* tak seragam ($\Delta t$ hingga 70,73 jam), serta fusi multimodal bebas kebocoran per objek (`GroupKFold`).

---

## Struktur Direktori

```text
sps-enose/
├── python/
│   ├── enose_sps/          # Pustaka inti Python: dsp.py, loaders.py, pipeline.py, backend.py
│   ├── gui/
│   │   └── app.py          # Aplikasi PySide6 + QML E-Nose Signal Lab (@QmlElement Backend com.its.enose 1.0)
│   └── tests/
│       └── test_dsp.py     # 87 kasus uji kesetaraan NumPy vs SciPy vs Rust + pipeline GUI + Backend QML
├── rust/
│   └── enose-dsp/          # Crate Rust murni + binding PyO3 (python.rs) + biner CLI (src/bin/enose-cli.rs)
│       └── src/            # complex.rs, linalg.rs, conv.rs, spectral.rs, filters.rs, features.rs, pipeline.rs, io.rs
├── qml/
│   ├── Main.qml            # Tata letak utama E-Nose Signal Lab (panel kontrol + fitur + 3 plot)
│   └── Plot.qml            # Komponen grafik berbasis HTML5/JS Canvas mandiri (tanpa QtCharts)
├── gnuplot/
│   ├── common.gp           # Pengaturan terminal pngcairo, palet warna, grid, dan gaya garis
│   ├── 01_beef_smoothing.gp .. 09_benchmark_py_rust.gp
│   └── run_all.gp          # Skrip master untuk merender seluruh 9 grafik Gnuplot sekaligus
├── scripts/
│   ├── export_unified.py       # Penyeragaman 8 format dataset asli -> 112 CSV terpadu di sample_data/
│   ├── benchmark.py            # Pengukuran waktu eksekusi Python/NumPy vs Rust PyO3 vs Rust CLI
│   ├── run_all_datasets.py     # Audit metadata & eksperimen pengolahan/validasi seluruh 8 dataset
│   ├── make_figures.py         # Pembuatan 14 figur laporan (termasuk 2 tangkapan layar GUI headless)
│   ├── export_gnuplot_data.py  # Ekspor data numerik terhitung ke results/gnuplot_data/*.dat
│   └── reproduce_all.py        # Skrip reproduksi ujung-ke-ujung satu perintah + verifikasi PDF
├── sample_data/            # 112 berkas CSV terpadu (# dataset=...; fs=...) + manifest.csv
├── results/                # Tabel CSV audit/klasifikasi, analysis_metrics.json, log pytest, & hasil Gnuplot
│   ├── gnuplot_data/       # Berkas .dat berheader '#' untuk Gnuplot
│   └── gnuplot_figures/    # 9 grafik PNG hasil render gnuplot/run_all.gp
├── report/
│   ├── Laporan_SPS_ENose_Muhammad_Mihrojul_Huda_2042251068.tex  # Kode sumber laporan LaTeX
│   ├── Laporan_SPS_ENose_Muhammad_Mihrojul_Huda_2042251068.pdf  # Dokumen PDF terkompilasi (terverifikasi nol '??')
│   └── figures/            # 14 figur laporan + logo ITS
├── tools/
│   └── tectonic/           # Compiler LaTeX mandiri (tectonic.exe)
├── requirements.txt        # Daftar dependensi Python
└── README.md               # Panduan proyek dan reproduksibilitas
```

---

## Prasyarat & Lingkungan Eksekusi

> **PENTING (Windows):** Selalu gunakan interpreter lingkungan virtual lokal `.\.venv\Scripts\python.exe` dan `.\.venv\Scripts\pytest.exe`. Jangan memanggil `python` global pada sistem yang memasang KiCad di `PATH`.

1. **Instalasi paket Python ke `.venv`:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. **Kompilasi crate Rust (`enose-cli`) & modul ekstensi PyO3 (`enose_dsp`):**
   ```powershell
   cd rust\enose-dsp
   cargo build --release
   ..\..\.venv\Scripts\python.exe -m maturin build --release -F python -i "C:\Users\HUDA\AppData\Local\Programs\Python\Python311\python.exe"
   cd ..\..
   $whl = Get-ChildItem rust\enose-dsp\target\wheels\enose_dsp-*.whl | Sort-Object LastWriteTime -Descending | Select-Object -First 1
   .\.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps $whl.FullName
   ```

---

## Panduan Menjalankan Ulang (Langkah demi Langkah)

Seluruh perintah berikut dijalankan dari folder utama `C:\agy-workspace\sps-enose`:

### 1. Unit Test Rust & Uji Kesetaraan Numerik Python–SciPy–Rust
```powershell
Push-Location rust\enose-dsp; cargo test --release; Pop-Location
.\.venv\Scripts\python.exe -m pytest -v python/tests/test_dsp.py
```

### 2. Audit & Analisis 8 Dataset, Benchmark, CSV Terpadu, dan Figur Laporan
```powershell
.\.venv\Scripts\python.exe scripts/benchmark.py
.\.venv\Scripts\python.exe scripts/export_unified.py
.\.venv\Scripts\python.exe scripts/run_all_datasets.py
.\.venv\Scripts\python.exe scripts/make_figures.py
```

### 3. Ekspor Data & Render Seluruh Grafik Gnuplot (`01` s.d. `09`)
```powershell
.\.venv\Scripts\python.exe scripts/export_gnuplot_data.py
gnuplot gnuplot/run_all.gp
```
Seluruh 9 grafik PNG akan terbentuk di `results/gnuplot_figures/`.

### 4. Menjalankan GUI Qt **E-Nose Signal Lab** (Interaktif & Mode Headless)
- **Mode interaktif (jendela desktop):**
  ```powershell
  .\.venv\Scripts\python.exe python/gui/app.py sample_data/explosives__exp_003_Explosives.csv
  ```
- **Mode headless (pembuatan tangkapan layar otomatis tanpa layar):**
  ```powershell
  $env:QT_QPA_PLATFORM = "offscreen"
  $env:ENOSE_SCREENSHOT = "report/figures/fig_gui_python_explosives.png"
  .\.venv\Scripts\python.exe python/gui/app.py sample_data/explosives__exp_003_Explosives.csv --engine python --channel MOX1 --filter butter_lowpass --cutoff 0.10 --order 4 --zero-phase --window hann

  $env:ENOSE_SCREENSHOT = "report/figures/fig_gui_rust_calibration.png"
  .\.venv\Scripts\python.exe python/gui/app.py sample_data/calibration__jiaozhun_20211210-anqi-50ppm-1.csv --engine rust --channel G01 --filter butter_lowpass --cutoff 0.10 --order 4 --zero-phase --window hann
  ```

### 5. Kompilasi Laporan LaTeX (`report/Laporan_SPS_ENose_Muhammad_Mihrojul_Huda_2042251068.tex` -> `.pdf`)
```powershell
Push-Location report
..\tools\tectonic\tectonic.exe -X compile Laporan_SPS_ENose_Muhammad_Mihrojul_Huda_2042251068.tex
Pop-Location
```

---

## Reproduksi Penuh Satu Perintah

Untuk menjalankan seluruh tahapan di atas secara berurutan (mulai dari `cargo test --release`, `pytest` dengan log ke `results/pytest_individu.log`, benchmark, ekspor CSV terpadu, analisis 8 dataset, pembuatan figur + tangkapan layar GUI headless, ekspor & render Gnuplot, kompilasi `report/Laporan_SPS_ENose_Muhammad_Mihrojul_Huda_2042251068.pdf`, hingga verifikasi otomatis nol referensi `??` pada seluruh halaman PDF):

```powershell
.\.venv\Scripts\python.exe scripts/reproduce_all.py
```
