# ============================================================================
# gnuplot/run_all.gp -- Skrip Master Visualisasi Gnuplot (01 s.d. 09)
# Jalankan dari root repositori: gnuplot gnuplot/run_all.gp
# ============================================================================
print ">>> Menjalankan paket visualisasi Gnuplot (01..09) -> results/gnuplot_figures/ ..."

load "gnuplot/01_beef_smoothing.gp"
print "  [1/9] 01_beef_smoothing.png selesai"

load "gnuplot/02_pork_dft_window.gp"
print "  [2/9] 02_pork_dft_window.png selesai"

load "gnuplot/03_explosives_phase_comp.gp"
print "  [3/9] 03_explosives_phase_comp.png selesai"

load "gnuplot/04_polymer_onset_xcorr.gp"
print "  [4/9] 04_polymer_onset_xcorr.png selesai"

load "gnuplot/05_staircase_thermal.gp"
print "  [5/9] 05_staircase_thermal.png selesai"

load "gnuplot/06_calibration_dropout_drift.gp"
print "  [6/9] 06_calibration_dropout_drift.png selesai"

load "gnuplot/07_nh3h2_regression.gp"
print "  [7/9] 07_nh3h2_regression.png selesai"

load "gnuplot/08_fruit_irregular_dt.gp"
print "  [8/9] 08_fruit_irregular_dt.png selesai"

load "gnuplot/09_benchmark_py_rust.gp"
print "  [9/9] 09_benchmark_py_rust.png selesai"

print ">>> Seluruh 9 grafik Gnuplot berhasil dibuat tanpa error."
