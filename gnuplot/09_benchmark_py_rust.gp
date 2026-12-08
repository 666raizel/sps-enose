# ============================================================================
# gnuplot/09_benchmark_py_rust.gp -- Benchmark Kinerja Python/NumPy vs Rust (PyO3)
# ============================================================================
reset
load "gnuplot/common.gp"
set output "results/gnuplot_figures/09_benchmark_py_rust.png"

set multiplot layout 1,2 title "Benchmark Kinerja Komputasi DSP: Python (NumPy) vs Rust (PyO3 dan Native CLI)" font "Arial Bold,13"

# Panel Kiri: Waktu eksekusi rata-rata (mikrodetik, skala log)
set title "Waktu Eksekusi Rata-Rata (N = 4096; DFT N = 512)" font "Arial Bold,11"
set xlabel "Operasi DSP"
set ylabel "Waktu eksekusi rata-rata (mikrodetik, skala log)"
set xrange [0.3:7.7]
set yrange [10:40000]
set logscale y 10
set format y "10^{%T}"
set xtics noenhanced rotate by -30 left font "Arial,9.5"
set boxwidth 0.24 absolute
set style fill solid 0.88 border lc rgb "#334155"
set bmargin 6.8
set key top left
plot "results/gnuplot_data/09_benchmark.dat" using ($1-0.25):4:xtic(2) with boxes lc rgb "#2563EB" title "Python (NumPy)", \
     "" using ($1):5 with boxes lc rgb "#D97706" title "Rust (PyO3)", \
     "" using ($1+0.25):6 with boxes lc rgb "#16A34A" title "Rust Native CLI"

# Panel Kanan: Faktor percepatan Rust PyO3 terhadap Python/NumPy
set title "Faktor Percepatan Rust (PyO3) terhadap Python (NumPy)" font "Arial Bold,11"
set xlabel "Operasi DSP"
set ylabel "Faktor percepatan (Speedup x, skala log)"
set xrange [0.3:7.7]
set yrange [0.3:300]
set logscale y 10
set format y "%g x"
set xtics noenhanced rotate by -30 left font "Arial,9.5"
set boxwidth 0.50 absolute
set key top left
plot "results/gnuplot_data/09_benchmark.dat" using 1:7:xtic(2) with boxes lc rgb "#1D4ED8" title "Speedup Rust PyO3 / Python", \
     "" using 1:($7*1.28):(sprintf("%.2fx",$7)) with labels font "Arial Bold,9" tc rgb "#0F172A" notitle, \
     1.0 with lines ls 7 lw 1.5 title "Garis impas (1.0x)"

unset logscale y
unset multiplot
set output
