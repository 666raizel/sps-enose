# ============================================================================
# gnuplot/06_calibration_dropout_drift.gp -- Dataset 7: Calibration Dropout & Drift
# ============================================================================
reset
load "gnuplot/common.gp"
set output "results/gnuplot_figures/06_calibration_dropout_drift.png"

set multiplot layout 1,2 title "Dataset 7 (Calibration Chemicals): Penanganan Dropout Impulsif dan Peringkat Drift Antar-Batch" font "Arial Bold,13"

# Panel Kiri: Perbandingan MA vs Median vs Hampel pada dropout -5000
set title "Perbandingan Filter pada Dropout Impulsif -5000 (Potongan 240 s, f_s = 1 Hz)" font "Arial Bold,11"
set xlabel "Waktu relatif (detik)"
set ylabel "Respons sensor (unit berkas)"
set xrange [0:240]
set key bottom right
plot "results/gnuplot_data/06_calibration_dropout.dat" using 1:2 with lines ls 1 lw 1.2 title "Mentah (dropout -5000)", \
     "" using 1:3 with lines ls 5 lw 1.8 title "Moving Average (M = 9, melebar)", \
     "" using 1:4 with lines ls 2 lw 2.1 title "Median (k = 9)", \
     "" using 1:5 with lines ls 4 lw 2.0 dt (6,3) title "Hampel (k = 4, 3 sigma)"

# Panel Kanan: Peringkat Koefisien Silhouette Lintas-Batch 14 Bahan Kimia
set title "Peringkat Koefisien Silhouette Antar-Batch (Des 2021 vs Apr 2022)" font "Arial Bold,11"
set xlabel "Bahan kimia kalibrasi (diurutkan dari paling stabil ke drift terbesar)"
set ylabel "Koefisien Silhouette antar-batch"
set xrange [0.2:14.8]
set yrange [0:0.58]
set xtics noenhanced rotate by -38 left font "Arial,9"
set boxwidth 0.65 relative
set style fill solid 0.85 border lc rgb "#334155"
set bmargin 7.5
set key top left
plot "results/gnuplot_data/06_calibration_silhouette.dat" using 1:3:xtic(2) with boxes lc rgb "#2563EB" title "Silhouette antar-batch (413 berkas valid)", \
     0.15 with lines ls 7 title "Ambang kandidat acuan stabil (0.15)"

unset multiplot
set output
