# ============================================================================
# gnuplot/04_polymer_onset_xcorr.gp -- Dataset 5: Polymer Vapour Array (31.7 jam)
# ============================================================================
reset
load "gnuplot/common.gp"
set terminal pngcairo size 1280,860 enhanced font "Arial,11" rounded
set output "results/gnuplot_figures/04_polymer_onset_xcorr.png"

set multiplot layout 3,1 title "Dataset 5 (Polymer Vapour Array): Rekaman 31.67 Jam, Deteksi Onset SG, dan Korelasi Silang" font "Arial Bold,13"

# Panel 1: Rekaman penuh 31.67 jam (47 siklus)
set title "Rekaman Kontinu IDA1\\_Sensor1 (N = 3800, T_s = 30 s, 47 Siklus Paparan)" font "Arial Bold,11"
set xlabel "Waktu pengukuran (jam)"
set ylabel "Resistansi (kOhm)"
set xrange [0:31.7]
set key top left
plot "results/gnuplot_data/04_polymer_full.dat" using 1:2 with lines ls 2 lw 1.4 title "IDA1\\_Sensor1 (kOhm)"

# Panel 2: Zoom 6 jam pertama turunan SG vs beda pusat
set title "Deteksi Awal Paparan (Zoom 6 Jam Pertama): Turunan Beda Pusat vs Savitzky-Golay (w = 9, p = 2)" font "Arial Bold,11"
set xlabel "Waktu pengukuran (jam)"
set ylabel "dR/dt (Ohm/s)"
set xrange [0:6.0]
set key top left
plot "results/gnuplot_data/04_polymer_zoom6h.dat" using 1:3 with lines ls 1 lw 1.2 title "Turunan beda pusat (derau tinggi)", \
     "" using 1:4 with lines ls 3 lw 1.9 title "Turunan Savitzky-Golay (w = 9, p = 2, d = 1)"

# Panel 3: Korelasi silang ternormalisasi (NCC)
set title "Korelasi Silang Ternormalisasi (Matched Filter Templat 1 Siklus = 80 Sampel)" font "Arial Bold,11"
set xlabel "Waktu posisi lag (jam)"
set ylabel "Koefisien NCC"
set xrange [0:31.7]
set yrange [-1.05:1.05]
set key top right
plot "results/gnuplot_data/04_polymer_full.dat" using 1:5 with lines ls 4 lw 1.3 title "NCC matched filter", \
     0.562 with lines ls 7 title "Median NCC awal siklus (0.562)"

unset multiplot
set output
