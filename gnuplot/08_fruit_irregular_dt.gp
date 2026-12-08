# ============================================================================
# gnuplot/08_fruit_irregular_dt.gp -- Dataset 8: Fruit/Vegetable Irregular Sampling
# ============================================================================
reset
load "gnuplot/common.gp"
set output "results/gnuplot_figures/08_fruit_irregular_dt.png"

set multiplot layout 1,2 title "Dataset 8 (Fruit dan Vegetable Quality): Bukti Pencuplikan Tak Seragam (Larangan FFT Global)" font "Arial Bold,13"

# Panel Kiri: Sebaran Delta-t Apple MQ135 dalam skala logaritmik
set title "Selisih Timestamp Berurutan Delta-t pada Apple MQ135 (N = 1229 pasangan)" font "Arial Bold,11"
set xlabel "Indeks pasangan pembacaan berurutan"
set ylabel "Selisih waktu Delta-t (detik, skala log)"
set xrange [0:1240]
set yrange [20:400000]
set logscale y 10
set format y "10^{%T}"
set key top right
plot "results/gnuplot_data/08_fruit_apple_dt.dat" using 1:2 with points ls 2 pt 7 ps 0.55 title "Delta-t terukur (min 33 s, maks 70.73 jam)", \
     68.0 with lines ls 3 lw 2.0 title "Median dalam-sesi (68 s)", \
     3600.0 with lines ls 7 title "Batas jeda antar-sesi (3600 s = 1 jam)"

# Panel Kanan: Median vs Maksimum Delta-t per objek lintas 10 komoditas
set title "Median vs Maksimum Delta-t Dalam-Objek Lintas 10 Komoditas (MQ135)" font "Arial Bold,11"
set xlabel "Komoditas buah / sayur"
set ylabel "Selisih waktu Delta-t dalam objek (detik, skala log)"
set xrange [0.2:10.8]
set yrange [20:2000000]
set xtics noenhanced rotate by -32 left font "Arial,9.5"
set boxwidth 0.34 absolute
set style fill solid 0.85 border lc rgb "#334155"
set bmargin 6.5
set key top right
plot "results/gnuplot_data/08_fruit_mq135_commodities.dat" using ($1-0.18):3:xtic(2) with boxes lc rgb "#16A34A" title "Median Delta-t per objek", \
     "" using ($1+0.18):4 with boxes lc rgb "#DC2626" title "Maksimum Delta-t per objek"

unset logscale y
unset multiplot
set output
