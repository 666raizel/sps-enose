# ============================================================================
# gnuplot/07_nh3h2_regression.gp -- Dataset 3: NH3/H2 Gas Mixture
# ============================================================================
reset
load "gnuplot/common.gp"
set output "results/gnuplot_figures/07_nh3h2_regression.png"

set multiplot layout 1,2 title "Dataset 3 (NH3/H2 Mixture): Profil Sumbu Indeks Tersimpan dan Regresi Ridge Leave-One-Out" font "Arial Bold,13"

# Panel Kiri: Kurva kanal pada sumbu indeks baris tersimpan (tanpa satuan waktu direka)
set title "Respons 6 Kanal pada Campuran #16 (NH3 = 180, H2 = 2 Dipertahankan Utuh)" font "Arial Bold,11"
set xlabel "Indeks baris tersimpan n (0..1500, tanpa T_s / tanpa satuan waktu)"
set ylabel "Respons kanal ternormalisasi (unit berkas)"
set xrange [0:1500]
set key top right
plot "results/gnuplot_data/07_nh3h2_curves.dat" using 1:2 with lines ls 2 title "S01", \
     "" using 1:3 with lines ls 3 title "S02", \
     "" using 1:4 with lines ls 4 title "S03", \
     "" using 1:5 with lines ls 5 title "S04", \
     "" using 1:6 with lines ls 6 title "S05", \
     "" using 1:7 with lines ls 1 lw 1.7 title "S06"

# Panel Kanan: Regresi LOO 35 campuran NH3 & H2
set title "Regresi Ridge Leave-One-Out pada 35 Campuran (alpha = 0.5)" font "Arial Bold,11"
set xlabel "Konsentrasi tercatat (unit sumber)"
set ylabel "Konsentrasi prediksi LOO (unit sumber)"
set xrange [-10:365]
set yrange [-10:365]
set key top left
plot x with lines ls 7 title "Garis ideal y = x", \
     "results/gnuplot_data/07_nh3h2_regression.dat" using 2:3 with points ls 2 pt 7 ps 1.1 title "Gas A / NH3 (R^2 = 0.9864, RMSE = 11.68)", \
     "" using 4:5 with points ls 3 pt 9 ps 1.2 title "Gas B / H2 (R^2 = 0.9981, RMSE = 4.42)"

unset multiplot
set output
