# ============================================================================
# gnuplot/05_staircase_thermal.gp -- Dataset 6: Staircase Thermal Modulation OB
# ============================================================================
reset
load "gnuplot/common.gp"
set output "results/gnuplot_figures/05_staircase_thermal.png"

set multiplot layout 1,2 title "Dataset 6 (Staircase Thermal OB): Profil Respons Terhadap 15 Tegangan Pemanas dan Turunan SG dR/dV" font "Arial Bold,13"

# Panel Kiri: Respons terhadap sumbu tegangan V (bukan waktu!)
set title "Profil Respons 6 Sensor MOS pada Sapuan Tegangan Pemanas (Sampel #1)" font "Arial Bold,11"
set xlabel "Tegangan pemanas V_H (V, langkah Delta-V = 0.2 V — bukan sumbu waktu)"
set ylabel "Respons sensor R(V_H)"
set xrange [2.5:5.5]
set xtics 2.6, 0.4, 5.4
set key top left
plot "results/gnuplot_data/05_staircase_thermal.dat" using 1:2 with linespoints ls 2 title "S01", \
     "" using 1:3 with linespoints ls 3 title "S02", \
     "" using 1:4 with linespoints ls 4 title "S03", \
     "" using 1:5 with linespoints ls 5 title "S04", \
     "" using 1:6 with linespoints ls 6 title "S05", \
     "" using 1:7 with linespoints ls 1 lw 1.8 title "S06"

# Panel Kanan: Turunan SG dR/dV terhadap tegangan
set title "Profil Turunan Savitzky-Golay dR/dV (w = 5, p = 2, Delta-V = 0.2 V)" font "Arial Bold,11"
set xlabel "Tegangan pemanas V_H (V)"
set ylabel "Turunan sensitivitas termal dR/dV (unit/V)"
set xrange [2.5:5.5]
set xtics 2.6, 0.4, 5.4
set key top left
plot "results/gnuplot_data/05_staircase_thermal.dat" using 1:8 with linespoints ls 2 title "dS01/dV", \
     "" using 1:9 with linespoints ls 3 title "dS02/dV", \
     "" using 1:10 with linespoints ls 4 title "dS03/dV", \
     "" using 1:11 with linespoints ls 5 title "dS04/dV", \
     "" using 1:12 with linespoints ls 6 title "dS05/dV", \
     "" using 1:13 with linespoints ls 1 lw 1.8 title "dS06/dV"

unset multiplot
set output
