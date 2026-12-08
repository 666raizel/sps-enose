# ============================================================================
# gnuplot/03_explosives_phase_comp.gp -- Dataset 4: Mixed Explosives (Fasa & Kompensasi)
# ============================================================================
reset
load "gnuplot/common.gp"
set output "results/gnuplot_figures/03_explosives_phase_comp.png"

set multiplot layout 1,2 title "Dataset 4 (Mixed Explosives): Pergeseran Fasa Filter dan Kompensasi Dinamik Orde Satu" font "Arial Bold,13"

# Panel Kiri: Transien MOX4 (lfilter vs filtfilt vs kompensasi dinamik)
set title "Transien Kanal MOX4 (f_s = 1 Hz, Butterworth Orde 4, f_c = 0.03 Hz)" font "Arial Bold,11"
set xlabel "Waktu (detik)"
set ylabel "Respons Delta-MOX4 (terkoreksi baseline)"
set xrange [0:300]
set key top right
plot "results/gnuplot_data/03_explosives_mox4.dat" using 1:2 with lines ls 1 lw 1.3 title "Mentah Delta-MOX4", \
     "" using 1:5 with lines ls 5 lw 1.4 dt (4,3) title "Kompensasi Dinamik (tau = 6 s)", \
     "" using 1:3 with lines ls 3 lw 2.1 title "Kausal lfilter (puncak bergeser)", \
     "" using 1:4 with lines ls 2 lw 2.2 title "Fasa-nol filtfilt (puncak terjaga)"

# Panel Kanan: Kurva keputusan dini dengan errorbar
set title "Kurva Keputusan Dini k-NN 5-Lipat (420 Sampel)" font "Arial Bold,11"
set xlabel "Jendela pengamatan awal T (detik)"
set ylabel "Akurasi Klasifikasi CV 5-Lipat (%)"
set xrange [15:315]
set yrange [44:65]
set key bottom right
plot "results/gnuplot_data/03_explosives_early.dat" using 1:2:3 with yerrorlines ls 2 title "Tanpa kompensasi dinamik", \
     "" using 1:4:5 with yerrorlines ls 3 title "Kompensasi orde-1 (y + tau dy/dt, tau = 6 s)"

unset multiplot
set output
