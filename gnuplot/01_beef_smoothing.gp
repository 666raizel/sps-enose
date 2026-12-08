# ============================================================================
# gnuplot/01_beef_smoothing.gp -- Dataset 1: Beef cuts (Tenderloin MQ135)
# ============================================================================
reset
load "gnuplot/common.gp"
set output "results/gnuplot_figures/01_beef_smoothing.png"

set multiplot layout 1,2 title "Dataset 1 (Beef Cuts): Penghalusan MQ135 Tenderloin dan Respons Frekuensi Kernel" font "Arial Bold,13"

# Panel Kiri: Domain Waktu
set title "Penghalusan Sinyal MQ135 (4.Tenderloin, N = 2220, T_s = 60 s)" font "Arial Bold,11"
set xlabel "Waktu pembusukan (menit)"
set ylabel "Respons MQ135 (unit berkas)"
set xrange [0:2220]
set key top right
plot "results/gnuplot_data/01_beef_signal.dat" using 1:2 with lines ls 1 title "Mentah MQ135", \
     "" using 1:3 with lines ls 2 title "Moving Average (M = 15)", \
     "" using 1:4 with lines ls 3 title "Moving Average (M = 61)", \
     "" using 1:5 with lines ls 4 dt (6,3) title "Gaussian (sigma = 10)"

# Panel Kanan: Spektrum Magnitudo Kernel |H(f)|
set title "Spektrum Magnitudo Kernel Penghalus |H(f)| (Nyquist = 0.5 cycles/min)" font "Arial Bold,11"
set xlabel "Frekuensi (cycles/min)"
set ylabel "Magnitudo |H(f)| (dB)"
set xrange [0:0.25]
set yrange [-80:3]
set key top right
plot "results/gnuplot_data/01_beef_kernel_spectrum.dat" using 1:2 with lines ls 2 title "MA (M = 15, sidelobe sinc)", \
     "" using 1:3 with lines ls 3 title "MA (M = 61, sidelobe rapat)", \
     "" using 1:4 with lines ls 4 lw 2.3 title "Gaussian (sigma = 10, monoton)", \
     -3.0 with lines ls 7 title "Batas -3 dB"

unset multiplot
set output
