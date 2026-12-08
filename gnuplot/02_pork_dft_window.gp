# ============================================================================
# gnuplot/02_pork_dft_window.gp -- Dataset 2: Pork adulteration (Kuantisasi & Jendela DFT)
# ============================================================================
reset
load "gnuplot/common.gp"
set output "results/gnuplot_figures/02_pork_dft_window.png"

set multiplot layout 1,2 title "Dataset 2 (Pork Adulteration): Kuantisasi Kasar ADC (N = 60) dan Efek Jendela / Zero-Padding" font "Arial Bold,13"

# Panel Kiri: Tangga kuantisasi ADC
set title "Tangga Kuantisasi Kasar Kanal MQ2 (S000\\_1, N = 60, T_s = 2 s)" font "Arial Bold,11"
set xlabel "Waktu pengukuran (detik)"
set ylabel "Keluaran ADC MQ2 (count)"
set xrange [0:120]
set key top right
plot "results/gnuplot_data/02_pork_signal.dat" using 1:2 with steps ls 2 lw 1.8 title "Mentah ADC (langkah 1 count)", \
     "" using 1:3 with lines ls 3 lw 2.1 title "Savitzky-Golay (w = 11, p = 2)"

# Panel Kanan: Zero-padding (interpolasi DTFT) & Kebocoran Rect vs Hann
set title "Interpolasi Zero-Padding (N_{fft}=512) dan Kebocoran Spektral Rect vs Hann" font "Arial Bold,11"
set xlabel "Frekuensi f (Hz, f_s = 0.5 Hz)"
set ylabel "Amplitudo Satu Sisi |X(f)| (dB)"
set xrange [0:0.25]
set yrange [-75:5]
set key top right
plot "results/gnuplot_data/02_pork_zeropad_window.dat" using 1:4 with lines ls 3 lw 1.7 title "Zero-pad N_{fft}=512 (Rect)", \
     "" using 1:5 with lines ls 2 lw 2.1 title "Zero-pad N_{fft}=512 (Hann)", \
     "results/gnuplot_data/02_pork_dft60.dat" using 1:3 with points ls 5 pt 7 ps 1.0 title "Bin DFT Fisik N=60 (Rect)"

unset multiplot
set output
