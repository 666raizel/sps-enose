# ============================================================================
# gnuplot/common.gp -- Pengaturan terminal, palet warna, grid, dan gaya garis
# Proyek Tugas Individu SPS E-Nose (8 Dataset)
# ============================================================================
set encoding utf8
set datafile separator whitespace
set datafile commentschars "#"
set datafile missing "NaN"

set terminal pngcairo size 1280,700 enhanced font "Arial,11" rounded
set border 31 lw 1.1 lc rgb "#64748B"
set tics nomirror out scale 0.6 font "Arial,10"

# Grid halus
set style line 100 lc rgb "#CBD5E1" lt 1 lw 0.8 dt (3,3)
set grid xtics ytics ls 100

# Palet warna konsisten
set style line 1 lc rgb "#94A3B8" lt 1 lw 1.3 pt 7 ps 0.6   # Abu-abu (mentah / referensi)
set style line 2 lc rgb "#1D4ED8" lt 1 lw 2.0 pt 7 ps 0.8   # Biru tua
set style line 3 lc rgb "#DC2626" lt 1 lw 2.0 pt 5 ps 0.8   # Merah
set style line 4 lc rgb "#16A34A" lt 1 lw 2.0 pt 9 ps 0.8   # Hijau
set style line 5 lc rgb "#D97706" lt 1 lw 2.0 pt 11 ps 0.8  # Oranye/amber
set style line 6 lc rgb "#7C3AED" lt 1 lw 1.8 pt 13 ps 0.8  # Ungu
set style line 7 lc rgb "#0F172A" lt 1 lw 1.3 dt (5,4)      # Garis acuan putus-putus

set key opaque box lc rgb "#CBD5E1" lw 0.8 font "Arial,9.5" spacing 1.15
