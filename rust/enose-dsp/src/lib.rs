//! enose-dsp: pustaka DSP e-nose murni Rust.
//!
//! API identik dengan modul Python `enose_sps.dsp`:
//! * [`conv`]     — konvolusi, kernel, Savitzky–Golay, korelasi silang (Materi 1)
//! * [`spectral`] — DFT, FFT radix-2 + Bluestein, Goertzel, jendela, PSD, STFT (Materi 2)
//! * [`filters`]  — FIR jendela, Butterworth bilinear, lfilter, filtfilt, median, Hampel (Materi 3)
//! * [`features`] — koreksi baseline dan fitur respons e-nose
//! * [`pipeline`] — rantai lengkap Hampel → Butterworth filtfilt → baseline → fitur
//! * [`io`]       — baca/tulis CSV terpadu (`# dataset=...; fs=...`)

pub mod complex;
pub mod conv;
pub mod features;
pub mod filters;
pub mod io;
pub mod linalg;
pub mod pipeline;
pub mod spectral;

#[cfg(feature = "python")]
mod python;

/// Tipe hasil untuk seluruh fungsi pustaka.
pub type DspResult<T> = Result<T, String>;

pub use complex::C64;
