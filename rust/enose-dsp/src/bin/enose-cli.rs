//! enose-cli — antarmuka baris perintah untuk pustaka enose-dsp.
//!
//! Perintah:
//!   enose-cli info <file.csv>
//!   enose-cli features <file.csv> [opsi pipeline] [--out fitur.csv]
//!   enose-cli filter <file.csv> --out hasil.csv [opsi pipeline]
//!   enose-cli bench [--n 4096] [--ndft 512] [--reps 50] [--out bench.csv]
//!
//! Opsi pipeline: --hampel K --nsigma S --cutoff HZ --order O --nbase N --mode M
use enose_dsp::features::FEATURE_NAMES;
use enose_dsp::filters::{butter, filtfilt, hampel, lfilter, median_filter};
use enose_dsp::io::{read_unified_csv, write_unified_csv, Recording};
use enose_dsp::pipeline::{process_channel, PipelineConfig};
use enose_dsp::spectral::{dft, fft};
use enose_dsp::{conv, conv::moving_average_kernel};
use std::collections::HashMap;
use std::hint::black_box;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

fn usage() -> &'static str {
    "enose-cli <info|features|filter|bench> [args]\n\
     \x20 info <file.csv>\n\
     \x20 features <file.csv> [--hampel K] [--nsigma S] [--cutoff HZ] [--order O] [--nbase N] [--mode M] [--out F]\n\
     \x20 filter <file.csv> --out F [opsi pipeline]\n\
     \x20 bench [--n 4096] [--ndft 512] [--reps 50] [--out F]"
}

fn parse_opts(args: &[String]) -> Result<(Vec<String>, HashMap<String, String>), String> {
    let mut pos = Vec::new();
    let mut opts = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        if let Some(k) = args[i].strip_prefix("--") {
            let v = args.get(i + 1).ok_or(format!("opsi --{k} butuh nilai"))?;
            opts.insert(k.to_string(), v.clone());
            i += 2;
        } else {
            pos.push(args[i].clone());
            i += 1;
        }
    }
    Ok((pos, opts))
}

fn opt<T: std::str::FromStr>(o: &HashMap<String, String>, k: &str, d: T) -> Result<T, String> {
    match o.get(k) {
        Some(v) => v.parse::<T>().map_err(|_| format!("nilai --{k} tidak valid: {v}")),
        None => Ok(d),
    }
}

fn cfg_from(o: &HashMap<String, String>) -> Result<PipelineConfig, String> {
    let d = PipelineConfig::default();
    Ok(PipelineConfig {
        hampel_k: opt(o, "hampel", d.hampel_k)?,
        nsigma: opt(o, "nsigma", d.nsigma)?,
        cutoff: opt(o, "cutoff", d.cutoff)?,
        order: opt(o, "order", d.order)?,
        n_base: opt(o, "nbase", d.n_base)?,
        baseline_mode: o.get("mode").cloned().unwrap_or(d.baseline_mode),
    })
}

fn cmd_info(pos: &[String]) -> Result<(), String> {
    let path = pos.first().ok_or("info: butuh path file")?;
    let r = read_unified_csv(Path::new(path))?;
    println!("file     : {path}");
    for (k, v) in &r.meta {
        println!("{k:<9}: {v}");
    }
    println!("fs (Hz)  : {}", r.fs());
    println!("sampel   : {}", r.time.len());
    println!("kanal    : {} -> {}", r.data.len(), r.columns[1..].join(", "));
    Ok(())
}

fn cmd_features(pos: &[String], o: &HashMap<String, String>) -> Result<(), String> {
    let path = pos.first().ok_or("features: butuh path file")?;
    let r = read_unified_csv(Path::new(path))?;
    let cfg = cfg_from(o)?;
    let fs = r.fs();
    let mut out = format!("channel,{}\n", FEATURE_NAMES.join(","));
    for (c, ch) in r.data.iter().enumerate() {
        let (_, f) = process_channel(ch, fs, &cfg)?;
        let vals: Vec<String> = f.iter().map(|v| format!("{v:.10e}")).collect();
        out.push_str(&format!("{},{}\n", r.columns[c + 1], vals.join(",")));
    }
    match o.get("out") {
        Some(p) => std::fs::write(p, out).map_err(|e| e.to_string())?,
        None => print!("{out}"),
    }
    Ok(())
}

fn cmd_filter(pos: &[String], o: &HashMap<String, String>) -> Result<(), String> {
    let path = pos.first().ok_or("filter: butuh path file")?;
    let outp = o.get("out").ok_or("filter: butuh --out")?;
    let r = read_unified_csv(Path::new(path))?;
    let cfg = cfg_from(o)?;
    let fs = r.fs();
    let mut res = Recording { meta: r.meta.clone(), columns: r.columns.clone(), time: r.time.clone(), data: vec![] };
    res.meta.push(("processed".into(), format!("hampel{}-butter{}@{}Hz-{}", cfg.hampel_k, cfg.order, cfg.cutoff, cfg.baseline_mode)));
    for ch in &r.data {
        let (y, _) = process_channel(ch, fs, &cfg)?;
        res.data.push(y);
    }
    write_unified_csv(Path::new(outp), &res)?;
    println!("ditulis: {outp}");
    Ok(())
}

/// Waktu rata-rata (mikrodetik) dari `reps` eksekusi.
fn time_us<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    f(); // pemanasan
    let t0 = Instant::now();
    for _ in 0..reps {
        f();
    }
    t0.elapsed().as_secs_f64() * 1e6 / reps as f64
}

fn test_signal(n: usize) -> Vec<f64> {
    // sinyal deterministik: respons orde-1 + sinus + derau LCG + spike
    let mut s: u64 = 12345;
    (0..n)
        .map(|i| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
            let t = i as f64;
            let mut v = 1.0 - (-t / 300.0).exp() + 0.1 * (0.05 * t).sin() + 0.05 * u;
            if i % 397 == 0 {
                v += 2.0;
            }
            v
        })
        .collect()
}

fn cmd_bench(o: &HashMap<String, String>) -> Result<(), String> {
    let n: usize = opt(o, "n", 4096)?;
    let ndft: usize = opt(o, "ndft", 512)?;
    let reps: usize = opt(o, "reps", 50)?;
    let x = test_signal(n);
    let xd = test_signal(ndft);
    let h = moving_average_kernel(101)?;
    let (b, a) = butter(4, &[0.05], 1.0, "lowpass")?;
    let mut rows: Vec<(String, usize, f64)> = Vec::new();
    rows.push(("convolve_M101".into(), n, time_us(reps, || { black_box(conv::convolve(black_box(&x), &h, "same").unwrap()); })));
    rows.push(("fft_radix2".into(), n, time_us(reps, || { black_box(fft(black_box(&x), Some(n)).unwrap()); })));
    rows.push(("dft_direct".into(), ndft, time_us(reps.min(20).max(1), || { black_box(dft(black_box(&xd))); })));
    rows.push(("lfilter_butter4".into(), n, time_us(reps, || { black_box(lfilter(&b, &a, black_box(&x), None).unwrap()); })));
    rows.push(("filtfilt_butter4".into(), n, time_us(reps, || { black_box(filtfilt(&b, &a, black_box(&x), None).unwrap()); })));
    rows.push(("median_k9".into(), n, time_us(reps, || { black_box(median_filter(black_box(&x), 9).unwrap()); })));
    rows.push(("hampel_k9".into(), n, time_us(reps, || { black_box(hampel(black_box(&x), 9, 3.0).unwrap()); })));
    let mut out = String::from("op,n,rust_native_us\n");
    for (op, nn, t) in &rows {
        out.push_str(&format!("{op},{nn},{t:.3}\n"));
    }
    match o.get("out") {
        Some(p) => std::fs::write(p, &out).map_err(|e| e.to_string())?,
        None => print!("{out}"),
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("{}", usage());
        return ExitCode::from(2);
    }
    let res = parse_opts(&args[1..]).and_then(|(pos, o)| match args[0].as_str() {
        "info" => cmd_info(&pos),
        "features" => cmd_features(&pos, &o),
        "filter" => cmd_filter(&pos, &o),
        "bench" => cmd_bench(&o),
        "-h" | "--help" | "help" => {
            println!("{}", usage());
            Ok(())
        }
        c => Err(format!("perintah tidak dikenal: {c}\n{}", usage())),
    });
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
