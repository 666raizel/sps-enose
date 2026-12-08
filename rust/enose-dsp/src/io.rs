//! Baca/tulis CSV terpadu:
//! ```text
//! # dataset=pork; name=S000_10; label=S000; fs=0.5
//! time_s,MQ2,MQ4,...
//! 0,197,257,...
//! ```
use crate::DspResult;
use std::fs;
use std::io::Write;
use std::path::Path;

#[derive(Clone, Debug, Default)]
pub struct Recording {
    pub meta: Vec<(String, String)>,
    pub columns: Vec<String>,
    pub time: Vec<f64>,
    /// data[c][n] — per kanal
    pub data: Vec<Vec<f64>>,
}

impl Recording {
    pub fn get_meta(&self, key: &str) -> Option<&str> {
        self.meta.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }
    pub fn fs(&self) -> f64 {
        if let Some(v) = self.get_meta("fs").and_then(|s| s.parse::<f64>().ok()) {
            return v;
        }
        if self.time.len() > 1 {
            let dt = (self.time[self.time.len() - 1] - self.time[0]) / (self.time.len() - 1) as f64;
            if dt > 0.0 {
                return 1.0 / dt;
            }
        }
        1.0
    }
}

fn parse_num(s: &str) -> f64 {
    let t = s.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("nan") {
        f64::NAN
    } else {
        t.parse::<f64>().unwrap_or(f64::NAN)
    }
}

pub fn parse_unified_csv(text: &str) -> DspResult<Recording> {
    let mut rec = Recording::default();
    let mut header_seen = false;
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('#') {
            for kv in rest.split(';') {
                if let Some((k, v)) = kv.split_once('=') {
                    rec.meta.push((k.trim().to_string(), v.trim().to_string()));
                }
            }
            continue;
        }
        if !header_seen {
            rec.columns = line.split(',').map(|s| s.trim().to_string()).collect();
            if rec.columns.len() < 2 {
                return Err("CSV terpadu: butuh kolom waktu + >= 1 kanal".into());
            }
            rec.data = vec![Vec::new(); rec.columns.len() - 1];
            header_seen = true;
            continue;
        }
        let vals: Vec<f64> = line.split(',').map(parse_num).collect();
        if vals.len() != rec.columns.len() {
            return Err(format!("CSV terpadu: jumlah kolom tidak cocok pada baris '{line}'"));
        }
        rec.time.push(vals[0]);
        for (c, v) in vals.into_iter().skip(1).enumerate() {
            rec.data[c].push(v);
        }
    }
    if !header_seen {
        return Err("CSV terpadu: header tidak ditemukan".into());
    }
    Ok(rec)
}

pub fn read_unified_csv(path: &Path) -> DspResult<Recording> {
    let text = fs::read_to_string(path).map_err(|e| format!("gagal membaca {}: {e}", path.display()))?;
    parse_unified_csv(&text)
}

pub fn write_unified_csv(path: &Path, rec: &Recording) -> DspResult<()> {
    let mut f = fs::File::create(path).map_err(|e| format!("gagal menulis {}: {e}", path.display()))?;
    let meta: Vec<String> = rec.meta.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let mut out = String::new();
    out.push_str(&format!("# {}\n", meta.join("; ")));
    out.push_str(&rec.columns.join(","));
    out.push('\n');
    for i in 0..rec.time.len() {
        out.push_str(&format!("{}", rec.time[i]));
        for ch in &rec.data {
            out.push_str(&format!(",{}", ch[i]));
        }
        out.push('\n');
    }
    f.write_all(out.as_bytes()).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parse_basic() {
        let t = "# dataset=pork; name=S000_10; label=S000; fs=0.5\ntime_s,MQ2,MQ4\n0,197,257\n2,198,258\n";
        let r = parse_unified_csv(t).unwrap();
        assert_eq!(r.get_meta("dataset"), Some("pork"));
        assert_eq!(r.fs(), 0.5);
        assert_eq!(r.data[1], vec![257.0, 258.0]);
    }
}
