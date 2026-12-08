"""Ekspor berkas CSV terpadu ke sample_data/ untuk seluruh 8 dataset.

Setiap berkas mengikuti format header:
    # dataset=<ds>; name=<name>; label=<label>; fs=<fs>; axis=<axis>
    <time_col>,<ch1>,<ch2>,...

Menghasilkan ~110 rekaman representatif lintas 8 dataset (serupa dengan Modul Bab 1.5)
beserta sample_data/manifest.csv, lalu memverifikasi pembacaan lewat Rust enose-cli.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from enose_sps import backend, loaders  # noqa: E402


def main():
    out_dir = ROOT / "sample_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Bersihkan csv lama agar hasil selalu bersih dan deterministik
    for old in out_dir.glob("*.csv"):
        old.unlink()

    selected = []

    # 1. Beef: semua 12 potongan
    beef = loaders.load_beef()
    selected.extend((r, "time_s") for r in beef)

    # 2. Pork: 3 ulangan per kelas (7 x 3 = 21 rekaman)
    pork = loaders.load_pork()
    by_cls = {}
    for r in pork:
        by_cls.setdefault(r.label, []).append(r)
    for cls in sorted(by_cls):
        for r in by_cls[cls][:3]:
            selected.append((r, "time_s"))

    # 3. NH3/H2: 14 campuran representatif (termasuk (180,2), murni NH3, murni H2, campuran)
    nh3 = loaders.load_nh3h2()
    pick_nh3 = [r for r in nh3 if (r.meta["gas_a"] == 180 and r.meta["gas_b"] == 2)
                or r.meta["mix_id"] in (1, 5, 8, 12, 16, 18, 20, 24, 28, 30, 32, 34, 35)]
    seen = set()
    for r in pick_nh3:
        if r.name not in seen:
            seen.add(r.name)
            selected.append((r, "sample_idx"))

    # 4. Explosives: 14 sampel seimbang (7 Explosives + 7 No_explosives)
    exp = loaders.load_explosives()
    c_e = [r for r in exp if r.label == "Explosives"][:7]
    c_n = [r for r in exp if r.label == "No_explosives"][:7]
    selected.extend((r, "time_s") for r in (c_e + c_n))

    # 5. Polymer: 1 rekaman penuh 3800 x 56
    poly = loaders.load_polymer()
    selected.extend((r, "time_s") for r in poly)

    # 6. Staircase OB: 1 contoh per bau (11 bau)
    ob = loaders.load_staircase()
    seen_ob = set()
    for r in ob:
        if r.label not in seen_ob:
            seen_ob.add(r.label)
            selected.append((r, "heater_V"))

    # 7. Calibration: 14 bahan kimia x 2 batch (valid) + 2 sampel saturasi invalid = 30 rekaman
    cal = loaders.load_calibration()
    seen_cb = set()
    invalid_picked = 0
    for r in cal:
        key = (r.meta["batch"], r.label)
        if not r.meta["invalid"] and key not in seen_cb and r.meta["conc_ppm"] == 50:
            seen_cb.add(key)
            selected.append((r, "time_s"))
        elif r.meta["invalid"] and invalid_picked < 2:
            invalid_picked += 1
            selected.append((r, "time_s"))

    # 8. Fruit/Vegetable: 1 objek per komoditas (10 komoditas)
    fruit = loaders.load_fruit()
    seen_fr = set()
    for r in fruit:
        comm = r.meta["commodity"]
        if comm not in seen_fr:
            seen_fr.add(comm)
            selected.append((r, "time_s"))

    manifest = []
    for rec, tcol in selected:
        fname = f"{rec.dataset}__{rec.name}.csv"
        fpath = loaders.write_unified_csv(out_dir / fname, rec, time_col=tcol)
        manifest.append({
            "file": fname,
            "dataset": rec.dataset,
            "name": rec.name,
            "label": rec.label,
            "n_samples": rec.data.shape[0],
            "n_channels": rec.data.shape[1],
            "fs": rec.fs,
            "axis": rec.meta.get("axis", tcol),
        })

    mdf = pd.DataFrame(manifest)
    mdf.to_csv(out_dir / "manifest.csv", index=False)
    print(f"Diekspor {len(manifest)} CSV terpadu ke {out_dir}")
    print(mdf.groupby("dataset")["file"].count().to_string())

    # Smoke test Rust CLI membaca salah satu berkas hasil ekspor
    if backend.HAS_RUST_CLI and manifest:
        sample_file = out_dir / manifest[0]["file"]
        out = backend.run_cli(["info", str(sample_file)])
        print("\nVerifikasi Rust enose-cli info:")
        print(out.strip())


if __name__ == "__main__":
    main()
