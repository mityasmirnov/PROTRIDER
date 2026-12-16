"""Device / precision check for PROTRIDER: expected values, z and calls of each setting against a reference (the first setting).
  python scripts/benchmark_device.py [INPUT_TSV] [--index-col protein_ID] [--devices cpu:float64,cpu:float32,mps:float32] [--seed 1] [--epochs 100]
Default input = the bundled sample_data. INPUT_TSV: rows = proteins, first column = index_col, columns = samples. Each setting runs the full OHT pipeline once.
Genome-wide call = BY padj < 0.1. Prints one table. The mps settings are the Apple-silicon test (MPS has no float64)."""
import argparse, tempfile, time
from pathlib import Path
import numpy as np
from protrider import ProtriderConfig, run

here = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("input", nargs="?", default=str(here / "sample_data/protrider_sample_dataset.tsv"))
ap.add_argument("--index-col", default="protein_ID")
ap.add_argument("--devices", default="cpu:float64,cpu:float32,mps:float32")
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--epochs", type=int, default=100)
a = ap.parse_args(); ref = None
print(f"reference = {a.devices.split(',')[0]}; |d expected| in log2 units", flush=True)
print(f"{'setting':15s}{'device':8s}{'q':>4s}{'seconds':>9s}{'med|dE|':>9s}{'max|dE|':>9s}{'max|dz|':>9s}{'call Jacc':>11s}{'calls':>7s}", flush=True)
for spec in a.devices.split(","):
    dev, dt = spec.split(":")
    try:
        with tempfile.TemporaryDirectory() as d:
            cfg = ProtriderConfig(out_dir=d, input_intensities=a.input, index_col=a.index_col, max_allowed_NAs_per_protein=0.3, find_q_method="OHT",
                                  autoencoder_training=True, n_epochs=a.epochs, lr=1e-4, seed=a.seed, device=dev, dtype=dt, pval_dist="gaussian",
                                  pval_adj="by", common_degrees_freedom=False, verbose=False,
                                  export_latent_space=False, export_patient_similarity=False, export_cooutlier_patient_similarity=False)
            t = time.time(); res, info, *_ = run(cfg); sec = time.time() - t
    except Exception as e:  # keep going: a failing setting is itself the result
        print(f"{spec:15s}FAILED: {type(e).__name__}: {str(e).splitlines()[0][:160]}", flush=True); continue
    Z = res.df_Z.to_numpy(float); P = res.df_pvals_adj.to_numpy(float); E = res.df_out.to_numpy(float)  # expected log intensity
    call = P < 0.1; q = int(np.asarray(info.q))
    if ref is None:
        ref = (Z, call, E); r = (spec, str(cfg.device_torch), q, sec, 0.0, 0.0, 0.0, 1.0, int(call.sum()))
    else:
        ok = np.isfinite(Z) & np.isfinite(ref[0]); oe = np.isfinite(E) & np.isfinite(ref[2])
        de = np.abs(E[oe] - ref[2][oe]) / np.log(2); dz = np.abs(Z[ok] - ref[0][ok])
        r = (spec, str(cfg.device_torch), q, sec, float(np.median(de)), float(de.max()), float(dz.max()),
             float((call & ref[1]).sum() / max((call | ref[1]).sum(), 1)), int(call.sum()))
    print(f"{r[0]:15s}{r[1]:8s}{r[2]:4d}{r[3]:9.1f}{r[4]:9.4f}{r[5]:9.4f}{r[6]:9.3f}{r[7]:11.3f}{r[8]:7d}", flush=True)
