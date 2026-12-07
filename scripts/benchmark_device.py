"""Device / precision benchmark for PROTRIDER: fit time, max |dz| and call overlap against the float64 CPU reference.
  python scripts/benchmark_device.py INPUT_TSV [--devices cpu:float64,cpu:float32,auto:float32] [--seed 1] [--epochs 100]
INPUT_TSV = intensity matrix (rows = proteins, first column geneID, columns = samples). Each setting runs the full OHT pipeline once; reference = the first setting (put cpu:float64 first).
Calls = |z| >= 2 and padj < 0.1. Prints a table; MPS settings are UNVERIFIED until run on an Apple-silicon Mac (this script is the test)."""
import argparse, tempfile, time
from pathlib import Path
import numpy as np
from protrider import ProtriderConfig, run

ap = argparse.ArgumentParser(); ap.add_argument("input"); ap.add_argument("--devices", default="cpu:float64,cpu:float32"); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--epochs", type=int, default=100)
a = ap.parse_args(); ref = None; rows = []
for spec in a.devices.split(","):
    dev, dt = spec.split(":")
    with tempfile.TemporaryDirectory() as d:
        cfg = ProtriderConfig(out_dir=d, input_intensities=a.input, index_col="geneID", max_allowed_NAs_per_protein=0.3, find_q_method="OHT", autoencoder_training=True, n_epochs=a.epochs, lr=1e-4,
                              seed=a.seed, device=dev, dtype=dt, pval_dist="gaussian", pval_adj="by", common_degrees_freedom=False, verbose=False)
        t = time.time(); res, info, *_ = run(cfg); sec = time.time() - t
        Z = res.df_Z.to_numpy(float); P = res.df_pvals_adj.to_numpy(float); call = (np.abs(Z) >= 2) & (P < 0.1)
        if ref is None: ref = (Z, call); rows.append((spec, str(cfg.device_torch), sec, 0.0, 1.0, int(call.sum())))
        else:
            ok = np.isfinite(Z) & np.isfinite(ref[0]); rows.append((spec, str(cfg.device_torch), sec, float(np.max(np.abs(Z[ok] - ref[0][ok]))), float((call & ref[1]).sum() / max((call | ref[1]).sum(), 1)), int(call.sum())))
print(f"{'setting':18s}{'device':8s}{'seconds':>9s}{'max|dz|':>10s}{'call Jaccard':>14s}{'calls':>8s}")
for r in rows: print(f"{r[0]:18s}{r[1]:8s}{r[2]:9.1f}{r[3]:10.3f}{r[4]:14.3f}{r[5]:8d}")
