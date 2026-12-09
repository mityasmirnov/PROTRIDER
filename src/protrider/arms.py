"""Fit arms for unsupervised diagnosis (prereg PROTRIDER_UNSUPERVISED_ARMS_PREREG_2026-12-09 in cowrd).

A0   plain run (OHT q).
A1   leave-cluster-out cross-fit: clusters of samples with similar A0 outlier profiles are held out together, so a
     shared defect is never learned as normal; the null is fitted on the pooled out-of-fold residuals.
A1r  the same with random folds (control: held-out scoring without clustering).
A2   iterative trimming: cells with |z| > trim are masked for the next fit (2 rounds); the last model scores all cells.
A3h / A3q  fixed q = 0.5 / 0.25 x the A0 OHT q.

fit_arm(config, arm) returns {"A0": (z, p, padj, q), arm: (z, p, padj, q)} (samples x proteins DataFrames): every arm carries
the A0 fit it started from, so comparisons are paired on the same data and seed. arm "A0" is run(config) unchanged.
"""
import dataclasses
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from .pipeline import run
from .stats import adjust_pvals, fit_residuals, get_pvals

ARMS = ("A0", "A1", "A1r", "A2", "A3h", "A3q")


def _write(x: pd.DataFrame, path: Path) -> str:
    """proteins x samples TSV, NaN = missing (the pipeline's input layout)."""
    x = x.copy(); x.index.name = "geneID"; x.to_csv(path, sep="\t"); return str(path)


_LEAN = dict(export_latent_space=False, export_patient_similarity=False, export_cooutlier_patient_similarity=False)  # inner fits: no UMAP / similarity extras


def _cfg(config, d: Path, **kw):
    return dataclasses.replace(config, out_dir=str(d), **{**_LEAN, **kw})


def _score(config, X: pd.DataFrame, q: int, d: Path, train_on=None, mask=None):
    """Train with fixed q on the columns `train_on` (cells in `mask` set missing), then return the residuals of ALL samples."""
    d.mkdir(parents=True, exist_ok=True); ck = d / "model.pt"
    Xt = X if train_on is None else X[train_on]
    if mask is not None: Xt = Xt.where(~mask.reindex(index=Xt.index, columns=Xt.columns, fill_value=False))
    run(_cfg(config, d / "train", input_intensities=_write(Xt, d / "train.tsv"), find_q_method=str(q), max_allowed_NAs_per_protein=1.0,
             checkpoint_path=str(ck), autoencoder_training=True))
    res, *_ = run(_cfg(config, d / "score", input_intensities=_write(X, d / "all.tsv"), find_q_method=str(q), max_allowed_NAs_per_protein=1.0,
                       checkpoint_path=str(ck), autoencoder_training=False))
    return res.df_res


def _stats(config, R: pd.DataFrame):
    fp = fit_residuals(R, dis=config.pval_dist, n_jobs=config.n_jobs)
    p, z = get_pvals(R.values, fit_params=fp, how=config.pval_sided, dis=config.pval_dist, n_jobs=config.n_jobs)
    padj = adjust_pvals(p, method=config.pval_adj)
    f = lambda a: pd.DataFrame(a, index=R.index, columns=R.columns)
    return f(z), f(p), f(padj)


def cluster_folds(Z: pd.DataFrame, k=5, zcut=2.0, height=0.8, rng=None):
    """Sample -> fold. Signed outlier profiles (|z| >= zcut), Jaccard distance on the sign-aware sets, average linkage cut at
    `height`; whole clusters are packed into k folds of about equal size (largest first). A cluster larger than n / k is split
    at random (ponytail: known ceiling, a defect shared by > n / k samples is still partly trained on)."""
    rng = rng or np.random.default_rng(0)
    up, dn = (Z.values >= zcut), (Z.values <= -zcut)
    B = np.hstack([up, dn]).astype(float); inter = B @ B.T; n_i = B.sum(1)
    union = n_i[:, None] + n_i[None, :] - inter
    D = np.where(union > 0, 1 - inter / np.maximum(union, 1), 1.0); np.fill_diagonal(D, 0)
    lab = fcluster(linkage(squareform(D, checks=False), "average"), height, "distance")
    cap = int(np.ceil(len(lab) / k)); folds = np.full(len(lab), -1); load = np.zeros(k, int)
    for c in sorted(set(lab), key=lambda c: -(lab == c).sum()):
        idx = rng.permutation(np.where(lab == c)[0])
        for chunk in np.array_split(idx, int(np.ceil(len(idx) / cap))):
            f = int(np.argmin(load)); folds[chunk] = f; load[f] += len(chunk)
    return pd.Series(folds, index=Z.index), pd.Series(lab, index=Z.index)


def fit_arm(config, arm="A0", k=5, trim=3.0, rounds=2, work=None):
    if arm not in ARMS: raise ValueError(f"arm must be one of {ARMS}")
    res0, info, *_ = run(config if arm == "A0" else dataclasses.replace(config, **_LEAN)); q0 = int(np.asarray(info.q))
    a0 = (res0.df_Z, res0.df_pvals, res0.df_pvals_adj, q0)
    if arm == "A0": return {"A0": a0}
    work = Path(work or tempfile.mkdtemp(dir=config.out_dir)); genes = list(res0.df_Z.columns)
    X = pd.read_csv(config.input_intensities, sep="\t", index_col=0).loc[genes]  # the A0 gene set; samples as columns
    X = X[list(res0.df_Z.index)]
    rng = np.random.default_rng(int(config.seed or 0))
    if arm in ("A3h", "A3q"):
        q = max(1, int(round(q0 * (0.5 if arm == "A3h" else 0.25))))
        r, *_ = run(_cfg(config, work / arm, find_q_method=str(q))); return {"A0": a0, arm: (r.df_Z, r.df_pvals, r.df_pvals_adj, q)}
    if arm == "A2":
        Z = res0.df_Z
        for i in range(rounds):
            R = _score(config, X, q0, work / f"r{i}", mask=(Z.abs() > trim).T)
            Z, P, PA = _stats(config, R)
        return {"A0": a0, arm: (Z, P, PA, q0)}
    folds = cluster_folds(res0.df_Z, k, rng=rng)[0] if arm == "A1" else pd.Series(rng.permutation(len(X.columns)) % k, index=X.columns)
    parts = []
    for f in range(k):
        held = folds.index[folds == f]
        R = _score(config, X, q0, work / f"f{f}", train_on=list(folds.index[folds != f]))
        parts.append(R.loc[held])
    Z, P, PA = _stats(config, pd.concat(parts).loc[X.columns])
    return {"A0": a0, arm: (Z, P, PA, q0)}


def main():
    """protrider-arm CONFIG.yaml ARM: writes <out_dir>/arm_<ARM>/{zscores,pvals,pvals_adj}.tsv (samples x proteins)."""
    import sys
    from .config import load_config
    cfg = load_config(sys.argv[1]); arm = sys.argv[2]
    z, p, pa, q = fit_arm(cfg, arm)[arm]; d = Path(cfg.out_dir) / f"arm_{arm}"; d.mkdir(parents=True, exist_ok=True)
    for name, df in (("zscores", z), ("pvals", p), ("pvals_adj", pa)): df.to_csv(d / f"{name}.tsv", sep="\t")
    print(arm, "q", q, "->", d)


if __name__ == "__main__":
    main()
