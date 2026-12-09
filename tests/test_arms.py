import numpy as np, pandas as pd, pytest
from protrider import ProtriderConfig
from protrider.arms import ARMS, cluster_folds, fit_arm


def _data(tmp_path, n=60, g=150, k=6):
    rng = np.random.default_rng(1)
    lat = rng.normal(size=(n, 3)) @ rng.normal(size=(3, g))
    x = 20 + lat + rng.normal(scale=0.3, size=(n, g))
    x[:k, :5] -= 2.0  # one shared defect: k samples, 5 proteins
    X = pd.DataFrame(2.0 ** x.T, index=[f"g{i}" for i in range(g)], columns=[f"s{i}" for i in range(n)])
    X.index.name = "geneID"; p = tmp_path / "in.tsv"; X.to_csv(p, sep="\t"); return p


def test_cluster_folds_keep_shared_defect_together():
    rng = np.random.default_rng(0); Z = pd.DataFrame(rng.normal(size=(50, 40)), index=[f"s{i}" for i in range(50)])
    Z.iloc[:6, :8] = -5  # six samples share eight outliers
    folds, _ = cluster_folds(Z, k=5)
    assert folds.iloc[:6].nunique() == 1 and folds.value_counts().max() <= 10


@pytest.mark.parametrize("arm", ARMS)
def test_fit_arm_shapes(tmp_path, arm):
    cfg = ProtriderConfig(out_dir=str(tmp_path), input_intensities=str(_data(tmp_path)), index_col="geneID", sample_annotation=None, cov_used=None,
                          find_q_method="OHT", n_epochs=5, lr=1e-3, seed=3, device="cpu", n_jobs=1, pval_dist="gaussian", pval_adj="by", verbose=False)
    out = fit_arm(cfg, arm, k=3); assert set(out) == {"A0", arm}
    z, p, padj, q = out[arm]
    assert z.shape == p.shape == padj.shape and z.shape[0] == 60 and q >= 1
    assert np.isfinite(z.values).mean() > 0.95 and ((padj.values >= 0) & (padj.values <= 1))[np.isfinite(padj.values)].all()
