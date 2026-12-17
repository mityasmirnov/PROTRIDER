"""Gene-embedding options: neighbour imputation fills only missing encoder inputs; the decoder graph penalty runs and changes the fit."""
import numpy as np
import pandas as pd
import pytest

from protrider import ProtriderConfig, run


def _emb(tmp_path):
    from protrider.datasets.protein_intensities import read_protein_intensities
    X = read_protein_intensities("sample_data/protrider_sample_dataset.tsv", "protein_ID", "proteins_as_rows").T  # proteins x samples
    rng = np.random.default_rng(0); n = X.shape[0]
    E = pd.DataFrame(rng.normal(size=(n, 8)), columns=[f"e{i}" for i in range(8)]); E.insert(0, "gene_key", range(1, n + 1))
    X.index = [f"ENSG{i:011d}" for i in range(1, n + 1)]; X.index.name = "protein_ID"
    X.to_csv(tmp_path / "x.tsv", sep="\t"); E.to_parquet(tmp_path / "e.parquet"); return tmp_path / "x.tsv", tmp_path / "e.parquet"


KW = dict(index_col="protein_ID", find_q_method="4", n_epochs=5, device="cpu", verbose=False, dtype="float64",
          export_latent_space=False, export_patient_similarity=False, export_cooutlier_patient_similarity=False)


class TestEmbeddingArms:
    def test_imputation_and_graph_penalty_run(self, tmp_path):
        x, e = _emb(tmp_path)
        base, *_ = run(ProtriderConfig(out_dir=str(tmp_path / "a"), input_intensities=str(x), **KW))
        imp, *_ = run(ProtriderConfig(out_dir=str(tmp_path / "b"), input_intensities=str(x), gene_embedding_path=str(e), impute_neighbours=True, **KW))
        reg, *_ = run(ProtriderConfig(out_dir=str(tmp_path / "c"), input_intensities=str(x), gene_embedding_path=str(e), decoder_graph_lambda=10.0, **KW))
        za, zb, zc = (np.asarray(r.df_Z, float) for r in (base, imp, reg))
        m = np.isfinite(za)
        assert np.isfinite(zb[m]).all() and np.isfinite(zc[m]).all()
        assert not np.allclose(za[m], zb[m]) and not np.allclose(za[m], zc[m])
        assert np.array_equal(np.isfinite(za), np.isfinite(zb))  # missing cells stay missing in the output
