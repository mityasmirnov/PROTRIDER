import numpy as np, pandas as pd
from protrider.pipeline import cell_ranks


class TestCellRanks:
    def test_ranks_ties_missing_and_fraction(self):
        p = pd.DataFrame([[0.0, 0.0, 0.5, np.nan], [0.2, 0.01, 0.5, 0.9]], index=["s1", "s2"], columns=list("abcd"))
        z = pd.DataFrame([[-9.0, 6.0, 0.6, np.nan], [1.2, -2.5, -0.6, 0.1]], index=p.index, columns=p.columns)
        r, f = cell_ranks(p, z, axis=1)  # within the sample
        assert r.loc["s1"].tolist()[:3] == [1, 2, 3] and np.isnan(r.at["s1", "d"])  # p tie (0, 0) broken by |z|: 9 before 6; missing unranked
        assert f.at["s1", "c"] == 1.0 and f.at["s2", "b"] == 0.25  # n = non-missing cells of the row
        r0, f0 = cell_ranks(p, z, axis=0)  # within the protein
        assert r0["c"].tolist() == [1, 1] and f0.at["s2", "c"] == 0.5  # exact tie (same p, same |z|) shares the best rank
        assert r0["d"].tolist()[1] == 1 and np.isnan(r0.at["s1", "d"])

    def test_long_table_carries_ranks(self, tmp_path):
        from protrider import ProtriderConfig, run
        rng = np.random.default_rng(1); x = 20 + rng.normal(size=(40, 2)) @ rng.normal(size=(2, 80)) + rng.normal(scale=0.3, size=(40, 80))
        X = pd.DataFrame(2.0 ** x.T, index=[f"g{i}" for i in range(80)], columns=[f"s{i}" for i in range(40)]); X.index.name = "geneID"; X.to_csv(tmp_path / "in.tsv", sep="\t")
        cfg = ProtriderConfig(out_dir=str(tmp_path), input_intensities=str(tmp_path / "in.tsv"), index_col="geneID", sample_annotation=None, cov_used=None, find_q_method="3", n_epochs=3,
                              seed=1, device="cpu", n_jobs=1, verbose=False, export_latent_space=False, export_patient_similarity=False, export_cooutlier_patient_similarity=False)
        res, *_ = run(cfg); d = res.to_long_df(include_all=True)
        for c in ("PROTEIN_RANK_IN_SAMPLE", "PROTEIN_RANK_IN_SAMPLE_FRAC", "PROTEIN_RANK_IN_PROTEIN", "PROTEIN_RANK_IN_PROTEIN_FRAC"): assert c in d.columns
        assert d.groupby("sampleID").PROTEIN_RANK_IN_SAMPLE.min().eq(1).all() and d.PROTEIN_RANK_IN_PROTEIN_FRAC.max() <= 1
        top = d.loc[d.groupby("sampleID").PROTEIN_PVALUE.idxmin()]; assert (top.PROTEIN_RANK_IN_SAMPLE == 1).all()

    def test_plain_arrays_give_the_same_ranks(self):
        p = np.array([[0.0, 0.0, 0.5], [0.2, 0.01, 0.5]]); z = np.array([[-9.0, 6.0, 0.6], [1.2, -2.5, -0.6]])
        r, f = cell_ranks(p, z, axis=1)
        rd, _ = cell_ranks(pd.DataFrame(p), pd.DataFrame(z), axis=1)
        assert r.to_numpy().tolist() == rd.to_numpy().tolist() == [[1, 2, 3], [2, 1, 3]]
        r2, _ = cell_ranks(pd.DataFrame(p, index=["a", "b"]), z, axis=0); assert list(r2.index) == ["a", "b"]
