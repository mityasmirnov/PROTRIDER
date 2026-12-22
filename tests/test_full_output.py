import json
import numpy as np, pandas as pd
from protrider import ProtriderConfig, run


def _fit(tmp_path, n=40, g=60):
    rng = np.random.default_rng(2)
    x = 20 + rng.normal(size=(n, 2)) @ rng.normal(size=(2, g)) + rng.normal(scale=0.3, size=(n, g))
    X = pd.DataFrame(2.0 ** x.T, index=[f"g{i}" for i in range(g)], columns=[f"s{i}" for i in range(n)])
    X.iloc[0, :20] = np.nan  # protein g0 measured in 20 of 40 samples (50 %)
    X.index.name = "geneID"; X.to_csv(tmp_path / "in.tsv", sep="\t")
    cfg = ProtriderConfig(out_dir=str(tmp_path), input_intensities=str(tmp_path / "in.tsv"), index_col="geneID", sample_annotation=None, cov_used=None,
                          find_q_method="3", n_epochs=3, seed=1, device="cpu", n_jobs=1, verbose=False, max_allowed_NAs_per_protein=0.6,
                          export_latent_space=False, export_patient_similarity=False, export_cooutlier_patient_similarity=False)
    return run(cfg)[0]


class TestFullOutput:
    def test_full_table(self, tmp_path):
        res = _fit(tmp_path)
        d = res.save_full(str(tmp_path / "full.parquet"))
        assert len(d) == res.df_Z.size  # every cell, measured or not
        for c in ("PROTEIN_RESIDUAL", "NULL_MEAN", "NULL_SIGMA", "DETECTED", "N_DETECTED", "DETECTION_TIERS", "CALL_GENOME_WIDE", "CALL_NOMINAL", "Q",
                  "PROTEIN_RANK_IN_SAMPLE", "PROTEIN_EXPECTED_LOG2INT", "PROTEIN_NORM_LOG2INT"):
            assert c in d.columns, c
        m = d.dropna(subset=["PROTEIN_ZSCORE"])  # z is reproducible from residual and the stored null
        assert np.allclose((m.PROTEIN_RESIDUAL - m.NULL_MEAN) / m.NULL_SIGMA, m.PROTEIN_ZSCORE, atol=1e-4)
        g0 = d[d.proteinID == "g0"].iloc[0]
        assert g0.N_DETECTED == 20 and g0.N_SAMPLES == 40 and g0.DETECTION_TIERS == "d30,d50"
        assert d[d.proteinID == "g1"].iloc[0].DETECTION_TIERS == "d30,d50,d70"
        assert (~d[d.proteinID == "g0"].DETECTED).sum() == 20 and d.Q.iloc[0] == 3
        assert set(json.loads((tmp_path / "full.parquet.columns.json").read_text())) >= {"PROTEIN_RESIDUAL", "DETECTION_TIERS"}
        assert len(res.to_long_df(include_all=True).columns) < len(d.columns)  # the standard long table is unchanged
        m3 = d.dropna(subset=["PROTEIN_ZSCORE", "PROTEIN_LOG2FC_CENTRED"])
        assert (np.sign(m3.PROTEIN_ZSCORE) == np.sign(m3.PROTEIN_LOG2FC_CENTRED)).mean() > 0.999  # centred FC agrees with z
        assert (d.INTENSITY_LOG_BASE == "e").all()  # default log_func_name = log (natural), despite the LOG2 in the column names
        m2 = d.dropna(subset=["PROTEIN_NORM_LOG2INT", "PROTEIN_NORM_INT"])
        assert np.allclose(np.exp(m2.PROTEIN_NORM_LOG2INT), m2.PROTEIN_NORM_INT, rtol=1e-4)

    def test_full_table_with_ci(self, tmp_path):
        res = _fit(tmp_path)
        base = res.to_full_df()
        keys = base[["sampleID", "proteinID"]].copy()
        ci = keys.assign(PROTEIN_ZSCORE_median=1.0, PROTEIN_ZSCORE_q025=0.5, PROTEIN_ZSCORE_q975=1.5,
                         PROTEIN_outlier_call_rate=np.where(np.arange(len(keys)) % 2 == 0, 0.9, 0.3), BS_N_OBSERVED=30, BS_N_RUNS_COMPLETED=40)
        ci.loc[0, "PROTEIN_outlier_call_rate"] = np.nan
        d = res.to_full_df(ci=ci)
        assert len(d) == len(base) and {"PROTEIN_ZSCORE_q025", "PROTEIN_ZSCORE_q975", "PROTEIN_outlier_call_rate", "STABLE_CALL"} <= set(d.columns)
        r = d.set_index(["sampleID", "proteinID"]).loc[list(map(tuple, keys.values[:3]))]
        assert pd.isna(r.STABLE_CALL.iloc[0])  # no call rate -> no class
        assert r.STABLE_CALL.iloc[1] == False  # noqa: E712  (rate 0.3)
        assert r.STABLE_CALL.iloc[2] == True  # noqa: E712
        assert "STABLE_CALL" not in base.columns

    def test_full_table_end_to_end_ci(self, tmp_path):
        """Real subsampling run (tiny): the full table gets intervals incl. the normalised value, and the stable-call class."""
        from tests.test_stability import _fast_stability_config, _make_stability_intensities
        from protrider.stability import run_cohort_stability
        p = tmp_path / "intensities.tsv"; _make_stability_intensities(p, n_samples=40)
        cfg = _fast_stability_config(tmp_path, p, cohort_stability=True, cohort_stability_n_runs=3, cohort_stability_min_runs=1)
        res = run(cfg)[0]
        bs = run_cohort_stability(cfg, res.to_long_df(include_all=True))
        d = res.to_full_df(ci=bs)
        for c in ("PROTEIN_NORM_LOG2INT_q025", "PROTEIN_NORM_LOG2INT_q975", "PROTEIN_LOG2FC_CENTRED_q025", "PROTEIN_ZSCORE_q025", "PROTEIN_outlier_call_rate", "STABLE_CALL"):
            assert c in d.columns, c
        m = d.dropna(subset=["PROTEIN_NORM_LOG2INT_q025", "PROTEIN_NORM_LOG2INT_q975"])
        assert len(m) and (m.PROTEIN_NORM_LOG2INT_q025 <= m.PROTEIN_NORM_LOG2INT_q975 + 1e-9).all()

    def test_robust_call_rate(self, tmp_path):
        """robust_fit: the robust call rate is the share of refits with robust padj <= threshold, and is not the main null's call rate."""
        from unittest import mock
        import protrider.stability as st
        from tests.test_stability import _fast_stability_config, _make_stability_intensities
        p = tmp_path / "intensities.tsv"; _make_stability_intensities(p, n_samples=40)
        cfg = _fast_stability_config(tmp_path, p, cohort_stability=True, cohort_stability_n_runs=4, cohort_stability_min_runs=1, robust_fit=True, outlier_threshold=0.9)
        res = run(cfg)[0]; seen = []; one = st._run_single_stability_iteration
        with mock.patch.object(st, "_run_single_stability_iteration", side_effect=lambda **k: seen.append(one(**k)) or seen[-1].copy()):
            bs = st.run_cohort_stability(cfg, res.to_long_df(include_all=True))
        d = res.to_full_df(ci=bs).set_index(["sampleID", "proteinID"]); it = pd.concat(seen)
        want = (it.PROTEIN_PADJ_ROBUST <= 0.9).groupby([it.sampleID.astype(str), it.proteinID.astype(str)]).mean()
        got = d.PROTEIN_outlier_robust_call_rate.dropna(); assert len(got) == len(want) and np.allclose(got, want.reindex(got.index))
        assert 0 < got.mean() < 1 and not np.allclose(got, d.PROTEIN_outlier_call_rate.reindex(got.index))
        assert (d.STABLE_CALL_ROBUST.loc[got.index].astype(bool) == (got >= 0.8)).all()

    def test_trained_expectation_is_unbiased(self, tmp_path):
        """Regression (2026-12-10): best weights were copied after optimizer.step, so early stopping restored weights one Adam step past the best
        loss; with an uncentred input that step shifted every protein's expectation (median |null mean| 0.5 log2 on real data)."""
        res = _fit(tmp_path)
        assert np.nanmedian(np.abs(np.asarray(res.fit_params.means, float))) < 0.05
