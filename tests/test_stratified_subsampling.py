"""Stratified subsampling for cohort stability: every stratum keeps its share (within one sample) and at least one sample; the random path is unchanged."""
import numpy as np
import pandas as pd
import pytest

from protrider import ProtriderConfig
from protrider.stability import _generate_subsample_plan, _stratified_drop


class TestStratifiedSubsampling:
    def _cfg(self, tmp_path, strata=None, n_runs=20):
        ids = [f"s{i}" for i in range(50)]
        mix = ["A"] * 10 + ["B"] * 10 + ["C"] * 25 + ["D"] * 5
        pd.DataFrame({"sampleID": ids, "mix": mix}).to_csv(tmp_path / "sa.tsv", sep="\t", index=False)
        cfg = ProtriderConfig(input_intensities="x.tsv", out_dir=str(tmp_path), sample_annotation=str(tmp_path / "sa.tsv"),
                              cohort_stability_n_runs=n_runs, cohort_stability_min_runs=1, cohort_stability_strata=strata)
        return cfg, ids, dict(zip(ids, mix))

    def test_each_stratum_keeps_its_share(self, tmp_path):
        cfg, ids, mix = self._cfg(tmp_path, strata="mix")
        for kept in _generate_subsample_plan(ids, cfg, base_seed=1, n_drop=10):
            counts = pd.Series([mix[s] for s in kept]).value_counts()
            for k, n in {"A": 10, "B": 10, "C": 25, "D": 5}.items():
                assert abs(counts.get(k, 0) - 0.8 * n) <= 1
                assert counts.get(k, 0) >= 1

    def test_random_path_unchanged_and_seeded(self, tmp_path):
        cfg, ids, _ = self._cfg(tmp_path, strata=None)
        a = _generate_subsample_plan(ids, cfg, base_seed=7, n_drop=10)
        b = _generate_subsample_plan(ids, cfg, base_seed=7, n_drop=10)
        assert a == b and all(len(k) == 40 for k in a)
        rng = np.random.default_rng(7); drop = {ids[i] for i in rng.choice(50, size=10, replace=False)}
        assert a[0] == [s for s in ids if s not in drop]

    def test_small_stratum_never_emptied(self):
        drop = _stratified_drop(["a", "b", "c"], ["x", "y", "y"], 2, np.random.default_rng(0))
        assert "a" not in drop and len(drop) == 1  # 'x' has one sample: it is kept; only one of 'y' may go

    def test_missing_column_raises(self, tmp_path):
        cfg, ids, _ = self._cfg(tmp_path, strata="nope")
        with pytest.raises(ValueError):
            _generate_subsample_plan(ids, cfg, base_seed=1, n_drop=10)


class TestStratifiedEndToEnd:
    def test_cli_confidence_intervals_with_strata(self, tmp_path):
        import yaml
        from click.testing import CliRunner
        from protrider.cli import cli
        cfg = dict(input_intensities="sample_data/protrider_sample_dataset.tsv", index_col="protein_ID", out_dir=str(tmp_path / "out"),
                   sample_annotation="sample_data/sample_annotations.tsv", find_q_method="5", n_epochs=3, device="cpu", verbose=False,
                   confidence_intervals=True, cohort_stability_n_runs=2, cohort_stability_min_runs=1, cohort_stability_drop_fraction=0.2,
                   cohort_stability_min_samples=10, cohort_stability_require_oht=False, cohort_stability_strata="BATCH_RUN",
                   export_latent_space=False, export_patient_similarity=False, export_cooutlier_patient_similarity=False)
        (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
        r = CliRunner().invoke(cli, ["run", "--config", str(tmp_path / "c.yaml")])
        assert r.exit_code == 0, r.output + repr(r.exception)
        summary = pd.read_csv(tmp_path / "out" / "protrider_summary.csv")
        assert any(c.endswith("_q025") for c in summary.columns)  # CI columns written, i.e. the stability runs happened
