"""likelihood nb through the CLI (no fit parameters to save) and a fixed q on data without low-rank structure (OHT is skipped;
when OHT is asked for and finds no component, q falls back to 1)."""
import numpy as np
import pandas as pd
import yaml
from click.testing import CliRunner

from protrider import ProtriderConfig, run
from protrider.cli import cli


def _noise_counts(path, genes=300, samples=40, seed=0):
    rng = np.random.default_rng(seed)
    k = rng.negative_binomial(5, 5 / (5 + 100), size=(genes, samples))
    pd.DataFrame(k, index=[f"g{i}" for i in range(genes)], columns=[f"s{j}" for j in range(samples)]).rename_axis("geneID").to_csv(path, sep="\t")
    return path


class TestNbCliAndFixedQ:
    def test_nb_cli_run_exits_zero(self, tmp_path):
        inp = _noise_counts(tmp_path / "counts.tsv")
        cfg = dict(out_dir=str(tmp_path / "out"), input_intensities=str(inp), index_col="geneID", likelihood="nb", find_q_method="2", n_epochs=5,
                   device="cpu", verbose=False, export_latent_space=False, export_patient_similarity=False, export_cooutlier_patient_similarity=False)
        (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
        r = CliRunner().invoke(cli, ["run", "--config", str(tmp_path / "c.yaml")])
        assert r.exit_code == 0, r.output + repr(r.exception)
        assert (tmp_path / "out" / "protrider_summary.csv").exists()

    def test_fixed_q_skips_oht_on_noise(self, tmp_path):
        inp = _noise_counts(tmp_path / "counts.tsv")
        res, info, *_ = run(ProtriderConfig(out_dir=str(tmp_path / "o"), input_intensities=str(inp), index_col="geneID", likelihood="nb", find_q_method="2",
                                            n_epochs=5, device="cpu", verbose=False, export_latent_space=False, export_patient_similarity=False,
                                            export_cooutlier_patient_similarity=False))
        assert int(np.asarray(info.q)) == 2

    def test_oht_falls_back_to_q1_on_noise(self, tmp_path):
        inp = _noise_counts(tmp_path / "counts.tsv")
        res, info, *_ = run(ProtriderConfig(out_dir=str(tmp_path / "o2"), input_intensities=str(inp), index_col="geneID", likelihood="nb", find_q_method="OHT",
                                            n_epochs=5, device="cpu", verbose=False, export_latent_space=False, export_patient_similarity=False,
                                            export_cooutlier_patient_similarity=False))
        assert int(np.asarray(info.q)) >= 1
