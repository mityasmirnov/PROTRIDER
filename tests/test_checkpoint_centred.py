"""A checkpoint trained with center_input reloads for frozen scoring (training means kept), and a failed reload of a given
checkpoint for frozen scoring raises instead of refitting on the new input."""
import numpy as np
import pandas as pd
import pytest

from protrider import ProtriderConfig, run

KW = dict(index_col="protein_ID", find_q_method="5", n_epochs=5, device="cpu", pval_dist="gaussian", verbose=False, max_allowed_NAs_per_protein=1.0,
          export_latent_space=False, export_patient_similarity=False, export_cooutlier_patient_similarity=False)


class TestCentredCheckpoint:
    def _input(self, tmp_path):
        X = pd.read_csv("sample_data/protrider_sample_dataset.tsv", sep="\t", index_col=0)
        X = X[X.notna().mean(axis=1) >= 0.7]
        p = tmp_path / "in.tsv"; X.to_csv(p, sep="\t"); return X, p

    def test_frozen_scoring_reproduces_training_fit(self, tmp_path):
        X, p = self._input(tmp_path); ck = tmp_path / "model.pt"
        r1, *_ = run(ProtriderConfig(out_dir=str(tmp_path / "a"), input_intensities=str(p), checkpoint_path=str(ck), center_input=True, **KW))
        r2, *_ = run(ProtriderConfig(out_dir=str(tmp_path / "b"), input_intensities=str(p), checkpoint_path=str(ck), center_input=True,
                                     autoencoder_training=False, **KW))
        a, b = np.asarray(r1.df_res, float), np.asarray(r2.df_res, float); m = np.isfinite(a) & np.isfinite(b)
        assert np.abs(a[m] - b[m]).max() < 1e-4

    def test_unloadable_checkpoint_raises_for_frozen_scoring(self, tmp_path):
        _, p = self._input(tmp_path); ck = tmp_path / "model.pt"; ck.write_bytes(b"not a checkpoint")
        with pytest.raises(RuntimeError):
            run(ProtriderConfig(out_dir=str(tmp_path / "c"), input_intensities=str(p), checkpoint_path=str(ck), autoencoder_training=False, **KW))
