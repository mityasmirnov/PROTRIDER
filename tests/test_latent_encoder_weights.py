"""Latent export as in OUTRIDER: H (samples), D (decoder loadings) and now E (encoder weights, proteins x q), in memory and on disk."""
import numpy as np
import pandas as pd
import pytest

from protrider import ProtriderConfig, run

KW = dict(input_intensities="sample_data/protrider_sample_dataset.tsv", index_col="protein_ID", find_q_method="4", n_epochs=3, device="cpu", verbose=False,
          export_latent_space=True, export_patient_similarity=False, export_cooutlier_patient_similarity=False, dtype="float64")


class TestLatentEncoderWeights:
    @pytest.mark.parametrize("centred", [True, False])
    def test_encoder_weights_exported(self, tmp_path, centred):
        res, *_ = run(ProtriderConfig(out_dir=str(tmp_path), center_input=centred, **KW))
        ls = res.latent_space
        H, E = ls.samples, ls.protein_weights_encoder
        assert E.shape == (len(ls.protein_loadings_decoder), H.shape[1]) and list(E.index) == list(ls.protein_loadings_decoder.index)
        files = res.latent_space.save(str(tmp_path / "out"))
        assert "latent_protein_weights_encoder" in files and files["latent_protein_weights_encoder"].exists()
        E2 = pd.read_csv(files["latent_protein_weights_encoder"], index_col=0)
        assert np.allclose(E2.to_numpy(), E.to_numpy())
