"""float32 runs never move a float64 tensor onto the device: the MPS backend has no float64 (found on an Apple-silicon Mac,
initialize_wPCA). On CPU we emulate that restriction by rejecting every Tensor.to(device=...) whose result is float64."""
import numpy as np
import pytest
import torch

from protrider import ProtriderConfig, run


class TestFloat32DeviceMoves:
    def test_no_float64_tensor_reaches_the_device(self, tmp_path, monkeypatch):
        orig = torch.Tensor.to

        def strict_to(self, *args, **kwargs):
            out = orig(self, *args, **kwargs)
            moves_device = "device" in kwargs or any(isinstance(a, (torch.device, str)) for a in args)
            if moves_device and out.dtype == torch.float64:
                raise TypeError("float64 tensor moved to the device in a float32 run (MPS would fail here)")
            return out

        monkeypatch.setattr(torch.Tensor, "to", strict_to)
        cfg = ProtriderConfig(out_dir=str(tmp_path), input_intensities="sample_data/protrider_sample_dataset.tsv", index_col="protein_ID",
                              find_q_method="5", n_epochs=3, device="cpu", dtype="float32", pval_dist="gaussian", verbose=False,
                              export_latent_space=False, export_patient_similarity=False, export_cooutlier_patient_similarity=False)
        res, info, *_ = run(cfg)
        assert np.isfinite(res.df_Z.to_numpy(float)).any()
