"""n_jobs = -1 is capped (PROTRIDER_MAX_JOBS, default 8); explicit values are kept."""
import os
from protrider import ProtriderConfig


class TestNJobsCap:
    def test_default_capped(self, monkeypatch):
        monkeypatch.delenv("PROTRIDER_MAX_JOBS", raising=False)
        assert 1 <= ProtriderConfig(input_intensities="x.tsv", out_dir="o").n_jobs <= min(8, os.cpu_count() or 1)

    def test_env_and_explicit(self, monkeypatch):
        monkeypatch.setenv("PROTRIDER_MAX_JOBS", "2")
        assert ProtriderConfig(input_intensities="x.tsv", out_dir="o").n_jobs == min(2, os.cpu_count() or 1)
        assert ProtriderConfig(input_intensities="x.tsv", out_dir="o", n_jobs=3).n_jobs == 3
