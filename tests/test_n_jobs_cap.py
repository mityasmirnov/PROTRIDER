"""n_jobs = -1 ('all cores') is capped at PROTRIDER_MAX_JOBS (default 8) where joblib starts workers; explicit values are kept; the config value is unchanged."""
import os
from protrider import ProtriderConfig
from protrider.stats import _jobs


class TestNJobsCap:
    def test_default_capped(self, monkeypatch):
        monkeypatch.delenv("PROTRIDER_MAX_JOBS", raising=False)
        assert 1 <= _jobs(-1) <= min(8, os.cpu_count() or 1)
        assert ProtriderConfig(input_intensities="x.tsv", out_dir="o").n_jobs == -1

    def test_env_and_explicit(self, monkeypatch):
        monkeypatch.setenv("PROTRIDER_MAX_JOBS", "2")
        assert _jobs(-1) == min(2, os.cpu_count() or 1)
        assert _jobs(3) == 3
