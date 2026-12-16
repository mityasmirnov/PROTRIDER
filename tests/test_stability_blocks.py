"""The on-disk, block-wise aggregation of cohort-stability iterations gives exactly the in-memory result."""
import numpy as np
import pandas as pd

from protrider.stability import _spill_iteration, _summarize_stability, _summarize_stability_blocks


def _iteration(rng, samples, proteins, drop):
    keep = [s for s in samples if s not in set(rng.choice(samples, size=drop, replace=False))]
    idx = pd.MultiIndex.from_product([keep, proteins], names=["sampleID", "proteinID"]).to_frame(index=False)
    n = len(idx); z = rng.normal(size=n)
    return idx.assign(PROTEIN_ZSCORE=z, PROTEIN_PVALUE=rng.uniform(size=n), PROTEIN_PADJ=rng.uniform(size=n), PROTEIN_LOG2FC=z / 3,
                      PROTEIN_FC=2 ** (z / 3), PROTEIN_outlier=rng.uniform(size=n) < 0.05)


class TestStabilityBlocks:
    def test_blocks_equal_in_memory(self, tmp_path):
        rng = np.random.default_rng(0)
        samples = [f"s{i}" for i in range(30)]; proteins = [f"p{i}" for i in range(200)]
        its = [_iteration(rng, samples, proteins, 6) for _ in range(7)]
        base = _iteration(np.random.default_rng(1), samples, proteins, 0)
        mem = _summarize_stability([x.copy() for x in its], base, 8, 7)
        for k, x in enumerate(its):
            _spill_iteration(x, tmp_path, k)
        disk = _summarize_stability_blocks(tmp_path, base, 8, 7)
        key = ["sampleID", "proteinID"]
        a = mem.sort_values(key).reset_index(drop=True); b = disk.sort_values(key).reset_index(drop=True)[a.columns]
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=0, atol=1e-12)
