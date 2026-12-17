"""Gene-embedding options (evaluation; off by default): a kNN graph over the fitted proteins from a gene-embedding table, used to
(1) fill the encoder input of missing cells from measured embedding neighbours of the same sample (the loss still ignores those cells), and
(2) add a decoder graph penalty lambda * mean over edges of w_jk * ||D_j - D_k||^2 (D = decoder loadings, proteins x q)."""
from __future__ import annotations
import logging
from typing import Optional
import numpy as np
import pandas as pd
import torch

logger = logging.getLogger(__name__)


def _gene_number(pid: str) -> Optional[int]:
    s = str(pid).split(".")[0]
    return int(s[4:]) if s.startswith("ENSG") and s[4:].isdigit() else None


def knn_graph(protein_ids, embedding_path: str, k: int = 10):
    """Per protein: indices of its k nearest proteins (cosine, among the fitted proteins with an embedding) and non-negative weights.
    Proteins without an embedding get no neighbours (index -1)."""
    E = pd.read_parquet(embedding_path)
    key = "gene_key" if "gene_key" in E.columns else E.columns[0]
    E = E.set_index(E[key].astype(int)).filter(regex=r"^e\d+$")
    nums = [_gene_number(p) for p in protein_ids]
    have = [i for i, n in enumerate(nums) if n is not None and n in E.index]
    V = np.array(E.loc[[nums[i] for i in have]].to_numpy(float)); V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    S = np.array(V @ V.T); np.fill_diagonal(S, -np.inf)
    kk = min(k, len(have) - 1)
    top = np.argpartition(-S, kk, axis=1)[:, :kk]
    D = len(protein_ids); nbr = np.full((D, kk), -1); w = np.zeros((D, kk))
    for r, i in enumerate(have):
        nbr[i] = [have[c] for c in top[r]]; w[i] = np.clip(S[r, top[r]], 0, None)
    logger.info("Embedding graph: %d of %d proteins with an embedding, k = %d", len(have), D, kk)
    return nbr, w


def impute_neighbours(dataset, nbr, w):
    """Encoder input of missing cells = protein mean + weighted mean of the centred values of measured neighbours in the same sample."""
    C = np.array(dataset.centered_log_data_noNA, dtype=float); M = ~np.array(dataset.mask, dtype=bool)
    filled = C.copy(); n_filled = 0
    for j in range(C.shape[1]):
        idx = nbr[j]; ok = idx >= 0
        if not ok.any(): continue
        idx, wj = idx[ok], w[j][ok]
        num = (C[:, idx] * M[:, idx]) @ wj; den = M[:, idx].astype(float) @ wj
        miss = ~M[:, j] & (den > 0)
        filled[miss, j] = num[miss] / den[miss]; n_filled += int(miss.sum())
    dataset.centered_log_data_noNA = filled  # PCA initialisation starts from the filled matrix too
    X = filled + np.asarray(dataset.prot_means, float)
    dataset.X = torch.tensor(X).to(device=dataset.X.device, dtype=dataset.X.dtype)
    logger.info("Embedding-neighbour imputation: %d missing cells filled", n_filled)
    return n_filled


class GraphRegLoss(torch.nn.Module):
    """Wraps a PROTRIDER criterion and adds lambda * mean_edges w_jk ||D_j - D_k||^2 on the decoder loadings."""

    def __init__(self, base, model, nbr, w, lam: float):
        super().__init__()
        self.base, self.model, self.lam = base, model, float(lam)
        src, dst = np.nonzero(nbr >= 0)
        self.i = torch.as_tensor(src, dtype=torch.long); self.j = torch.as_tensor(nbr[src, dst], dtype=torch.long)
        self.wt = torch.as_tensor(w[src, dst])

    def forward(self, x_hat, x, mask, detached=False):
        loss, mse, bce = self.base(x_hat, x, mask, detached=detached) if detached else self.base(x_hat, x, mask)
        Dw = self.model.decoder.model.weight  # proteins x (q + covariates)
        dev = Dw.device
        diff = Dw[self.i.to(dev)] - Dw[self.j.to(dev)]
        pen = (self.wt.to(device=dev, dtype=Dw.dtype) * (diff ** 2).sum(1)).mean()
        if detached:  # evaluation path: the base criterion returns numpy values
            return loss + self.lam * float(pen.detach().cpu()), mse, bce
        return loss + self.lam * pen, mse, bce
