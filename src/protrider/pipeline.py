import numpy as np
import pandas as pd
from typing import Union, Tuple, Literal, Optional
import logging
import torch
from dataclasses import dataclass
from pathlib import Path

from .model import train, MSEBCELoss, NBLoss, ProtriderAutoencoder, find_latent_dim, init_model, ModelInfo, GridSearchResult
from .datasets import ProtriderDataset, ProtriderSubset
from .stats import get_pvals, fit_residuals, adjust_pvals, FitParameters, init_nb_theta, fit_nb_theta_ml, get_pvals_nb, robust_outlier_mask
from .config import ProtriderConfig
from .latent import LatentSpace, extract_latent_space
from .patient_similarity import PatientSimilarity, compute_patient_similarity
from .cooutlier_similarity import CoOutlierSimilarity, compute_cooutlier_similarity


__all__ = ["run"]

logger = logging.getLogger(__name__)


def save_model(
    model: ProtriderAutoencoder,
    checkpoint_path: str,
    q: int,
    fit_params: Optional[FitParameters] = None,
) -> None:
    """Save model state dict, metadata, and optional frozen residual null.
    
    Args:
        model: Trained ProtriderAutoencoder model
        checkpoint_path: Path where to save the model checkpoint
        q: Latent dimension
        fit_params: Optional residual-null parameters to freeze for inductive scoring
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        'model_state_dict': model.state_dict(),
        'q': q,
        'n_layers': model.n_layers,
        'presence_absence': model.presence_absence,
        # centred encoder (center_input / NB): no encoder bias, and the TRAINING protein means are part of the model
        'center_input': model.encoder.prot_means is not None,
        'prot_means': None if model.encoder.prot_means is None else model.encoder.prot_means.detach().cpu(),
    }
    if fit_params is not None:
        payload['fit_params'] = fit_params.to_checkpoint()

    torch.save(payload, checkpoint_path)
    logger.info(
        'Saved model to %s%s',
        checkpoint_path,
        ' (with frozen null)' if fit_params is not None else '',
    )


def load_model(
    dataset: Union[ProtriderDataset, ProtriderSubset],
    checkpoint_path: str,
    config: ProtriderConfig,
) -> Tuple[Optional[ProtriderAutoencoder], Optional[int], Optional[FitParameters]]:
    """Load model (and optional frozen null) from checkpoint path if it exists.
    
    Args:
        dataset: Dataset used for model initialization
        checkpoint_path: Path to the model checkpoint file
        config: ProtriderConfig object
        
    Returns:
        Tuple of (model, q, fit_params). fit_params is None when absent or on failure.
        (None, None, None) when the checkpoint is missing/unreadable.
    """
    checkpoint_path = Path(checkpoint_path)
    
    if not checkpoint_path.exists():
        logger.info(f'No existing model found at {checkpoint_path}')
        return None, None, None
    
    try:
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=config.device_torch, weights_only=False)
        q = checkpoint['q']
        n_layers = checkpoint['n_layers']
        presence_absence = checkpoint.get('presence_absence', False)
        centred = checkpoint.get('center_input', False)
        prot_means = checkpoint.get('prot_means') if centred else None
        if centred and prot_means is None:  # older centred checkpoint: means not stored, fall back to this dataset's means
            logger.warning('Centred checkpoint without stored protein means: using the means of the current input')
            prot_means = dataset.prot_means_torch
        if prot_means is not None:
            prot_means = prot_means.to(device=config.device_torch, dtype=config.torch_dtype)
        
        logger.info(f'Loading model from {checkpoint_path} (q={q}, n_layers={n_layers})')
        
        # Initialize model with saved architecture
        n_cov = dataset.covariates.shape[1]
        n_prots = dataset.X.shape[1]
        model = ProtriderAutoencoder(
            in_dim=n_prots, 
            latent_dim=q, 
            n_layers=n_layers, 
            h_dim=config.h_dim, 
            n_cov=n_cov,
            prot_means=prot_means,
            presence_absence=presence_absence
        )
        model.to(device=config.device_torch, dtype=config.torch_dtype)
        
        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'])

        fit_params = None
        if checkpoint.get('fit_params') is not None:
            fit_params = FitParameters.from_checkpoint(checkpoint['fit_params'])
            logger.info('Loaded frozen residual null from checkpoint (%d proteins)', len(fit_params.genes))
        
        logger.info('Successfully loaded model')
        return model, q, fit_params
        
    except Exception as e:
        logger.warning(f'Failed to load model from {checkpoint_path}: {e}')
        return None, None, None



def cell_ranks(pvals: pd.DataFrame, z: pd.DataFrame, axis: int):
    """Rank of each cell by p (ascending), ties in p broken by |z| (descending); exact ties share the best rank (competition ranking, 'min').
    axis=1: within the sample (row), the protein's rank among that person's proteins; axis=0: within the protein (column), the person's rank
    among that protein's persons. Missing cells get no rank. Returns (rank, rank / n) with n = non-missing cells of that row / column."""
    ref = z if isinstance(z, pd.DataFrame) else pvals if isinstance(pvals, pd.DataFrame) else None  # labels from whichever input has them; plain arrays get 0..n-1
    idx, cols = (ref.index, ref.columns) if ref is not None else (None, None)
    p = pd.DataFrame(np.asarray(pvals, dtype=float), index=idx, columns=cols)
    a = np.abs(pd.DataFrame(np.asarray(z, dtype=float), index=p.index, columns=p.columns)).where(p.notna())
    key = p.rank(axis=axis, method="dense") - a / (np.nanmax(a.to_numpy()) + 1.0 if np.isfinite(a.to_numpy()).any() else 1.0)  # dense p rank, |z| inside a tie
    r = key.rank(axis=axis, method="min")
    n = r.notna().sum(axis=axis)
    return r, r.div(n, axis=1 - axis)


@dataclass
class Result:
    """Stores results from a standard run of PROTRIDER."""
    dataset: ProtriderDataset
    df_out: pd.DataFrame
    df_res: pd.DataFrame
    df_pvals: pd.DataFrame
    df_pvals_one_sided: pd.DataFrame
    df_presence: pd.DataFrame
    df_Z: pd.DataFrame
    df_pvals_adj: pd.DataFrame
    log2fc: np.ndarray
    fc: np.ndarray
    n_out_median: int
    n_out_max: int
    n_out_total: int
    pval_dist: str = 'gaussian'  # Distribution used for p-value computation
    outlier_threshold: float = 0.1  # Threshold for determining outliers
    latent_space: Optional[LatentSpace] = None
    patient_similarity: Optional[PatientSimilarity] = None
    cooutlier_similarity: Optional[CoOutlierSimilarity] = None
    df_expected_counts: Optional[pd.DataFrame] = None  # likelihood='nb': fitted mean counts (mu = exp(output) * size factor)
    df_norm: Optional[pd.DataFrame] = None  # normalised log intensity: observed - expected + protein mean (OUTRIDER normcounts analogue)
    df_norm_int: Optional[pd.DataFrame] = None  # df_norm on the intensity scale (base_fn)
    df_pvals_robust: Optional[pd.DataFrame] = None  # robust_fit: p-values from the robust distribution fit
    df_pvals_adj_robust: Optional[pd.DataFrame] = None
    fit_params: Optional["FitParameters"] = None  # per-protein null (mean, sigma, df) used for z / p
    q: Optional[int] = None  # encoding dimension of the fit
    run_info: Optional[dict] = None  # likelihood, dtype, seed, n_samples, version: provenance for the full table

    def log2fc_centred(self):
        """log2 fold change against the protein's null centre: (residual - NULL_MEAN) / ln(2) in the intensity log base. Same sign and order as z
        within and across proteins; PROTEIN_LOG2FC (observed / expected) is not centred and can disagree in sign with z when the reconstruction
        is biased for a protein (found 2026-12-10). None for the NB likelihood or without a stored null."""
        fp = self.fit_params
        if fp is None or self.df_res is None or (self.run_info or {}).get("likelihood") == "nb":
            return None
        base = {"log": np.e, "log2": 2.0, "log10": 10.0}.get((self.run_info or {}).get("log_func_name", "log"), np.e)
        mu = pd.Series(np.asarray(fp.means, dtype=float), index=pd.Index(np.asarray(fp.genes).astype(str)))
        res = self.df_res if isinstance(self.df_res, pd.DataFrame) else pd.DataFrame(np.asarray(self.df_res), index=self.df_Z.index, columns=self.df_Z.columns)
        mu = mu.reindex(pd.Index(res.columns).astype(str)).to_numpy()
        return (res - mu) * np.log(base) / np.log(2.0)

    def to_long_df(self, include_all: bool = False) -> pd.DataFrame:
        """
        Return the long-format PROTRIDER summary without writing it to disk.

        Used by the standard result writer and cohort stability analysis so the
        long-format schema stays consistent.

        Args:
            include_all: If False, only rows with PROTEIN_outlier==True are returned.

        Returns:
            Long-format DataFrame with sampleID, proteinID, and metric columns.
        """
        dfs_to_melt = {
            'PROTEIN_LOG2INT': self.dataset.data,
            'PROTEIN_EXPECTED_LOG2INT': self.df_out,
            'PROTEIN_INT': self.dataset.raw_data,
            'PROTEIN_ZSCORE': self.df_Z,
            'PROTEIN_PVALUE': self.df_pvals,
            'PROTEIN_PADJ': self.df_pvals_adj,
            'PROTEIN_LOG2FC': self.log2fc,
            'PROTEIN_FC': self.fc,
        }
        for name, df in (('PROTEIN_NORM_LOG2INT', self.df_norm), ('PROTEIN_NORM_INT', self.df_norm_int),
                         ('PROTEIN_PVALUE_ROBUST', self.df_pvals_robust), ('PROTEIN_PADJ_ROBUST', self.df_pvals_adj_robust)):
            if df is not None:
                dfs_to_melt[name] = df

        if self.df_presence is not None:
            dfs_to_melt['pred_presence_probability'] = self.df_presence
        c = self.log2fc_centred()
        if c is not None:  # z-consistent effect size (same centring as z); PROTEIN_LOG2FC stays observed / expected
            dfs_to_melt['PROTEIN_LOG2FC_CENTRED'] = c
            dfs_to_melt['PROTEIN_FC_PCT_CENTRED'] = 100.0 * np.power(2.0, c)
        for axis, name in ((1, 'PROTEIN_RANK_IN_SAMPLE'), (0, 'PROTEIN_RANK_IN_PROTEIN')):  # rank within the person and within the protein, raw and / n
            r, frac = cell_ranks(self.df_pvals, self.df_Z, axis)
            dfs_to_melt[name], dfs_to_melt[name + '_FRAC'] = r, frac

        combined = pd.concat(dfs_to_melt, axis=1)
        df_res = combined.stack(future_stack=True).reset_index()
        df_res.columns = ['sampleID', 'proteinID'] + list(dfs_to_melt.keys())

        df_res['PROTEIN_outlier'] = df_res['PROTEIN_PADJ'].apply(
            lambda x: x <= self.outlier_threshold)
        df_res['pvalDistribution'] = self.pval_dist

        if not include_all:
            df_res = df_res.query('PROTEIN_outlier==True')

        return df_res

    FULL_COLUMNS = {
        "PROTEIN_RESIDUAL": "log observed - log expected, in the base of INTENSITY_LOG_BASE (the quantity the null is fitted on)",
        "PROTEIN_LOG2FC_CENTRED": "log2 fold change against the protein's null centre (same sign / order as z); use this as the effect size",
        "PROTEIN_FC_PCT_CENTRED": "100 x 2^PROTEIN_LOG2FC_CENTRED: % of the expected protein level",
        "INTENSITY_LOG_BASE": "base of the log used for PROTEIN_LOG2INT, PROTEIN_EXPECTED_LOG2INT, PROTEIN_NORM_LOG2INT, residual and null (config log_func_name; default natural log, e). Despite the LOG2 in those names, they are in this base. PROTEIN_LOG2FC is always log2.",
        "PROTEIN_PVALUE_ONE_SIDED": "one-sided (left, loss) p-value",
        "NULL_MEAN": "per-protein null mean of the residual (log units of INTENSITY_LOG_BASE)", "NULL_SIGMA": "per-protein null SD of the residual (log units of INTENSITY_LOG_BASE)",
        "NULL_DF": "degrees of freedom (t null only)",
        "DETECTED": "intensity measured (> 0) in this sample", "N_DETECTED": "samples of the fit in which the protein is measured",
        "N_SAMPLES": "samples in the fit", "DETECTED_FRAC": "N_DETECTED / N_SAMPLES",
        "DETECTION_TIERS": "detection thresholds the protein passes (d30 = measured in >= 30 % of samples, d50, d70)",
        "CALL_GENOME_WIDE": "padj < 0.1 (BY per sample; no |z| threshold)", "CALL_NOMINAL": "|z| >= 1.96 (two-sided nominal p < 0.05 under a Gaussian null)",
        "Q": "encoding dimension of the fit", "LIKELIHOOD": "gaussian or nb", "FIT_DTYPE": "float32 / float64", "FIT_SEED": "seed of the fit",
        "<METRIC>_median / _q025 / _q975": "subsampling interval of z, p, padj, log2FC, FC and the robust metrics (only with confidence intervals)",
        "PROTEIN_outlier_call_rate": "share of subsamples in which the cell is called (padj <= threshold), among subsamples containing the sample",
        "BS_N_OBSERVED, BS_N_RUNS_COMPLETED": "subsamples containing the sample / subsamples run",
        "STABLE_CALL": "call_rate >= 0.8 (stable); empty without confidence intervals",
    }

    def to_full_df(self, tiers=(0.3, 0.5, 0.7), padj_cut=0.1, ci: Optional[pd.DataFrame] = None, stable_rate=0.8) -> pd.DataFrame:
        """Every (sample, protein) cell of the fit, measured or not, with everything needed to reconstruct and judge a call:
        to_long_df(include_all=True) plus residual, one-sided p, the per-protein null, detection counts and tiers, call flags at the
        genome-wide and nominal level, and run provenance. Column meanings: Result.FULL_COLUMNS (and the to_long_df names)."""
        d = self.to_long_df(include_all=True)
        idx, cols = self.df_Z.index, self.df_Z.columns
        wide = lambda x: x if isinstance(x, pd.DataFrame) else pd.DataFrame(np.asarray(x), index=idx, columns=cols)  # noqa: E731
        extra = {"PROTEIN_RESIDUAL": wide(self.df_res)}
        if self.df_pvals_one_sided is not None:
            extra["PROTEIN_PVALUE_ONE_SIDED"] = wide(self.df_pvals_one_sided)
        e = pd.concat(extra, axis=1).stack(future_stack=True).reset_index()
        e.columns = ["sampleID", "proteinID"] + list(extra)
        raw = wide(self.dataset.raw_data).reindex(index=idx, columns=cols)
        det = raw.notna() & (raw > 0)
        n_det = det.sum(axis=0); n = det.shape[0]
        prot = pd.DataFrame({"proteinID": cols, "N_DETECTED": n_det.to_numpy(), "N_SAMPLES": n, "DETECTED_FRAC": (n_det / n).to_numpy()})
        prot["DETECTION_TIERS"] = [",".join(f"d{int(round(100 * t))}" for t in tiers if fr >= t) for fr in prot.DETECTED_FRAC]
        fp = self.fit_params
        if fp is not None:
            g = pd.Index(np.asarray(fp.genes).astype(str))
            pos = g.get_indexer(pd.Index(cols).astype(str))
            take = lambda v: np.where(pos >= 0, np.asarray(v, dtype=float)[np.clip(pos, 0, None)], np.nan) if v is not None else np.nan  # noqa: E731
            prot["NULL_MEAN"], prot["NULL_SIGMA"], prot["NULL_DF"] = take(fp.means), take(fp.sigmas), take(fp.degrees_freedoms)
        dl = det.stack(future_stack=True).rename("DETECTED").reset_index(); dl.columns = ["sampleID", "proteinID", "DETECTED"]
        for t in (d, e, dl, prot):
            for c in ("sampleID", "proteinID"):
                if c in t: t[c] = t[c].astype(str)
        out = d.merge(e, on=["sampleID", "proteinID"], how="left").merge(dl, on=["sampleID", "proteinID"], how="left").merge(prot, on="proteinID", how="left")
        z, pa = out["PROTEIN_ZSCORE"].abs(), out["PROTEIN_PADJ"]
        out["CALL_GENOME_WIDE"] = pa < padj_cut  # no |z| cut (in our data every padj < 0.1 cell already has |z| >= 3.2)
        out["CALL_NOMINAL"] = z >= 1.96
        info = self.run_info or {}
        out["Q"] = self.q
        out["LIKELIHOOD"], out["FIT_DTYPE"], out["FIT_SEED"] = info.get("likelihood"), info.get("dtype"), info.get("seed")
        out["INTENSITY_LOG_BASE"] = {"log": "e", "log2": "2", "log10": "10"}.get(info.get("log_func_name"), info.get("log_func_name"))
        if ci is not None:  # cohort-stability summary (run_cohort_stability): intervals, call rate, stable-call class
            from .stability import merge_confidence_intervals
            out = merge_confidence_intervals(out, ci)
            if "PROTEIN_outlier_call_rate" in out:
                out["STABLE_CALL"] = out["PROTEIN_outlier_call_rate"].ge(stable_rate).where(out["PROTEIN_outlier_call_rate"].notna())
        return out

    def save_full(self, path: str, **kw) -> pd.DataFrame:
        """Write to_full_df() as Parquet (or TSV if the path ends in .tsv / .tsv.gz) plus <path>.columns.json (column meanings)."""
        import json
        df = self.to_full_df(**kw); p = str(path)
        df.to_csv(p, sep="\t", index=False) if p.endswith((".tsv", ".tsv.gz")) else df.to_parquet(p, index=False)
        Path(p + ".columns.json").write_text(json.dumps(self.FULL_COLUMNS, indent=1))
        return df

    def save(self, out_dir: str, format: Literal["wide", "long"] = "wide", 
             include_all: bool = False):
        """
        Save result dataframes to CSV files.
        
        Args:
            out_dir: Output directory path where files will be saved
            format: Output format - "wide" saves separate CSV files for each metric,
                   "long" saves a single combined CSV in long format
            include_all: If False, only save significant results in long format
                        (uses self.outlier_threshold for filtering)
            
        Returns:
            DataFrame if format="long", None if format="wide"
            
        """

        if format == "wide":
            logger.info('=== Saving results in wide format ===')
            
            # AE input
            out_p = f'{out_dir}/processed_input.csv'
            self.dataset.data.T.to_csv(out_p, header=True, index=True)
            logger.info(f"Saved processed_input to {out_p}")

            # AE output
            out_p = f'{out_dir}/output.csv'
            self.df_out.T.to_csv(out_p, header=True, index=True)
            logger.info(f"Saved output to {out_p}")

            # residuals
            out_p = f'{out_dir}/residuals.csv'
            self.df_res.T.to_csv(out_p, header=True, index=True)
            logger.info(f"Saved residuals to {out_p}")

            if self.df_presence is not None:
                out_p = f'{out_dir}/presence_probs.csv'
                self.df_presence.T.to_csv(out_p, header=True, index=True)
                logger.info(f"Saved presence probabilities to {out_p}")

            # p-values
            out_p = f'{out_dir}/pvals.csv'
            self.df_pvals.T.to_csv(out_p, header=True, index=True)
            logger.info(f"Saved P-values to {out_p}")

            # left-sided p-values
            out_p = f'{out_dir}/pvals_one_sided.csv'
            self.df_pvals_one_sided.T.to_csv(out_p, header=True, index=True)
            logger.info(f"Saved left-sided P-values to {out_p}")

            # p-values adj
            out_p = f'{out_dir}/pvals_adj.csv'
            self.df_pvals_adj.T.to_csv(out_p, header=True, index=True)
            logger.info(f"Saved adjusted P-values to {out_p}")

            # Z-scores
            out_p = f'{out_dir}/zscores.csv'
            self.df_Z.T.to_csv(out_p, header=True, index=True)
            logger.info(f"Saved z scores to {out_p}")

            # log2fc
            out_p = f'{out_dir}/log2fc.csv'
            self.log2fc.T.to_csv(out_p, header=True, index=True)
            logger.info(f"Saved log2fc scores to {out_p}")

            if self.df_expected_counts is not None:
                out_p = f'{out_dir}/expected_counts.csv'
                self.df_expected_counts.T.to_csv(out_p, header=True, index=True)
                logger.info(f"Saved expected counts to {out_p}")

            # fc
            out_p = f'{out_dir}/fc.csv'
            self.fc.T.to_csv(out_p, header=True, index=True)
            logger.info(f"Saved fc scores to {out_p}")

            if self.latent_space is not None:
                self.latent_space.save(out_dir)

            if self.patient_similarity is not None:
                self.patient_similarity.save(out_dir)

            if self.cooutlier_similarity is not None:
                self.cooutlier_similarity.save(out_dir)

        elif format == "long":
            logger.info('=== Saving results in long format ===')
            df_res = self.to_long_df(include_all=include_all)
            if not include_all:
                logger.info(
                    'Long summary filtered to outlier rows only (include_all=False).'
                )
            out_p = f"{out_dir}/protrider_summary.csv"
            df_res.to_csv(out_p, index=None)
            logger.info(f'Saved output summary with shape {df_res.shape} to {out_p}')
    
    def plot_pvals(self, out_dir: str = None, **kwargs):
        """
        Plot p-value distributions.
        
        Args:
            out_dir: Optional output directory for saving plots. If None, plots are returned but not saved.
            **kwargs: Additional arguments passed to the plotting function (plot_title, fontsize, distribution)
            
        Returns:
            tuple: (histogram_plot, qq_plot) - plotnine plot objects
            
        Example:
            >>> hist, qq = result.plot_pvals()  # Interactive use
            >>> hist.draw()
            >>> result.plot_pvals(out_dir='output/')  # Save plots
        """
        from . import plots
        # Pass the one-sided p-values DataFrame
        pvals_one_sided = self.df_pvals_one_sided if hasattr(self, 'df_pvals_one_sided') else None
        return plots.plot_pvals(
            output_dir=out_dir, 
            pvals_one_sided=pvals_one_sided,
            distribution=self.pval_dist,
            **kwargs
        )
    
    def plot_aberrant_per_sample(self, out_dir: str = None, **kwargs):
        """
        Plot number of aberrant proteins per sample.
        
        Args:
            out_dir: Optional output directory for saving plots. If None, plot is returned but not saved.
            **kwargs: Additional arguments passed to the plotting function (plot_title, fontsize)
            
        Returns:
            plotnine plot object
            
        Example:
            >>> plot = result.plot_aberrant_per_sample()  # Interactive use
            >>> plot.draw()
            >>> result.plot_aberrant_per_sample(out_dir='output/')  # Save plot
        """
        from . import plots
        # Build protrider_summary DataFrame on the fly
        ae_out = self.df_out
        ae_in = self.dataset.data
        raw_in = self.dataset.raw_data
        zscores = self.df_Z
        pvals = self.df_pvals
        pvals_adj = self.df_pvals_adj
        log2fc = self.log2fc
        fc = self.fc
        presence = self.df_presence

        ae_out = (ae_out.reset_index().melt(id_vars='sampleID')
                  .rename(columns={'variable': 'proteinID', 'value': 'PROTEIN_EXPECTED_LOG2INT'}))
        ae_in = (ae_in.reset_index().melt(id_vars='sampleID')
                 .rename(columns={'variable': 'proteinID', 'value': 'PROTEIN_LOG2INT'}))
        raw_in = (raw_in.reset_index().melt(id_vars='sampleID')
                  .rename(columns={'variable': 'proteinID', 'value': 'PROTEIN_INT'}))
        zscores = (zscores.reset_index().melt(id_vars='sampleID')
                   .rename(columns={'variable': 'proteinID', 'value': 'PROTEIN_ZSCORE'}))
        pvals = (pvals.reset_index().melt(id_vars='sampleID')
                 .rename(columns={'variable': 'proteinID', 'value': 'PROTEIN_PVALUE'}))
        pvals_adj = (pvals_adj.reset_index().melt(id_vars='sampleID')
                     .rename(columns={'variable': 'proteinID', 'value': 'PROTEIN_PADJ'}))
        log2fc = (log2fc.reset_index().melt(id_vars='sampleID')
                  .rename(columns={'variable': 'proteinID', 'value': 'PROTEIN_LOG2FC'}))
        fc = (fc.reset_index().melt(id_vars='sampleID')
              .rename(columns={'variable': 'proteinID', 'value': 'PROTEIN_FC'}))

        merge_cols = ['sampleID', 'proteinID']
        protrider_summary = (ae_in.merge(ae_out, on=merge_cols)
                  .merge(raw_in, on=merge_cols)
                  .merge(zscores, on=merge_cols)
                  .merge(pvals, on=merge_cols)
                  .merge(pvals_adj, on=merge_cols)
                  .merge(log2fc, on=merge_cols)
                  .merge(fc, on=merge_cols)
                  ).reset_index(drop=True)

        if presence is not None:
            presence = (presence.reset_index().melt(id_vars='sampleID')
                        .rename(columns={'variable': 'proteinID', 'value': 'pred_presence_probability'}))
            protrider_summary = protrider_summary.merge(presence, on=merge_cols).reset_index(drop=True)

        protrider_summary['PROTEIN_outlier'] = protrider_summary['PROTEIN_PADJ'].apply(
            lambda x: x <= self.outlier_threshold)
        protrider_summary['pvalDistribution'] = self.pval_dist
        
        return plots.plot_aberrant_per_sample(
            output_dir=out_dir,
            protrider_summary=protrider_summary,
            **kwargs
        )
    
    def plot_expected_vs_observed(self, protein_id: str, out_dir: str = None, **kwargs):
        """
        Plot expected vs observed intensities for a specific protein.
        
        Args:
            protein_id: Protein identifier to plot
            out_dir: Optional output directory for saving plots. If None, plot is returned but not saved.
            **kwargs: Additional arguments passed to the plotting function (plot_title, fontsize)
            
        Returns:
            plotnine plot object
            
        Example:
            >>> plot = result.plot_expected_vs_observed('PROT123')  # Interactive use
            >>> plot.draw()
            >>> result.plot_expected_vs_observed('PROT123', out_dir='output/')  # Save plot
        """
        from . import plots
        # Prepare data for plotting - transpose to match expected format
        processed_input = self.dataset.data.T.reset_index()
        processed_input.columns.name = None
        processed_input = processed_input.rename(columns={'sampleID': 'proteinID'})
        
        output_data = self.df_out.T.reset_index()
        output_data.columns.name = None
        output_data = output_data.rename(columns={'sampleID': 'proteinID'})
        
        # Build protrider_summary on the fly (same as plot_aberrant_per_sample)
        ae_out = self.df_out
        ae_in = self.dataset.data
        raw_in = self.dataset.raw_data
        zscores = self.df_Z
        pvals = self.df_pvals
        pvals_adj = self.df_pvals_adj
        log2fc = self.log2fc
        fc = self.fc
        presence = self.df_presence

        ae_out = (ae_out.reset_index().melt(id_vars='sampleID')
                  .rename(columns={'variable': 'proteinID', 'value': 'PROTEIN_EXPECTED_LOG2INT'}))
        ae_in = (ae_in.reset_index().melt(id_vars='sampleID')
                 .rename(columns={'variable': 'proteinID', 'value': 'PROTEIN_LOG2INT'}))
        raw_in = (raw_in.reset_index().melt(id_vars='sampleID')
                  .rename(columns={'variable': 'proteinID', 'value': 'PROTEIN_INT'}))
        zscores = (zscores.reset_index().melt(id_vars='sampleID')
                   .rename(columns={'variable': 'proteinID', 'value': 'PROTEIN_ZSCORE'}))
        pvals = (pvals.reset_index().melt(id_vars='sampleID')
                 .rename(columns={'variable': 'proteinID', 'value': 'PROTEIN_PVALUE'}))
        pvals_adj = (pvals_adj.reset_index().melt(id_vars='sampleID')
                     .rename(columns={'variable': 'proteinID', 'value': 'PROTEIN_PADJ'}))
        log2fc = (log2fc.reset_index().melt(id_vars='sampleID')
                  .rename(columns={'variable': 'proteinID', 'value': 'PROTEIN_LOG2FC'}))
        fc = (fc.reset_index().melt(id_vars='sampleID')
              .rename(columns={'variable': 'proteinID', 'value': 'PROTEIN_FC'}))

        merge_cols = ['sampleID', 'proteinID']
        protrider_summary = (ae_in.merge(ae_out, on=merge_cols)
                  .merge(raw_in, on=merge_cols)
                  .merge(zscores, on=merge_cols)
                  .merge(pvals, on=merge_cols)
                  .merge(pvals_adj, on=merge_cols)
                  .merge(log2fc, on=merge_cols)
                  .merge(fc, on=merge_cols)
                  ).reset_index(drop=True)

        if presence is not None:
            presence = (presence.reset_index().melt(id_vars='sampleID')
                        .rename(columns={'variable': 'proteinID', 'value': 'pred_presence_probability'}))
            protrider_summary = protrider_summary.merge(presence, on=merge_cols).reset_index(drop=True)

        protrider_summary['PROTEIN_outlier'] = protrider_summary['PROTEIN_PADJ'].apply(
            lambda x: x <= self.outlier_threshold)
        protrider_summary['pvalDistribution'] = self.pval_dist
        
        return plots.plot_expected_vs_observed(
            protein_id=protein_id,
            output_dir=out_dir,
            processed_input=processed_input,
            output_data=output_data,
            protrider_summary=protrider_summary,
            **kwargs
        )


def run(config: ProtriderConfig) -> Tuple[Result, ModelInfo, FitParameters, GridSearchResult]:
    """
    Run PROTRIDER protein outlier detection.
    
    Args:
        config: ProtriderConfig object with all configuration parameters including:
                - input_intensities: File path (str)
                  * File format: columns = samples, rows = proteins
                - sample_annotation: File path (str) or None
                  * Format: rows = samples

    Returns:
        Tuple of (Result, ModelInfo, FitParameters, GridSearchResult)
        - Result: Contains all output dataframes (residuals, p-values, z-scores, etc.)
        - ModelInfo: Contains model metadata (q, learning_rate, losses, etc.)

    Examples:
        >>> config = ProtriderConfig(
        ...     out_dir='output',
        ...     input_intensities='data.csv',  # Columns = samples
        ...     sample_annotation='annotations.csv',
        ... )
        >>> result, model_info, fit_params, gs_result = run(config)
    """
    logger.info('Running PROTRIDER')
    input_intensities = config.input_intensities
    sample_annotation = config.sample_annotation

    # 1. Initialize dataset
    logger.info('Initializing dataset')
    dataset = ProtriderDataset(input_intensities=input_intensities,
                               index_col=config.index_col,
                               sa_file=sample_annotation,
                               cov_used=config.cov_used,
                               log_func=config.log_func,
                               maxNA_filter=config.max_allowed_NAs_per_protein,
                               device=config.device_torch, dtype=config.torch_dtype,
                               input_format=config.input_format,
                               likelihood=config.likelihood,
                               normalize=config.normalize)
    if getattr(config, "gene_embedding_path", None) and getattr(config, "impute_neighbours", False):
        from .embedding_arms import knn_graph, impute_neighbours
        _nbr_imp, _w_imp = knn_graph(list(dataset.data.columns), config.gene_embedding_path, int(config.embedding_k))
        impute_neighbours(dataset, _nbr_imp, _w_imp)

    # 2. Determine checkpoint path and try to load existing model
    model = None
    q = None
    frozen_fit_params: Optional[FitParameters] = None
    # Use custom checkpoint path if specified, otherwise default to out_dir/model.pt
    if config.checkpoint_path:
        checkpoint_path = Path(config.checkpoint_path)
    elif config.out_dir:
        checkpoint_path = Path(config.out_dir) / 'model.pt'
    else:
        checkpoint_path = None
    
    model_was_loaded = False
    if checkpoint_path and checkpoint_path.exists():
        logger.info(f'Attempting to load model from {checkpoint_path}')
        model, q, frozen_fit_params = load_model(dataset, str(checkpoint_path), config)
        model_was_loaded = model is not None
        if not model_was_loaded and config.checkpoint_path and not config.autoencoder_training:
            # scoring through a given frozen model: refitting silently on the new input would answer a different question
            raise RuntimeError(f'Could not load the checkpoint {checkpoint_path} for frozen scoring; refusing to refit on the new input')
    
    # 3. If model not loaded, find latent dim and initialize new model
    gs_result = None  # Initialize empty grid search result
    if model is None:
        logger.info('Finding latent dimension')
        q, gs_result = find_latent_dim(dataset, method=config.find_q_method,
                            # Params for grid search method
                            inj_freq=config.inj_freq,
                            inj_mean=config.inj_mean,
                            inj_sd=config.inj_sd,
                            init_wPCA=config.init_pca,
                            n_layers=config.n_layers,
                            h_dim=config.h_dim,
                            n_epochs=config.gs_epochs if config.gs_epochs else config.n_epochs,
                            learning_rate=config.lr,
                            batch_size=config.batch_size,
                            pval_sided=config.pval_sided,
                            pval_dist=config.pval_dist,
                            out_dir=config.out_dir,
                            device=config.device_torch,
                            presence_absence=config.presence_absence,
                            lambda_bce=config.lambda_presence_absence,
                            common_degrees_freedom=config.common_degrees_freedom,
                            n_jobs=config.n_jobs,
                            patience=config.patience,
                            min_delta=config.min_delta
                            )

        logger.info(
            f'Latent dimension found with method {config.find_q_method}: {q}')

        # Init model with found latent dim
        model = init_model(dataset, q,
                           init_wPCA=config.init_pca,
                           n_layer=config.n_layers,
                           h_dim=config.h_dim,
                           device=config.device_torch, dtype=config.torch_dtype,
                           presence_absence=config.presence_absence if config.n_layers == 1 else False,
                           center_input=config.likelihood == "nb" or bool(getattr(config, "center_input", False))
                           )
    else:
        logger.info(f'Using loaded model with q={q}')
    
    if config.likelihood == "nb":
        with torch.no_grad():  # starting dispersions: moments around the initial fit
            X0 = model(dataset.X, dataset.torch_mask, cond=dataset.covariates).detach().cpu().numpy()
        mu0 = np.exp(X0) * np.exp(dataset.log_sf.cpu().numpy())[:, None]
        criterion = NBLoss(init_nb_theta(dataset.raw_data.to_numpy(dtype=float), mu0, dataset.mask)).to(config.device_torch)
    else:
        criterion = MSEBCELoss(
            presence_absence=config.presence_absence, lambda_bce=config.lambda_presence_absence)
    if getattr(config, "gene_embedding_path", None) and float(getattr(config, "decoder_graph_lambda", 0) or 0) > 0 and config.n_layers == 1:
        from .embedding_arms import knn_graph, GraphRegLoss
        _nbr, _w = knn_graph(list(dataset.data.columns), config.gene_embedding_path, int(config.embedding_k))
        criterion = GraphRegLoss(criterion, model, _nbr, _w, float(config.decoder_graph_lambda))
    logger.info('Model:\n%s', model)
    logger.info('Device: %s', config.device_torch)

    # 4. Compute initial loss
    df_out, df_presence, init_loss, init_mse_loss, init_bce_loss = _inference(
        dataset, model, criterion)
    logger.info('Initial loss after model init: %s, mse loss: %s, bce loss: %s', init_loss, init_mse_loss,
                init_bce_loss)
    final_loss = 10**4
    train_losses = []
    
    # 5. Train model if needed (skip only when weights were restored)
    should_train = config.autoencoder_training and not model_was_loaded
    
    if should_train:
        wandb = None
        if config.use_wandb:
            import wandb as _wandb
            wandb = _wandb
            wandb.init(project=config.wandb_project,
                       name=config.wandb_name,
                       config={
                           'latent_dim': q,
                           'n_layers': config.n_layers,
                           'h_dim': config.h_dim,
                           'learning_rate': config.lr,
                           'n_epochs': config.n_epochs,
                           'batch_size': config.batch_size,
                           'presence_absence': config.presence_absence,
                           'lambda_bce': config.lambda_presence_absence
                       })

        logger.info('Fitting model')
        _, _, _, train_losses = train(dataset, model, criterion, n_epochs=config.n_epochs, learning_rate=float(config.lr),
                                      batch_size=config.batch_size, wandb=wandb, patience=config.patience, min_delta=config.min_delta)
        df_out, df_presence, final_loss, final_mse_loss, final_bce_loss = _inference(
            dataset, model, criterion)
        logger.info('Final loss: %s, mse loss: %s, bce loss: %s',
                    final_loss, final_mse_loss, final_bce_loss)
        
        # Weights-only save here; null is written after fit_residuals below.
        if checkpoint_path:
            save_model(model, str(checkpoint_path), q, fit_params=frozen_fit_params)
            if config.use_wandb:
                wandb.log_model(str(checkpoint_path), 'protrider_model')
        
        if config.use_wandb:
            wandb.finish()
    else:
        if model_was_loaded:
            logger.info('Skipping training - using loaded model from checkpoint')
        final_loss = init_loss

    # 6. Compute residuals, pvals, zscores
    logger.info('Computing statistics')
    df_res = dataset.data - df_out  # log data - pred data

    nb_extra = None
    if config.likelihood == "nb":
        fit_params = None  # the NB test refits theta per gene on the fitted means; nothing to freeze
        pvals, Z, pvals_one_sided, nb_extra = _nb_statistics(dataset, df_out, config.pval_sided)
    else:
        use_frozen = (
            not config.refit_null
            and frozen_fit_params is not None
            and np.array_equal(np.asarray(frozen_fit_params.genes), np.asarray(df_res.columns))
        )
        if use_frozen:
            logger.info(
                'Using frozen residual null from checkpoint (refit_null=False; %d proteins)',
                len(frozen_fit_params.genes),
            )
            fit_params = frozen_fit_params
        else:
            if not config.refit_null and frozen_fit_params is None:
                logger.warning(
                    'refit_null=False but checkpoint has no fit_params; refitting null on current cohort'
                )
            elif (
                not config.refit_null
                and frozen_fit_params is not None
                and not np.array_equal(np.asarray(frozen_fit_params.genes), np.asarray(df_res.columns))
            ):
                logger.warning(
                    'refit_null=False but checkpoint protein order differs from cohort; refitting null'
                )
            fit_params = fit_residuals(
                df_res,
                dis=config.pval_dist,
                n_jobs=config.n_jobs,
                use_common_df=config.common_degrees_freedom,
            )
            # Persist null into the checkpoint so a later refit_null=False run can reuse it.
            if checkpoint_path and (should_train or frozen_fit_params is None):
                save_model(model, str(checkpoint_path), q, fit_params=fit_params)

        pvals, Z = get_pvals(df_res.values,
                             fit_params=fit_params,
                             how=config.pval_sided,
                             dis=config.pval_dist, n_jobs=config.n_jobs)
        pvals_one_sided, _ = get_pvals(df_res.values,
                                       fit_params=fit_params,
                                       how='left',
                                       dis=config.pval_dist, n_jobs=config.n_jobs)

    pvals_adj = adjust_pvals(pvals, method=config.pval_adj)
    robust = None
    if config.robust_fit:
        if nb_extra is None:
            fit_params_r = fit_residuals(df_res, dis=config.pval_dist, n_jobs=config.n_jobs,
                                         use_common_df=config.common_degrees_freedom, robust=True, trim_z=config.robust_trim_z)
            pvals_r, _ = get_pvals(df_res.values, fit_params=fit_params_r, how=config.pval_sided, dis=config.pval_dist, n_jobs=config.n_jobs)
        else:  # NB: dispersion refitted without the gross outliers (robust z of the log2 fold change)
            counts = dataset.raw_data.to_numpy(dtype=float)
            mask = np.asarray(dataset.mask)
            mask_r = mask | robust_outlier_mask(nb_extra['l2fc'], config.robust_trim_z)
            theta_r = fit_nb_theta_ml(counts, nb_extra['mu'], mask_r)
            pvals_r = get_pvals_nb(counts, nb_extra['mu'], theta_r, mask, config.pval_sided)
        robust = (pvals_r, adjust_pvals(pvals_r, method=config.pval_adj))
    latent_space = None
    if config.export_latent_space:
        latent_space = extract_latent_space(dataset, model, q)
    patient_similarity = None
    if config.export_patient_similarity and latent_space is not None:
        patient_similarity = compute_patient_similarity(latent_space.samples)
    elif config.export_patient_similarity and latent_space is None:
        logger.warning("Skipping patient similarity: latent space not available")
    result = _format_results(dataset=dataset, df_out=df_out, df_res=df_res, df_presence=df_presence,
                             pvals=pvals, Z=Z, pvals_one_sided=pvals_one_sided, pvals_adj=pvals_adj,
                             pseudocount=config.pseudocount, outlier_threshold=config.outlier_threshold,
                             base_fn=config.base_fn, pval_dist=config.pval_dist,
                             latent_space=latent_space,
                             patient_similarity=patient_similarity, nb_extra=nb_extra, robust=robust)
    if config.export_cooutlier_patient_similarity:
        result.cooutlier_similarity = compute_cooutlier_similarity(
            result.df_Z,
            z_threshold=config.z_threshold,
            min_anomalies=config.cooutlier_min_anomalies,
            max_clusters=config.cooutlier_max_clusters,
            min_samples_for_clustering=config.cooutlier_min_samples_for_clustering,
            random_state=config.seed if config.seed is not None else 42,
        )
    result.fit_params = fit_params
    result.q = int(np.asarray(q))
    result.run_info = dict(likelihood=config.likelihood, dtype=getattr(config, "dtype", None), seed=config.seed, n_samples=int(result.df_Z.shape[0]), log_func_name=config.log_func_name)
    model_info = ModelInfo(q=np.array(q), learning_rate=np.array(config.lr),
                           n_epochs=np.array(config.n_epochs), test_loss=np.array(final_loss),
                           train_losses=np.array(train_losses))
    return result, model_info, fit_params, gs_result


def _nb_statistics(dataset, df_out, how='two-sided'):
    """NB test of the raw counts on the fitted means (likelihood='nb'): p-values (two-sided, left), z = log2 fold change / gene SD, and the means."""
    counts = dataset.raw_data.to_numpy(dtype=float)
    mask = np.asarray(dataset.mask)
    mu = np.exp(df_out.to_numpy()) * np.asarray(dataset.size_factors, dtype=float)[:, None]
    theta = fit_nb_theta_ml(counts, mu, mask)
    pvals = get_pvals_nb(counts, mu, theta, mask, how)
    pvals_one_sided = get_pvals_nb(counts, mu, theta, mask, 'left')
    l2fc = np.log2((np.where(mask, np.nan, counts) + 1.0) / (mu + 1.0))
    sd = np.nan_to_num(np.nanstd(l2fc, axis=0), nan=1e-6)
    Z = l2fc / np.where(sd >= 1e-6, sd, 1e-6)
    return pvals, Z, pvals_one_sided, {'mu': mu, 'l2fc': l2fc, 'theta': theta}


def _inference(dataset: Union[ProtriderDataset, ProtriderSubset], model: ProtriderAutoencoder, criterion: MSEBCELoss):
    X_out = model(dataset.X, dataset.torch_mask, cond=dataset.covariates)

    loss, mse_loss, bce_loss = criterion(
        X_out, dataset.X, dataset.torch_mask, *dataset.nb_extras(), detached=True)
    df_presence = None
    if model.presence_absence:
        presence_hat = torch.sigmoid(X_out[1])  # Predicted presence (0–1)
        X_out = X_out[0]  # Predicted intensities

        df_presence = pd.DataFrame(presence_hat.detach().cpu().numpy())
        df_presence.columns = dataset.data.columns
        df_presence.index = dataset.data.index

    df_out = pd.DataFrame(X_out.detach().cpu().numpy())
    df_out.columns = dataset.data.columns
    df_out.index = dataset.data.index

    return df_out, df_presence, loss, mse_loss, bce_loss


def _format_results(df_out, df_res, df_presence, pvals, Z, pvals_one_sided, pvals_adj, dataset, pseudocount, outlier_threshold, base_fn, pval_dist, latent_space=None, patient_similarity=None, nb_extra=None, robust=None):
    # Store as df
    df_pvals_adj = pd.DataFrame(pvals_adj)
    df_pvals_adj.columns = dataset.data.columns
    df_pvals_adj.index = dataset.data.index

    # Store as df
    df_pvals = pd.DataFrame(pvals)
    df_pvals.columns = dataset.data.columns
    df_pvals.index = dataset.data.index

    df_Z = pd.DataFrame(Z)
    df_Z.columns = dataset.data.columns
    df_Z.index = dataset.data.index

    df_pvals_one_sided = pd.DataFrame(pvals_one_sided)
    df_pvals_one_sided.columns = dataset.data.columns
    df_pvals_one_sided.index = dataset.data.index

    pseudocount = pseudocount  # 0.01
    df_expected_counts = None
    if nb_extra is not None:  # likelihood='nb': OUTRIDER-style log2 fold change of the counts over the fitted means
        pval_dist = 'nb'
        log2fc = pd.DataFrame(nb_extra['l2fc'], index=dataset.data.index, columns=dataset.data.columns)
        fc = 2.0 ** log2fc
        df_expected_counts = pd.DataFrame(nb_extra['mu'], index=dataset.data.index, columns=dataset.data.columns)
    else:
        log2fc = np.log2(base_fn(dataset.data) + pseudocount) - \
            np.log2(base_fn(df_out) + pseudocount)
        fc = (base_fn(dataset.data) + pseudocount) / \
            (base_fn(df_out) + pseudocount)

    outs_per_sample = np.sum(df_pvals_adj.values <= outlier_threshold, axis=1)
    n_out_median = np.nanmedian(outs_per_sample)
    n_out_max = np.nanmax(outs_per_sample)
    n_out_total = np.nansum(outs_per_sample)
    logger.info(
        f'Finished computing pvalues. No. outliers per sample in median: {n_out_median}')

    logger.info(
        f'Finished computing pvalues. No. outliers per sample in median: {np.nanmedian(outs_per_sample)}')

    df_norm = df_norm_int = df_pvals_robust = df_pvals_adj_robust = None
    if nb_extra is None:
        # observed minus what the model explains (mix / covariates / latent factors), back on the protein's own level
        df_norm = dataset.data - df_out + dataset.data.mean(axis=0)
        if base_fn is not None:
            df_norm_int = base_fn(df_norm)
    if robust is not None:
        df_pvals_robust = pd.DataFrame(robust[0], index=dataset.data.index, columns=dataset.data.columns)
        df_pvals_adj_robust = pd.DataFrame(robust[1], index=dataset.data.index, columns=dataset.data.columns)

    return Result(dataset=dataset, df_out=df_out, df_res=df_res, df_presence=df_presence, df_pvals=df_pvals, df_Z=df_Z,
                  df_pvals_one_sided=df_pvals_one_sided, df_pvals_adj=df_pvals_adj, log2fc=log2fc, fc=fc, n_out_median=n_out_median, n_out_max=n_out_max,
                  n_out_total=n_out_total, pval_dist=pval_dist, outlier_threshold=outlier_threshold,
                  latent_space=latent_space, patient_similarity=patient_similarity, df_expected_counts=df_expected_counts,
                  df_norm=df_norm, df_norm_int=df_norm_int, df_pvals_robust=df_pvals_robust, df_pvals_adj_robust=df_pvals_adj_robust)
