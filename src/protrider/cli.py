from collections import defaultdict

import numpy as np
import yaml
from pathlib import Path
import click
import torch
import logging

from .pipeline import run as run_pipeline
from .config import load_config
from . import plots

logger = logging.getLogger(__name__)


@click.group()
def cli() -> None:
    """# PROTRIDER

    PROTRIDER is a package for calling protein outliers on mass spectrometry data

    Links:
    - Publication: FIXME
    - Official code repository: https://github.com/gagneurlab/PROTRIDER

    """
    pass


@cli.group(chain=True)
@click.option(
    "--config",
    help="Configuration file containing PROTRIDER custom options",
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    '--plot_title',
    type=str,
    default="",
    help="Title of the plots"
)
@click.pass_context
def plot(ctx, config: str, plot_title: str = ""):
    """
    Plot the results of a PROTRIDER run.
    """
    if config is None:
        click.echo('No config file provided. Exiting.')
        return

    config = yaml.load(open(config), Loader=yaml.FullLoader)
    config = defaultdict(lambda: None, config)
    if config['verbose']:
        logging.basicConfig(
            level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', )
    else:
        logging.basicConfig(
            level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', )

    out_dir = config['out_dir']
    if Path(out_dir).is_dir() is False:
        click.echo(f'Output directory {out_dir} does not exist. Exiting.')
        return

    ctx.obj = config
    ctx.obj['plot_title'] = plot_title


@plot.command('all')
@click.pass_context
def plot_all(ctx):
    """
    Plot all results for a PROTRIDER run.
    """
    if ctx.obj is None:
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info("plotting all plots")
    plots.plot_pvals(out_dir, ctx.obj['pval_dist'], plot_title)
    plots.plot_aberrant_per_sample(out_dir, plot_title)
    plots.plot_encoding_dim(out_dir, ctx.obj['find_q_method'], plot_title)
    plots.plot_training_loss(out_dir, plot_title)
    plots.plot_correlation_heatmap(
        out_dir, ctx.obj['sample_annotation'], plot_title, None)
    plots.plot_patient_similarity(out_dir, plot_title)
    plots.plot_patient_latent_pca(out_dir, plot_title)
    plots.plot_patient_latent_umap(out_dir, plot_title)
    plots.plot_patient_latent_tsne(out_dir, plot_title)
    plots.plot_cooutlier_patient_similarity(out_dir, plot_title)
    plots.plot_cooutlier_patient_pca(out_dir, plot_title)
    plots.plot_cooutlier_patient_umap(out_dir, plot_title)
    plots.plot_cooutlier_patient_tsne(out_dir, plot_title)
    plots.plot_volcano(out_dir, plot_title=plot_title)
    plots.plot_intensity_rank(out_dir, plot_title=plot_title)
    plots.plot_gene_sample_heatmap(out_dir, plot_title=plot_title)
    plots.plot_cv_before_after(out_dir, plot_title=plot_title)


@plot.command('pvals')
@click.pass_context
def plot_pvals(ctx):
    """
    Plot pvalue plots for a PROTRIDER run.
    """
    if ctx.obj is None:
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info("plotting pvalue plots")
    plots.plot_pvals(out_dir, ctx.obj['pval_dist'], plot_title)


@plot.command('aberrant_per_sample')
@click.pass_context
def plot_aberrant_per_sample(ctx):
    """
    Plot number of aberrant proteins per sample for a PROTRIDER run.
    """
    if ctx.obj is None:
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info("plotting number of aberrant proteins per sample")
    plots.plot_aberrant_per_sample(out_dir, plot_title)


@plot.command('encoding_dim')
@click.pass_context
def plot_encoding_dim(ctx):
    """
    Plot encoding dimension search plot for a PROTRIDER run.
    """
    if ctx.obj is None:
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info("plotting encoding dimension search plot")
    plots.plot_encoding_dim(out_dir, ctx.obj['find_q_method'], plot_title)


@plot.command('training_loss')
@click.pass_context
def plot_training_loss(ctx):
    """
    Plot training loss history for a PROTRIDER run.
    """
    if ctx.obj is None:
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info("plotting training loss")
    plots.plot_training_loss(out_dir, plot_title)


@plot.command('expected_vs_observed')
@click.option(
    '--protein_id',
    type=str,
    help="Id of the protein to plot"
)
@click.pass_context
def plot_expected_vs_observed(ctx, protein_id: str):
    """
    Plot expected vs observed protein intensity for a PROTRIDER run.
    """
    if ctx.obj is None:
        return
    if protein_id is None:
        click.echo(
            'No protein_id provided for expected vs observed plot. Exiting.')
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info(
        f"plotting expected vs observed protein intensitiy for protein {protein_id}")
    plots.plot_expected_vs_observed(out_dir, protein_id, plot_title)


@plot.command('correlation_heatmap')
@click.option(
    '--covariate',
    type=str,
    help="Name of the covariate to color the samples by"
)
@click.pass_context
def plot_correlation_heatmap(ctx, covariate: str):
    """
    Plot correlation heatmap for a PROTRIDER run.
    """
    if ctx.obj is None:
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info("plotting correlation heatmap")
    plots.plot_correlation_heatmap(
        out_dir, ctx.obj['sample_annotation'], plot_title, covariate_name=covariate)


@plot.command('patient_similarity')
@click.pass_context
def plot_patient_similarity(ctx):
    """
    Plot patient/sample similarity heatmap from latent embeddings.
    """
    if ctx.obj is None:
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info("plotting patient similarity heatmap")
    plots.plot_patient_similarity(out_dir, plot_title)


@plot.command('patient_latent_pca')
@click.pass_context
def plot_patient_latent_pca(ctx):
    """
    Plot PCA projection of latent embeddings colored by subpopulation.
    """
    if ctx.obj is None:
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info("plotting patient latent PCA")
    plots.plot_patient_latent_pca(out_dir, plot_title)


@plot.command('patient_latent_umap')
@click.pass_context
def plot_patient_latent_umap(ctx):
    """
    Plot UMAP projection of latent embeddings colored by subpopulation.
    """
    if ctx.obj is None:
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info("plotting patient latent UMAP")
    plots.plot_patient_latent_umap(out_dir, plot_title)


@plot.command('patient_latent_tsne')
@click.pass_context
def plot_patient_latent_tsne(ctx):
    """
    Plot t-SNE projection of latent embeddings colored by subpopulation.
    """
    if ctx.obj is None:
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info("plotting patient latent t-SNE")
    plots.plot_patient_latent_tsne(out_dir, plot_title)


@plot.command('cooutlier_patient_similarity')
@click.pass_context
def plot_cooutlier_patient_similarity(ctx):
    """
    Plot co-outlier patient similarity heatmap from directional Jaccard scores.
    """
    if ctx.obj is None:
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info("plotting co-outlier patient similarity heatmap")
    plots.plot_cooutlier_patient_similarity(out_dir, plot_title)


@plot.command('cooutlier_patient_pca')
@click.pass_context
def plot_cooutlier_patient_pca(ctx):
    """
    Plot PCA-like projection of co-outlier profiles colored by subpopulation.
    """
    if ctx.obj is None:
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info("plotting co-outlier patient PCA")
    plots.plot_cooutlier_patient_pca(out_dir, plot_title)


@plot.command('cooutlier_patient_umap')
@click.pass_context
def plot_cooutlier_patient_umap(ctx):
    """
    Plot UMAP projection of co-outlier similarity colored by subpopulation.
    """
    if ctx.obj is None:
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info("plotting co-outlier patient UMAP")
    plots.plot_cooutlier_patient_umap(out_dir, plot_title)


@plot.command('cooutlier_patient_tsne')
@click.pass_context
def plot_cooutlier_patient_tsne(ctx):
    """
    Plot t-SNE projection of co-outlier similarity colored by subpopulation.
    """
    if ctx.obj is None:
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info("plotting co-outlier patient t-SNE")
    plots.plot_cooutlier_patient_tsne(out_dir, plot_title)


@plot.command('volcano')
@click.option(
    '--sample_id',
    type=str,
    default=None,
    help="Sample ID for the volcano plot (default: first outlier sample)",
)
@click.option(
    '--y_metric',
    type=click.Choice(['pvalue', 'zscore'], case_sensitive=False),
    default='pvalue',
    help="Y-axis metric: pvalue (-log10) or zscore (|Z|)",
)
@click.pass_context
def plot_volcano(ctx, sample_id: str, y_metric: str):
    """
    Plot volcano (effect vs p/z) for one sample — OUTRIDER plotVolcano analogue.
    """
    if ctx.obj is None:
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info("plotting volcano for sample %s", sample_id or "(default)")
    plots.plot_volcano(
        out_dir,
        sample_id=sample_id,
        plot_title=plot_title,
        y_metric=y_metric.lower(),
    )


@plot.command('intensity_rank')
@click.option(
    '--protein_id',
    type=str,
    default=None,
    help="Protein ID for the intensity rank plot (default: first outlier protein)",
)
@click.pass_context
def plot_intensity_rank(ctx, protein_id: str):
    """
    Plot intensity rank for one protein — OUTRIDER plotExpressionRank analogue.
    """
    if ctx.obj is None:
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info("plotting intensity rank for protein %s", protein_id or "(default)")
    plots.plot_intensity_rank(
        out_dir, protein_id=protein_id, plot_title=plot_title
    )


@plot.command('gene_sample_heatmap')
@click.option(
    '--n_proteins',
    type=int,
    default=50,
    help="Number of highest-CV proteins to include",
)
@click.pass_context
def plot_gene_sample_heatmap(ctx, n_proteins: int):
    """
    Plot protein×sample heatmaps (raw + AE-normalized).
    """
    if ctx.obj is None:
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info("plotting gene-sample heatmaps (n_proteins=%s)", n_proteins)
    plots.plot_gene_sample_heatmap(
        out_dir, plot_title=plot_title, n_proteins=n_proteins
    )


@plot.command('cv_before_after')
@click.pass_context
def plot_cv_before_after(ctx):
    """
    Plot coefficient of variation before vs after AE (OUTRIDER BCV analogue).
    """
    if ctx.obj is None:
        return
    out_dir = ctx.obj['out_dir']
    plot_title = ctx.obj['plot_title']
    logger.info("plotting CV before/after AE")
    plots.plot_cv_before_after(out_dir, plot_title=plot_title)


@cli.command('run')
@click.option(
    "--config",
    help="Configuration file containing PROTRIDER custom options",
    type=click.Path(exists=True, dir_okay=False),
)
@click.option("--confidence-intervals", "confidence_intervals", is_flag=True, default=None,
              help="Add cohort-stability median / q025 / q975 of z, p, padj, log2FC, FC to protrider_summary.csv (runs cohort stability).")
@click.option("--robust-fit", "robust", is_flag=True, default=None,
              help="Also report p-values / padj from a robust fit of the same null distribution (PROTEIN_PVALUE_ROBUST, PROTEIN_PADJ_ROBUST).")
def run_cli(config: str, confidence_intervals: bool = None, robust: bool = None):
    """Run the PROTRIDER pipeline.
    """
    run(config, confidence_intervals=confidence_intervals, robust=robust)


def run(config_path: str, confidence_intervals: bool = None, robust: bool = None):
    """Run the PROTRIDER pipeline. The two flags override the config keys of the same meaning when given."""
    if config_path is None:
        click.echo('No config file provided. Exiting.')
        return

    # Load and validate config using ProtriderConfig dataclass
    config = load_config(config_path)
    from dataclasses import replace as _replace
    if robust:
        config = _replace(config, robust_fit=True)
    if confidence_intervals:
        config = _replace(config, confidence_intervals=True)
    if config.confidence_intervals and not config.cohort_stability:
        config = _replace(config, cohort_stability=True)

    out_dir = config.out_dir
    if out_dir is None:
        click.echo('Output directory has not been specified in the config. Exiting.')
        return
    
    if config.verbose:
        logging.basicConfig(
            level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', )
    else:
        logging.basicConfig(
            level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', )

    logger.info('Starting protrider')
    logger.info("Config:\n%s", yaml.dump(config.as_dict(), default_flow_style=False))

    path = Path(config.out_dir)
    path.mkdir(parents=True, exist_ok=True)

    # Log function and base function are now computed in config.__post_init__
    if config.log_func is None:
        logger.warning(
            'No log function passed for preprocessing. \nAssuming data is already log transformed.')

    if (config.find_q_method == 'OHT') and config.cov_used:
        logger.warning('OHT has not been evaluated with covariates yet')

    if (config.find_q_method == 'OHT') and config.presence_absence:
        logger.warning(
            'OHT has not been evaluated on presence/absence analysis yet')

    if config.seed is not None:
        logger.info('Setting random seed: %s', config.seed)
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

    # Run PROTRIDER - all inputs are in config
    result, model_info, fit_parameters, gs_results = run_pipeline(config)

    # Save results
    # Save wide format (individual CSV files)
    result.save(config.out_dir, format="wide")
    # Save long format summary
    result.save(config.out_dir, format="long", include_all=config.report_all)
    # Save model information
    model_info.save(config.out_dir)
    # Save config
    config.save(config.out_dir)
    # Save fit parameters (none for likelihood nb)
    if fit_parameters is not None:
        fit_parameters.to_csv(config.out_dir)
    # Save grid search results if available
    if gs_results is not None:
        gs_results.to_csv(config.out_dir)

    bs_summary = None
    if config.cohort_stability:
        from protrider.stability import run_cohort_stability

        # Full-cohort baseline must include all pairs, not only outliers.
        baseline_long = result.to_long_df(include_all=True)
        logger.info("Starting cohort stability analysis (subsampling)...")
        bs_summary = run_cohort_stability(config, baseline_long)
        if bs_summary is not None:
            out_bs = Path(config.out_dir) / "protrider_summary_bs.csv"
            bs_summary.to_csv(out_bs, index=False)
            logger.info(
                "Wrote cohort stability summary shape %s to %s",
                bs_summary.shape,
                out_bs,
            )
            if config.confidence_intervals:
                from protrider.stability import merge_confidence_intervals

                long_df = result.to_long_df(include_all=config.report_all)
                merged = merge_confidence_intervals(long_df, bs_summary)
                out_p = Path(config.out_dir) / "protrider_summary.csv"
                merged.to_csv(out_p, index=False)
                logger.info("Rewrote %s with confidence intervals, shape %s", out_p, merged.shape)
        elif config.confidence_intervals:
            logger.warning("confidence_intervals requested but cohort stability was skipped; no intervals written")

    if config.full_output:
        out_f = Path(config.out_dir) / "protrider_full.parquet"
        full = result.save_full(str(out_f), ci=bs_summary if config.confidence_intervals else None)
        logger.info("Wrote the full cell table %s, shape %s", out_f, full.shape)

if __name__ == '__main__':
    cli(obj={})
