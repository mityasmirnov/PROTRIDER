"""Configuration loading utilities."""
import logging
import os
import yaml
import torch
from pathlib import Path
from typing import Union, Callable
from dataclasses import dataclass, field
from typing import Optional, List, Literal
import numpy as np

logger = logging.getLogger(__name__)

@dataclass
class ProtriderConfig:
    """Configuration for PROTRIDER pipeline.
    
    Matrix Format Requirements:
    ---------------------------
    input_intensities: File path (str)
        - File format: columns = samples, rows = proteins
    
    sample_annotation: File path (str) or None
        - Format: rows = samples
    """
    
    # I/O paths
    input_intensities: str  # File path only
    input_format: Literal["proteins_as_rows", "proteins_as_columns"] = "proteins_as_rows"
    index_col: str = "protein_ID"
    out_dir: Optional[str] = None  # File path or None
    sample_annotation: Optional[str] = None  # File path or None
    
    # Preprocessing params
    max_allowed_NAs_per_protein: float = 0.3
    log_func_name: Optional[Literal["log", "log2", "log10"]] = "log"
    # Whether to apply DESeq2 size-factor normalization before log transformation.
    normalize: bool = True
    
    # Computed fields (set in __post_init__)
    log_func: Optional[Callable] = field(init=False, repr=False, default=None)
    base_fn: Callable = field(init=False, repr=False, default=None)
    device_torch: torch.device = field(init=False, repr=False, default=None)
    torch_dtype: torch.dtype = field(init=False, repr=False, default=torch.float64)
    
    # Covariates
    cov_used: Optional[List[str]] = None
    
    # Reproducibility
    seed: Optional[int] = 42
    
    # Grid search outlier injection params
    inj_freq: float = 1e-3
    inj_mean: float = 3
    inj_sd: float = 1.6
    gs_epochs: int = None
    
    # Model params
    autoencoder_training: bool = True
    n_layers: int = 1
    n_epochs: int = 100
    lr: float = 1e-4
    batch_size: Optional[int] = None
    find_q_method: Union[str, int] = "OHT"  # "OHT", "gs", or an integer
    init_pca: bool = True
    h_dim: Optional[int] = None
    patience: int = 50
    min_delta: float = 1e-4
    
    # Presence absence modelling
    presence_absence: bool = False
    lambda_presence_absence: float = 0.5

    # Wandb logging
    use_wandb: bool = False
    wandb_project: Optional[str] = "protrider"
    wandb_name: Optional[str] = None
    
    # Statistical params
    pval_dist: Literal["gaussian", "t"] = "t"
    # "nb": the input is a matrix of raw counts (RNA-seq style, zeros are observations); the autoencoder is fitted with a negative-binomial
    # likelihood (one dispersion per gene) and outliers are scored with the NB test on the fitted means (an OUTRIDER-style caller). p-values
    # then come from the NB test, so pval_dist does not apply. "gaussian" (default) is the log-intensity / MSE model of PROTRIDER.
    likelihood: Literal["gaussian", "nb"] = "gaussian"
    pval_adj: Literal["by", "bh"] = "by"
    pval_sided: Literal["two-sided", "left", "right"] = "two-sided"
    pseudocount: float = 0.01
    common_degrees_freedom: bool = True  # whether to use common degrees of freedom; more stable for small datasets
    
    # Reporting params
    outlier_threshold: float = 0.1
    report_all: bool = True
    
    # Runtime params
    verbose: bool = False
    # "gpu" = cuda when available else cpu (unchanged default); "auto" = cuda > mps > cpu; "mps" = Apple GPU (float32 only, unverified without a Mac)
    device: Literal["gpu", "cpu", "auto", "mps"] = "gpu"
    # "float32" (default since 2026-12-07, chosen after a non-inferiority benchmark: same calls, |dz| <= 0.03) or "float64" (the former default;
    # always used for likelihood="nb", whose dispersion fit needs it)
    dtype: Literal["float64", "float32"] = "float32"
    n_jobs: int = -1  # Number of parallel jobs, -1 means using all processors
    
    # Model checkpoint path for saving/loading trained models
    # If None: train from scratch and save to out_dir/model.pt
    # If path exists: load model from this path and skip training
    # If path doesn't exist: train and save to this path
    checkpoint_path: Optional[str] = None

    # When False and the checkpoint stores fit_params, score with that frozen
    # residual null instead of calling fit_residuals() on the current cohort
    # (inductive scoring of new samples). Default True keeps legacy behaviour.
    refit_null: bool = True

    # Robust distribution fit: refit the same null distribution (gaussian / t residuals, or the NB dispersion
    # for likelihood='nb') without the cells a median / MAD standardisation puts beyond +-robust_trim_z, and
    # report PROTEIN_PVALUE_ROBUST / PROTEIN_PADJ_ROBUST next to the primary ones; only p and padj change.
    robust_fit: bool = False
    robust_trim_z: float = 4.0

    # Confidence intervals: fold the cohort-stability median / q025 / q975 of z, p, padj,
    # log2FC and FC (and the outlier call rate) into protrider_summary.csv. Implies cohort_stability.
    confidence_intervals: bool = False

    # Full cell table (Result.save_full): every cell with residual, null, detection, call flags and, when confidence_intervals is on,
    # the subsampling CIs and the stable-call class; written to <out_dir>/protrider_full.parquet + .columns.json.
    full_output: bool = False

    # Centre the encoder input by the protein means for the Gaussian likelihood too (always on for NB). On by default since 2026-12-11
    # (paired evaluation, 5 x 80 % subsamples of a 10-plex and a joint 10/11-plex cohort: same causal detection, 17-23 % fewer calls,
    # calls shared by TMT mix-mates 22 % -> 7 % in the joint cohort, rare-variant enrichment not lower). Set False to reproduce older fits.
    center_input: bool = True

    # Cohort stability analysis (subsampling; not classical bootstrap)
    cohort_stability: bool = False
    cohort_stability_n_runs: int = 100
    cohort_stability_min_runs: int = 30
    cohort_stability_max_runtime_min: Optional[float] = None
    cohort_stability_drop_fraction: float = 0.1
    cohort_stability_min_samples: int = 30
    cohort_stability_seed: Optional[int] = None
    cohort_stability_require_oht: bool = True
    cohort_stability_save_iteration_files: bool = False
    # Stratified subsampling: name of a sample-annotation column (e.g. the TMT mix or batch). Each subsample then drops the same share of samples
    # within every stratum (largest-remainder allocation, at least one sample kept per stratum), so every batch stays represented.
    # None = simple random subsampling (default).
    cohort_stability_strata: Optional[str] = None
    # Gene-embedding options (evaluation, off by default): a parquet with gene_key (Ensembl gene number) and e0..eN columns.
    gene_embedding_path: Optional[str] = None
    embedding_k: int = 10
    impute_neighbours: bool = False          # encoder input of missing cells from measured embedding neighbours
    decoder_graph_lambda: float = 0.0        # decoder graph penalty on the embedding kNN graph

    # Optional exports (disabled in cohort stability iterations for speed)
    export_latent_space: bool = True
    export_patient_similarity: bool = True

    # Co-outlier patient stratification
    export_cooutlier_patient_similarity: bool = True
    z_threshold: float = 3.0
    cooutlier_min_anomalies: int = 1
    cooutlier_max_clusters: int = 10
    cooutlier_min_samples_for_clustering: int = 4
    
    def __post_init__(self):
        """Validate configuration after initialization and set computed fields."""
        self.find_q_method = _coerce_find_q_method(self.find_q_method)

        # Validation
        if self.max_allowed_NAs_per_protein < 0 or self.max_allowed_NAs_per_protein > 1:
            raise ValueError("max_allowed_NAs_per_protein must be between 0 and 1")
        
        if self.n_layers < 1:
            raise ValueError("n_layers must be at least 1")
        
        if self.n_epochs < 1:
            raise ValueError("n_epochs must be at least 1")
        
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        
        if self.outlier_threshold < 0 or self.outlier_threshold > 1:
            raise ValueError("outlier_threshold must be between 0 and 1")
        
        if self.find_q_method not in ["OHT", "gs", "bs"] and not self.find_q_method.isdigit():
            raise ValueError("find_q_method must be 'OHT', 'gs', 'bs' or an integer string")
        
        if self.likelihood == "nb":
            if self.find_q_method not in ("OHT",) and not self.find_q_method.isdigit():
                raise ValueError("likelihood='nb' supports find_q_method 'OHT' or a fixed integer (the 'gs' / 'bs' searches inject outliers on the log scale)")
            if self.presence_absence:
                raise ValueError("likelihood='nb' does not support presence_absence")
        if self.presence_absence and self.n_layers != 1:
            import warnings
            warnings.warn("Presence absence modeling is only validated with n_layers=1")

        if self.cohort_stability_n_runs < 1:
            raise ValueError("cohort_stability_n_runs must be at least 1")
        if self.cohort_stability_min_runs < 1:
            raise ValueError("cohort_stability_min_runs must be at least 1")
        if self.cohort_stability_min_runs > self.cohort_stability_n_runs:
            raise ValueError(
                "cohort_stability_min_runs must be <= cohort_stability_n_runs"
            )
        if not (0 < self.cohort_stability_drop_fraction < 1):
            raise ValueError(
                "cohort_stability_drop_fraction must be between 0 and 1 (exclusive)"
            )
        if self.cohort_stability_min_samples < 2:
            raise ValueError("cohort_stability_min_samples must be at least 2")
        if (
            self.cohort_stability_max_runtime_min is not None
            and self.cohort_stability_max_runtime_min <= 0
        ):
            raise ValueError(
                "cohort_stability_max_runtime_min must be None or positive"
            )
        if (
            self.cohort_stability
            and self.cohort_stability_require_oht
            and self.find_q_method != "OHT"
        ):
            raise ValueError(
                "cohort_stability requires find_q_method='OHT' when "
                "cohort_stability_require_oht is True"
            )

        if self.z_threshold <= 0:
            raise ValueError("z_threshold must be positive")
        if self.cooutlier_min_anomalies < 0:
            raise ValueError("cooutlier_min_anomalies must be >= 0")
        if self.cooutlier_max_clusters < 2:
            raise ValueError("cooutlier_max_clusters must be >= 2")
        if self.cooutlier_min_samples_for_clustering < 2:
            raise ValueError("cooutlier_min_samples_for_clustering must be >= 2")
        
        # Set log_func and base_fn based on log_func_name
        if self.log_func_name == "log2":
            self.log_func = np.log2
            self.base_fn = lambda x: 2 ** x
        elif self.log_func_name == "log10":
            self.log_func = np.log10
            self.base_fn = lambda x: 10 ** x
        elif self.log_func_name == "log":
            self.log_func = np.log
            self.base_fn = np.exp
        elif self.log_func_name is None:
            self.log_func = None
            self.base_fn = np.exp
        else:
            raise ValueError(f"Log func {self.log_func_name} not supported.")
        
        # Set PyTorch device
        has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        if self.device == "auto":
            name = "cuda" if torch.cuda.is_available() else ("mps" if has_mps else "cpu")
        elif self.device == "mps":
            name = "mps" if has_mps else "cpu"
        else:
            name = "cuda" if (torch.cuda.is_available() and self.device == "gpu") else "cpu"
        if name == "mps":
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # unsupported ops fall back to the cpu
            if self.dtype != "float32":
                logger.warning("MPS has no float64: using float32")
                self.dtype = "float32"
            if self.likelihood == "nb":
                raise ValueError("likelihood='nb' needs float64 and is not supported on mps; use device='cpu' or 'gpu'")
        if self.likelihood == "nb" and self.dtype == "float32" and name != "mps":
            self.dtype = "float64"  # the NB dispersion fit needs float64
        self.device_torch = torch.device(name)
        self.torch_dtype = torch.float32 if self.dtype == "float32" else torch.float64
    
    def save(self, out_dir: Union[str, Path]) -> None:
        """
        Save configuration to a YAML file.
        
        Only serializable fields (those with init=True) are saved.
        Computed fields like log_func, base_fn, and device_torch are excluded.
        
        Args:
            out_dir: Output directory path where config.yaml will be saved
        """
        import logging
        
        logger = logging.getLogger(__name__)
        out_dir = Path(out_dir)
        out_p = out_dir / 'config.yaml'
        
        # Only save fields that are part of __init__ (exclude computed fields)
        config_dict = self.as_dict()
        
        with open(out_p, 'w') as f:
            yaml.safe_dump(config_dict, f)
        
        logger.info(f"Saved run config to {out_p}")

    def as_dict(self) -> dict:
        """
        Convert the ProtriderConfig dataclass to a dictionary,
        excluding non-serializable fields.
        
        Returns:
            dict: Dictionary representation of the configuration
        """
        import dataclasses
        
        return {
            f.name: getattr(self, f.name)
            for f in dataclasses.fields(self)
            if f.init  # Only include fields that are initialized (excludes computed fields)
        }


def load_config(config_path: Union[str, Path]) -> ProtriderConfig:
    """
    Load PROTRIDER configuration from a YAML file.
    
    Args:
        config_path: Path to the YAML configuration file
        
    Returns:
        ProtriderConfig object with validated configuration
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If configuration is invalid
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    if config_dict is None:
        raise ValueError(f"Empty configuration file: {config_path}")
    
    config_dict = _normalize_config_dict(config_dict)
    
    # Convert to ProtriderConfig, which will validate the fields
    try:
        config = ProtriderConfig(**config_dict)
    except TypeError as e:
        raise ValueError(f"Invalid configuration: {e}")
    
    return config


def _coerce_int(value, field_name: str) -> int:
    """Coerce YAML scalars like 30.0 or \"30\" to int for range() and dataclass fields."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, got boolean")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        raise ValueError(f"{field_name} must be a whole number, got {value}")
    if isinstance(value, str):
        as_float = float(value)
        if as_float.is_integer():
            return int(as_float)
        raise ValueError(f"{field_name} must be a whole number, got {value!r}")
    raise TypeError(f"{field_name} must be int-like, got {type(value).__name__}")


def _coerce_find_q_method(value) -> str:
    """Normalize fixed latent dimensions to the string form used by the pipeline."""
    if isinstance(value, bool):
        raise ValueError("find_q_method must be 'OHT', 'gs', 'bs' or an integer")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        raise ValueError("find_q_method must be 'OHT', 'gs', 'bs' or an integer")
    if isinstance(value, str):
        normalized = value.strip()
        if normalized in {"OHT", "gs", "bs"} or normalized.isdigit():
            return normalized
    raise ValueError("find_q_method must be 'OHT', 'gs', 'bs' or an integer")


def _normalize_config_dict(config_dict: dict) -> dict:
    """Normalize types after yaml.safe_load (strings, floats-as-ints, yes/no booleans)."""
    # YAML may load scientific notation as strings depending on the parser/version.
    _float_keys = (
        'lr',
        'inj_freq',
        'inj_mean',
        'inj_sd',
        'min_delta',
        'lambda_presence_absence',
        'pseudocount',
        'outlier_threshold',
        'max_allowed_NAs_per_protein',
        'cohort_stability_drop_fraction',
        'robust_trim_z',
        'cohort_stability_max_runtime_min',
        'z_threshold',
    )
    for key in _float_keys:
        if key in config_dict and isinstance(config_dict[key], str):
            config_dict[key] = float(config_dict[key])

    _int_keys = (
        "seed",
        "gs_epochs",
        "n_layers",
        "n_epochs",
        "patience",
        "batch_size",
        "h_dim",
        "n_jobs",
        "cohort_stability_n_runs",
        "cohort_stability_min_runs",
        "cohort_stability_min_samples",
        "cohort_stability_seed",
        "cooutlier_min_anomalies",
        "cooutlier_max_clusters",
        "cooutlier_min_samples_for_clustering",
    )
    for key in _int_keys:
        if key in config_dict and config_dict[key] is not None:
            config_dict[key] = _coerce_int(config_dict[key], key)

    if "find_q_method" in config_dict and config_dict["find_q_method"] is not None:
        config_dict["find_q_method"] = _coerce_find_q_method(
            config_dict["find_q_method"]
        )

    _bool_keys = (
        "autoencoder_training",
        "init_pca",
        "presence_absence",
        "common_degrees_freedom",
        "report_all",
        "verbose",
        "use_wandb",
        "robust_fit",
        "confidence_intervals",
        "full_output",
        "center_input",
        "cohort_stability",
        "cohort_stability_require_oht",
        "cohort_stability_save_iteration_files",
        "export_latent_space",
        "impute_neighbours",
        "export_patient_similarity",
        "export_cooutlier_patient_similarity",
    )
    for key in _bool_keys:
        if key in config_dict and config_dict[key] is not None:
            config_dict[key] = _coerce_bool(config_dict[key], key)

    return config_dict


def _coerce_bool(value, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    if isinstance(value, float) and value in {0.0, 1.0}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1", "on"}:
            return True
        if normalized in {"false", "no", "0", "off"}:
            return False
    raise ValueError(f"{field_name} must be a boolean, got {value!r}")
