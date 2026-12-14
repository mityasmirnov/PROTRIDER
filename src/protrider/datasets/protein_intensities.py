from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
import copy
from pydeseq2.preprocessing import deseq2_norm
import logging

logger = logging.getLogger(__name__)

def read_protein_intensities(input_intensities: str, index_col: str, input_format: str = "proteins_as_rows") -> pd.DataFrame:
    """Read protein intensities from a file.
    
    Args:
        input_intensities: Path to file (CSV, TSV, or Parquet)
        index_col: Name of the index column containing protein IDs
        input_format: Format of the input file:
                     - "proteins_as_rows": proteins are rows, samples are columns (default)
                     - "proteins_as_columns": samples are rows, proteins are columns
    
    Returns:
        pd.DataFrame: Protein intensities with samples as rows and proteins as columns
    """
    file_extension = Path(input_intensities).suffix
    if file_extension == '.csv':
        data = pd.read_csv(input_intensities).set_index(index_col)
    elif file_extension == '.tsv':
        data = pd.read_csv(input_intensities,
                           sep='\t').set_index(index_col)
    elif file_extension == '.parquet':
        data = pd.read_parquet(input_intensities, engine='fastparquet').set_index(index_col)
    else:
        raise ValueError(f"Unsupported file type: {file_extension}")
    
    # Transpose if needed to get samples as rows, proteins as columns
    if input_format == "proteins_as_rows":
        data = data.T
        data.index.names = ['sampleID']
        data.columns.name = 'proteinID'
    elif input_format == "proteins_as_columns":
        # Already in the correct format, just set names
        data.index.name = 'sampleID'
        data.columns.name = 'proteinID'
    else:
        raise ValueError(f"Invalid input_format: {input_format}. Must be 'proteins_as_rows' or 'proteins_as_columns'")
    
    logger.info(f'Finished reading raw data with shape: {data.shape} (samples x proteins)')

    return data

def preprocess_counts(data, maxNA_filter):
    """Preprocess a matrix of raw counts (samples x genes) for the negative-binomial likelihood.

    Zeros are observations (unlike intensities); NaN is missing. Genes with more than ``maxNA_filter`` missing are dropped. Size factors are the
    median of ratios (pydeseq2). The autoencoder input is log((k + 1) / s).

    Returns:
        tuple: log((k + 1) / s) input, filtered raw counts, size factors (np.ndarray, one per sample)
    """
    filtered = np.mean(np.isnan(data), axis=0)
    data = data.loc[:, filtered <= maxNA_filter]
    logger.info(f"Filtering out {int(np.sum(filtered > maxNA_filter))} genes with too many missing values. New shape: {data.shape}")
    raw = data.copy()
    _, sf = deseq2_norm(raw.fillna(0))
    sf = np.asarray(sf, dtype=float).reshape(-1)
    if not np.all(np.isfinite(sf)) or np.any(sf <= 0):
        logger.warning("Median-of-ratios size factors failed (no gene with all counts > 0?); using total-count size factors")
        tot = raw.fillna(0).sum(axis=1).to_numpy(float)
        sf = tot / np.exp(np.mean(np.log(tot)))
    log_data = np.log((raw + 1.0).div(sf, axis=0))
    return log_data, raw, sf


def preprocess_protein_intensities(data, log_func, maxNA_filter, normalize=True):
    """Preprocess protein intensities data.

    Args:
        data (pd.DataFrame): Input protein intensities data.
        log_func (callable): Function to apply log transformation.
        maxNA_filter (float): Maximum allowed proportion of NA values.
        normalize (bool): Whether to apply DESeq2 size-factor normalization
            before log transformation. Only applies when
            ``log_func`` is not None.

    Returns:
        tuple: Processed protein intensities, filtered (no NAs) raw data, and size factors.
    """

    raw_data = None
    size_factors = None
    processed_data = data
    if log_func is not None:
        # replace 0 with NaN (for proteomics intensities)
        processed_data.replace(0, np.nan, inplace=True)

        # filter out proteins with too many NaNs
        filtered = np.mean(np.isnan(processed_data), axis=0)
        filtered_data = (processed_data.T[filtered <= maxNA_filter]).T
        logger.info(
            f"Filtering out {np.sum(filtered > maxNA_filter)} proteins with too many missing values. New shape: {data.shape}")
        raw_data = copy.deepcopy(processed_data)  ## for storing output

        if normalize:
            # normalize data with deseq2
            deseq_out, size_factors = deseq2_norm(filtered_data.replace(np.nan, 0,
                                                                    inplace=False))
            ### check that deseq2 worked, otherwise ignore
            if deseq_out.isna().sum().sum() == 0:
                processed_data = deseq_out
                processed_data.replace(0, np.nan, inplace=True)
            else:
                size_factors = None
        else:
            logger.info("Skipping DESeq2 size-factor normalization.")
            processed_data = filtered_data

        # log data
        processed_data = log_func(processed_data)
    else:
        # filter out proteins with too many NaNs
        filtered = np.mean(np.isnan(processed_data), axis=0)
        processed_data = (processed_data.T[filtered <= maxNA_filter]).T
        logger.info(
            f"Filtering out {np.sum(filtered > maxNA_filter)} proteins with too many missing values. New shape: {processed_data.shape}")
        raw_data = copy.deepcopy(processed_data)  ## for storing output

    return processed_data, raw_data, size_factors