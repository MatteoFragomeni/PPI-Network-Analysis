
"""Input reading and preprocessing utilities."""

import logging
from pathlib import Path

import pandas as pd


logger = logging.getLogger(__name__)


def read_protein_list(file_path: str | Path) -> list[str]:
    """Read and validate a protein list from a CSV or TSV file.

    The input file must contain a column named 'protein_id'.

    Parameters
    ----------
    file_path : str or pathlib.Path
        Path to the CSV or TSV input file.

    Returns
    -------
    list[str]
        Ordered list of unique, non-empty protein identifiers.

    Raises
    ------
    FileNotFoundError
        If the input file does not exist.
    ValueError
        If the file format or structure is invalid, or if no valid
        protein identifiers are found.
    """
    path = Path(file_path)

    # Check that the input path exists and points to a file.
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    if not path.is_file():
        raise ValueError(f"Input path is not a file: {path}")

    # Determine the delimiter from the file extension.
    suffix = path.suffix.lower()

    if suffix == ".csv":
        separator = ","
    elif suffix == ".tsv":
        separator = "\t"
    else:
        raise ValueError(
            "Unsupported file format. Please provide a CSV or TSV file."
        )

    # Read all identifiers as strings, preserving their original case.
    try:
        data = pd.read_csv(
            path,
            sep=separator,
            dtype="string",
            encoding="utf-8-sig",
            keep_default_na=False,
        )
    except pd.errors.EmptyDataError as error:
        raise ValueError("The input file is empty.") from error

    # Check that the required column is present.
    if "protein_id" not in data.columns:
        raise ValueError(
            "The input file must contain a column named 'protein_id'. "
            f"Found columns: {data.columns.tolist()}"
        )

    # Remove leading/trailing whitespace and empty identifiers.
    protein_ids = data["protein_id"].str.strip()
    protein_ids = protein_ids[protein_ids != ""]

    # Check that at least one valid identifier remains.
    if protein_ids.empty:
        raise ValueError(
            "No valid protein identifiers were found in the input file."
        )

    # Remove duplicated identifiers while preserving their original order.
    duplicate_count = int(protein_ids.duplicated().sum())

    if duplicate_count > 0:
        logger.warning(
            "Removed %d duplicated protein identifier(s).",
            duplicate_count,
        )

    protein_ids = protein_ids.drop_duplicates()

    return protein_ids.tolist()
