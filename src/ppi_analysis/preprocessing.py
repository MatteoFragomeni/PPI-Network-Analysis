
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



def preprocess_interactions(
    raw_interactions: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Validate, clean and deduplicate PPI interaction data.

    Protein pairs are treated as undirected interactions. Duplicate
    interactions are aggregated using the maximum available score.

    Parameters
    ----------
    raw_interactions : pandas.DataFrame
        Standardized interaction table containing protein identifiers,
        STRING identifiers and combined scores.

    Returns
    -------
    tuple[pandas.DataFrame, dict[str, int]]
        A cleaned interaction DataFrame and a dictionary summarizing
        the preprocessing operations.

    Raises
    ------
    TypeError
        If the input is not a pandas DataFrame.
    ValueError
        If required columns are missing, STRING identifiers are
        inconsistent, or no valid interactions remain.
    """
    if not isinstance(raw_interactions, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    required_columns = {
        "protein_a",
        "protein_b",
        "string_id_a",
        "string_id_b",
        "combined_score",
    }

    missing_columns = required_columns - set(raw_interactions.columns)

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if raw_interactions.empty:
        raise ValueError("The input interaction table is empty.")

    # Work on a copy to preserve the original DataFrame.
    data = raw_interactions.copy(deep=True)

    report = {
        "input_rows": len(data),
        "invalid_identifiers": 0,
        "invalid_scores": 0,
        "self_interactions": 0,
        "duplicate_rows_removed": 0,
        "output_rows": 0,
    }

    # Clean identifier columns.
    identifier_columns = [
        "protein_a",
        "protein_b",
        "string_id_a",
        "string_id_b",
    ]

    for column in identifier_columns:
        data[column] = data[column].astype("string").str.strip()

    # Remove rows with missing or empty identifiers.
    valid_identifiers = (
        data[identifier_columns].notna().all(axis=1)
        & data[identifier_columns].ne("").all(axis=1)
    )

    report["invalid_identifiers"] = int((~valid_identifiers).sum())
    data = data.loc[valid_identifiers].copy()

    if data.empty:
        raise ValueError(
            "No valid interactions remain after identifier validation."
        )

    # Validate combined scores.
    data["combined_score"] = pd.to_numeric(
        data["combined_score"],
        errors="coerce",
    )

    valid_scores = data["combined_score"].between(0, 1000)

    report["invalid_scores"] = int((~valid_scores).sum())
    data = data.loc[valid_scores].copy()

    if data.empty:
        raise ValueError(
            "No valid interactions remain after score validation."
        )

    # Validate optional evidence scores.
    evidence_columns = [
        "experimental",
        "database",
        "textmining",
        "coexpression",
        "neighborhood",
        "fusion",
        "cooccurrence",
    ]

    for column in evidence_columns:
        if column in data.columns:
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce",
            )

    # Remove self-interactions.
    self_interactions = data["protein_a"] == data["protein_b"]

    report["self_interactions"] = int(self_interactions.sum())
    data = data.loc[~self_interactions].copy()

    if data.empty:
        raise ValueError(
            "No valid interactions remain after removing self-interactions."
        )

    # Check that each Gene Symbol maps consistently to one STRING ID.
    protein_mapping = pd.concat(
        [
            data[["protein_a", "string_id_a"]].rename(
                columns={
                    "protein_a": "protein",
                    "string_id_a": "string_id",
                }
            ),
            data[["protein_b", "string_id_b"]].rename(
                columns={
                    "protein_b": "protein",
                    "string_id_b": "string_id",
                }
            ),
        ],
        ignore_index=True,
    )

    mapping_counts = protein_mapping.groupby("protein")[
        "string_id"
    ].nunique()

    ambiguous_proteins = mapping_counts[mapping_counts > 1]

    if not ambiguous_proteins.empty:
        raise ValueError(
            "Inconsistent STRING IDs found for Gene Symbols: "
            f"{ambiguous_proteins.index.tolist()}"
        )

    # Standardize undirected pairs.
    reverse_order = data["protein_a"] > data["protein_b"]

    for column_a, column_b in [
        ("protein_a", "protein_b"),
        ("string_id_a", "string_id_b"),
    ]:
        temporary = data.loc[reverse_order, column_a].copy()

        data.loc[reverse_order, column_a] = data.loc[
            reverse_order, column_b
        ]

        data.loc[reverse_order, column_b] = temporary

    # Aggregate duplicate interactions.
    aggregation_rules = {
        "string_id_a": "first",
        "string_id_b": "first",
        "combined_score": "max",
    }

    for column in evidence_columns:
        if column in data.columns:
            aggregation_rules[column] = "max"

    
    grouped = data.groupby(
        ["protein_a", "protein_b"],
        sort=True,
    )

    cleaned_data = grouped.agg(aggregation_rules).reset_index()

    # Record how many original rows contributed to each interaction.
    duplicate_counts = (
        grouped.size()
        .rename("duplicate_count")
        .reset_index()
    )

    cleaned_data = cleaned_data.merge(
        duplicate_counts,
        on=["protein_a", "protein_b"],
        how="left",
        validate="one_to_one",
    )

    report["duplicate_rows_removed"] = (
        len(data) - len(cleaned_data)
    )

    report["output_rows"] = len(cleaned_data)

    # Keep a predictable column order.
    standard_columns = [
        "protein_a",
        "protein_b",
        "string_id_a",
        "string_id_b",
        "combined_score",
    ]

    optional_columns = [
        column
        for column in evidence_columns
        if column in cleaned_data.columns
    ]

    cleaned_data = cleaned_data[
        standard_columns + optional_columns + ["duplicate_count"]
    ]

    logger.info(
        "Interaction preprocessing completed: %d input rows, "
        "%d output rows.",
        report["input_rows"],
        report["output_rows"],
    )

    return cleaned_data.reset_index(drop=True), report

