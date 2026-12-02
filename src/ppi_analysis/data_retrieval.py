
"""Data retrieval utilities for the STRING database."""

from io import StringIO
import logging

import pandas as pd
import requests


logger = logging.getLogger(__name__)

STRING_API_URL = "https://version-12-5.string-db.org/api"
STRING_CALLER_IDENTITY = "ppi_network_analysis"
DEFAULT_TIMEOUT = 30


def map_proteins_to_string(
    protein_ids: list[str],
    species: int = 9606,
    timeout: int = DEFAULT_TIMEOUT,
) -> tuple[pd.DataFrame, list[str]]:
    """Map protein identifiers to STRING identifiers.

    Parameters
    ----------
    protein_ids : list[str]
        List of protein identifiers, preferably Gene Symbols.
    species : int, default=9606
        NCBI taxonomy identifier of the organism.
    timeout : int, default=30
        Maximum waiting time for the API response, in seconds.

    Returns
    -------
    tuple[pandas.DataFrame, list[str]]
        A DataFrame containing the mapped proteins and a list
        of identifiers that STRING could not recognize.

        The DataFrame contains:
        - input_protein
        - string_id
        - preferred_name
        - taxon_id
        - annotation

    Raises
    ------
    TypeError
        If the input types are invalid.
    ValueError
        If the input list is empty or contains invalid identifiers,
        or if species or timeout are invalid.
    RuntimeError
        If the STRING API request fails or returns an invalid response.
    """
    if not isinstance(protein_ids, list):
        raise TypeError("protein_ids must be a list of strings.")

    if not protein_ids:
        raise ValueError("The protein list cannot be empty.")

    if isinstance(species, bool) or not isinstance(species, int):
        raise TypeError("species must be an integer.")

    if species <= 0:
        raise ValueError("species must be a positive integer.")

    if isinstance(timeout, bool) or not isinstance(timeout, int):
        raise TypeError("timeout must be an integer.")

    if timeout <= 0:
        raise ValueError("timeout must be a positive integer.")

    # Validate and clean protein identifiers.
    cleaned_ids = []

    for protein_id in protein_ids:
        if not isinstance(protein_id, str):
            raise TypeError("All protein identifiers must be strings.")

        protein_id = protein_id.strip()

        if not protein_id:
            raise ValueError(
                "Protein identifiers cannot contain empty strings."
            )

        cleaned_ids.append(protein_id)

    # Remove duplicates while preserving the original order.
    cleaned_ids = list(dict.fromkeys(cleaned_ids))

    endpoint = f"{STRING_API_URL}/tsv/get_string_ids"

    parameters = {
        "identifiers": "\r".join(cleaned_ids),
        "species": species,
        "echo_query": 1,
        "caller_identity": STRING_CALLER_IDENTITY,
    }

    logger.info(
        "Mapping %d protein identifiers to STRING (species: %d).",
        len(cleaned_ids),
        species,
    )

    try:
        response = requests.post(
            endpoint,
            data=parameters,
            timeout=timeout,
        )

        # STRING returns HTTP 404 if none of the identifiers
        # can be resolved.
        if response.status_code == 404:
            logger.warning(
                "STRING could not recognize any submitted protein."
            )

            empty_mapping = pd.DataFrame(
                columns=[
                    "input_protein",
                    "string_id",
                    "preferred_name",
                    "taxon_id",
                    "annotation",
                ]
            )

            return empty_mapping, cleaned_ids

        response.raise_for_status()

    except requests.exceptions.RequestException as error:
        raise RuntimeError(
            "Failed to retrieve protein mappings from STRING."
        ) from error

    if not response.text.strip():
        raise RuntimeError(
            "STRING returned an empty response."
        )

    # Parse the TSV response.
    try:
        raw_mapping = pd.read_csv(
            StringIO(response.text),
            sep="\t",
            dtype="string",
        )
    except pd.errors.ParserError as error:
        raise RuntimeError(
            "Could not parse the STRING mapping response."
        ) from error

    required_columns = {
        "queryItem",
        "stringId",
        "preferredName",
        "ncbiTaxonId",
        "annotation",
    }

    missing_columns = required_columns - set(raw_mapping.columns)

    if missing_columns:
        raise RuntimeError(
            "STRING response is missing expected columns: "
            f"{sorted(missing_columns)}"
        )

    # Rename STRING columns to the project's standard names.
    mapping = raw_mapping.rename(
        columns={
            "queryItem": "input_protein",
            "stringId": "string_id",
            "preferredName": "preferred_name",
            "ncbiTaxonId": "taxon_id",
        }
    )

    mapping = mapping[
        [
            "input_protein",
            "string_id",
            "preferred_name",
            "taxon_id",
            "annotation",
        ]
    ].copy()

    # Check that returned mappings belong to the requested organism.
    mapping = mapping.loc[
        mapping["taxon_id"] == str(species)
    ].copy()

    # Identify proteins that STRING did not map.
    mapped_ids = set(mapping["input_protein"].dropna())

    unmapped_proteins = [
        protein_id
        for protein_id in cleaned_ids
        if protein_id not in mapped_ids
    ]

    logger.info(
        "STRING mapping completed: %d mapped, %d unmapped.",
        len(mapped_ids),
        len(unmapped_proteins),
    )

    if unmapped_proteins:
        logger.warning(
            "Unrecognized protein identifiers: %s",
            unmapped_proteins,
        )

    return mapping.reset_index(drop=True), unmapped_proteins
