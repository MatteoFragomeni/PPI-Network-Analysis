
"""Data retrieval utilities for the STRING database."""

from io import StringIO
import logging

import pandas as pd
import requests


logger = logging.getLogger(__name__)

STRING_API_URL = "https://version-12-5.string-db.org/api"
STRING_CALLER_IDENTITY = "ppi_network_analysis"
DEFAULT_TIMEOUT = 30
STRING_NETWORK_COLUMNS = [
    "protein_a",
    "protein_b",
    "string_id_a",
    "string_id_b",
    "preferred_name_a",
    "preferred_name_b",
    "combined_score",
    "neighborhood",
    "fusion",
    "phylogenetic_profile",
    "coexpression",
    "experimental",
    "database",
    "textmining",
]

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

    # Reject mappings where STRING returned a different protein name.
    valid_mapping = (
        mapping["input_protein"].str.casefold()
        == mapping["preferred_name"].str.casefold()
    )

    mismatched = mapping.loc[~valid_mapping]

    if not mismatched.empty:
        logger.warning(
            "STRING returned mismatched protein names. "
            "These mappings will be rejected:\n%s",
            mismatched[
                ["input_protein", "preferred_name"]
            ].to_string(index=False),
        )

    mapping = mapping.loc[valid_mapping].copy()

    # Identify proteins that STRING did not map correctly.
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
            "Unrecognized or mismatched protein identifiers: %s",
            unmapped_proteins,
        )

    return mapping.reset_index(drop=True), unmapped_proteins





def fetch_string_network(
    mapping: pd.DataFrame,
    species: int = 9606,
    network_type: str = "functional",
    add_nodes: int = 0,
    timeout: int = DEFAULT_TIMEOUT,
) -> pd.DataFrame:
    """Retrieve protein-protein interactions from STRING.

    Parameters
    ----------
    mapping : pandas.DataFrame
        Protein mapping table returned by map_proteins_to_string().
        It must contain input_protein, string_id and taxon_id.
    species : int, default=9606
        NCBI taxonomy identifier of the organism.
    network_type : str, default="functional"
        Type of network to retrieve: "functional" or "physical".
    add_nodes : int, default=0
        Number of additional proteins to add to the network.
    timeout : int, default=30
        Maximum waiting time for the API response, in seconds.

    Returns
    -------
    pandas.DataFrame
        Standardized interaction table compatible with
        preprocess_interactions().

    Raises
    ------
    TypeError
        If input types are invalid.
    ValueError
        If input data or parameters are invalid.
    RuntimeError
        If the STRING API request fails or returns an invalid response.
    """
    if not isinstance(mapping, pd.DataFrame):
        raise TypeError("mapping must be a pandas DataFrame.")

    required_mapping_columns = {
        "input_protein",
        "string_id",
        "taxon_id",
    }

    missing_columns = required_mapping_columns - set(mapping.columns)

    if missing_columns:
        raise ValueError(
            "Mapping is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if mapping.empty:
        raise ValueError("The mapping table cannot be empty.")

    if isinstance(species, bool) or not isinstance(species, int):
        raise TypeError("species must be an integer.")

    if species <= 0:
        raise ValueError("species must be a positive integer.")

    if not isinstance(network_type, str):
        raise TypeError("network_type must be a string.")

    if network_type not in {"functional", "physical"}:
        raise ValueError(
            "network_type must be 'functional' or 'physical'."
        )

    if isinstance(add_nodes, bool) or not isinstance(add_nodes, int):
        raise TypeError("add_nodes must be an integer.")

    if add_nodes < 0:
        raise ValueError("add_nodes cannot be negative.")

    if isinstance(timeout, bool) or not isinstance(timeout, int):
        raise TypeError("timeout must be an integer.")

    if timeout <= 0:
        raise ValueError("timeout must be a positive integer.")

    # Validate mapping identifiers and organism.
    mapping_data = mapping[
        ["input_protein", "string_id", "taxon_id"]
    ].copy()

    for column in mapping_data.columns:
        mapping_data[column] = (
            mapping_data[column].astype("string").str.strip()
        )

    if mapping_data.isna().any().any():
        raise ValueError("Mapping contains missing values.")

    if mapping_data.eq("").any().any():
        raise ValueError("Mapping contains empty values.")

    if not mapping_data["taxon_id"].eq(str(species)).all():
        raise ValueError(
            "Mapping contains proteins from a different organism."
        )

    # A STRING identifier must not refer to conflicting input names.
    ambiguous_ids = (
        mapping_data.groupby("string_id")["input_protein"].nunique()
    )

    if (ambiguous_ids > 1).any():
        raise ValueError(
            "Multiple input proteins map to the same STRING identifier."
        )

    mapping_data = mapping_data.drop_duplicates(
        subset="string_id"
    )

    # Associate each input STRING identifier with its original Gene Symbol.
    seed_names = dict(
        zip(
            mapping_data["string_id"],
            mapping_data["input_protein"],
        )
    )

    endpoint = f"{STRING_API_URL}/tsv/network"

    parameters = {
        "identifiers": "\r".join(mapping_data["string_id"].tolist()),
        "species": species,
        "network_type": network_type,
        "add_nodes": add_nodes,
        "required_score": 0,
        "caller_identity": STRING_CALLER_IDENTITY,
    }

    logger.info(
        "Requesting STRING %s network for %d proteins "
        "(add_nodes=%d).",
        network_type,
        len(seed_names),
        add_nodes,
    )

    try:
        response = requests.post(
            endpoint,
            data=parameters,
            timeout=timeout,
        )

        if response.status_code == 404:
            logger.warning("No interactions found in STRING.")
            return pd.DataFrame(columns=STRING_NETWORK_COLUMNS)

        response.raise_for_status()

    except requests.exceptions.RequestException as error:
        raise RuntimeError(
            "Failed to retrieve the STRING interaction network."
        ) from error

    if not response.text.strip():
        raise RuntimeError(
            "STRING returned an empty network response."
        )

    # Parse the TSV response.
    try:
        raw_network = pd.read_csv(
            StringIO(response.text),
            sep="\t",
            dtype="string",
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise RuntimeError(
            "Could not parse the STRING network response."
        ) from error

    required_response_columns = {
        "stringId_A",
        "stringId_B",
        "preferredName_A",
        "preferredName_B",
        "ncbiTaxonId",
        "score",
    }

    missing_response_columns = (
        required_response_columns - set(raw_network.columns)
    )

    if missing_response_columns:
        raise RuntimeError(
            "STRING response is missing expected columns: "
            f"{sorted(missing_response_columns)}"
        )

    if not raw_network["ncbiTaxonId"].eq(str(species)).all():
        raise RuntimeError(
            "STRING returned interactions from an unexpected organism."
        )

    # Map STRING identifiers to original input names when possible.
    # Additional interactors retain STRING's preferred protein names.
    protein_a = raw_network["stringId_A"].map(seed_names)
    protein_b = raw_network["stringId_B"].map(seed_names)

    protein_a = protein_a.fillna(raw_network["preferredName_A"])
    protein_b = protein_b.fillna(raw_network["preferredName_B"])

    # Standardize the STRING response to the project's column names.
    network = pd.DataFrame(
        {
            "protein_a": protein_a,
            "protein_b": protein_b,
            "string_id_a": raw_network["stringId_A"],
            "string_id_b": raw_network["stringId_B"],
            "preferred_name_a": raw_network["preferredName_A"],
            "preferred_name_b": raw_network["preferredName_B"],
            "combined_score": raw_network["score"],
        }
    )

    evidence_columns = {
        "nscore": "neighborhood",
        "fscore": "fusion",
        "pscore": "phylogenetic_profile",
        "ascore": "coexpression",
        "escore": "experimental",
        "dscore": "database",
        "tscore": "textmining",
    }

    for string_column, project_column in evidence_columns.items():
        if string_column in raw_network.columns:
            network[project_column] = raw_network[string_column]
        else:
            network[project_column] = pd.NA

    # Convert STRING scores from the 0-1 scale to the 0-1000 scale.
    score_columns = [
        "combined_score",
        "neighborhood",
        "fusion",
        "phylogenetic_profile",
        "coexpression",
        "experimental",
        "database",
        "textmining",
    ]

    for column in score_columns:
        numeric_scores = pd.to_numeric(
            network[column],
            errors="coerce",
        )

        # Combined scores are mandatory; evidence scores may be missing.
        if column == "combined_score" and numeric_scores.isna().any():
            raise RuntimeError(
                "STRING returned invalid combined scores."
            )

        invalid_scores = (
            numeric_scores.notna()
            & ~numeric_scores.between(0, 1)
        )

        if invalid_scores.any():
            raise RuntimeError(
                f"STRING returned invalid values for {column}."
            )

        network[column] = (
            (numeric_scores * 1000)
            .round()
            .astype("Int64")
        )

    # Check that all interaction endpoints have usable identifiers.
    identifier_columns = [
        "protein_a",
        "protein_b",
        "string_id_a",
        "string_id_b",
    ]

    for column in identifier_columns:
        network[column] = network[column].astype("string").str.strip()

    if network[identifier_columns].isna().any().any():
        raise RuntimeError(
            "STRING returned interactions with missing protein identifiers."
        )

    if network[identifier_columns].eq("").any().any():
        raise RuntimeError(
            "STRING returned interactions with empty protein identifiers."
        )

    logger.info(
        "STRING network retrieval completed: %d interactions retrieved.",
        len(network),
    )

    return network.reset_index(drop=True)



def retrieve_ppi_network(
    protein_ids: list[str],
    species: int = 9606,
    network_type: str = "functional",
    add_nodes: int = 0,
    timeout: int = DEFAULT_TIMEOUT,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Map input proteins to STRING and retrieve their PPI network.

    This function coordinates protein identifier mapping and network
    retrieval. If no input proteins can be mapped, it returns an empty
    network DataFrame without making a network request.

    Parameters
    ----------
    protein_ids : list[str]
        Gene symbols to map and retrieve.
    species : int, default=9606
        NCBI taxonomy identifier of the organism.
    network_type : str, default="functional"
        STRING network type: "functional" or "physical".
    add_nodes : int, default=0
        Number of additional interactors to retrieve.
    timeout : int, default=DEFAULT_TIMEOUT
        HTTP request timeout in seconds.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, list[str]]
        A tuple containing:
        - mapping: input proteins mapped to STRING identifiers.
        - network: retrieved protein-protein interactions.
        - unmapped: input proteins that could not be mapped.

    Raises
    ------
    ValueError
        If the input parameters are invalid.
    RuntimeError
        If a STRING API request fails.
    """
    mapping, unmapped = map_proteins_to_string(
        protein_ids=protein_ids,
        species=species,
        timeout=timeout,
    )

    if mapping.empty:
        logger.warning(
            "No input proteins could be mapped to STRING. "
            "Network retrieval was skipped."
        )

        empty_network = pd.DataFrame(
            columns=STRING_NETWORK_COLUMNS
        )

        return mapping, empty_network, unmapped

    network = fetch_string_network(
        mapping=mapping,
        species=species,
        network_type=network_type,
        add_nodes=add_nodes,
        timeout=timeout,
    )

    logger.info(
        "STRING retrieval completed: %d mapped proteins, "
        "%d interactions, %d unmapped proteins.",
        len(mapping),
        len(network),
        len(unmapped),
    )

    return mapping, network, unmapped