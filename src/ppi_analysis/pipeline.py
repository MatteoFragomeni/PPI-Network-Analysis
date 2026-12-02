
"""Main data-processing pipeline for PPI network analysis."""

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .data_retrieval import DEFAULT_TIMEOUT, retrieve_ppi_network
from .preprocessing import (
    filter_interactions,
    preprocess_interactions,
    read_protein_list,
)

logger = logging.getLogger(__name__)


def run_data_pipeline(
    protein_file: str | Path,
    species: int = 9606,
    network_type: str = "functional",
    confidence_threshold: float = 700,
    add_nodes: int = 0,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Execute the complete PPI data retrieval and preprocessing workflow.

    Parameters
    ----------
    protein_file : str or pathlib.Path
        CSV or TSV file containing the input protein identifiers.
    species : int, default=9606
        NCBI taxonomy identifier of the organism.
    network_type : str, default="functional"
        STRING network type: "functional" or "physical".
    confidence_threshold : float, default=700
        Minimum STRING combined score required to retain an interaction.
    add_nodes : int, default=0
        Number of additional interactors to retrieve from STRING.
    timeout : int, default=DEFAULT_TIMEOUT
        HTTP request timeout in seconds.

    Returns
    -------
    dict
        Dictionary containing input proteins, mapping results,
        interaction tables, evidence records and processing reports.
    """
    logger.info("Starting PPI data pipeline.")

    # Step 1: Read and validate input protein identifiers.
    protein_ids = read_protein_list(protein_file)

    logger.info(
        "Input protein list loaded: %d unique proteins.",
        len(protein_ids),
    )

    # Step 2: Map proteins and retrieve STRING interactions.
    mapping, raw_interactions, unmapped = retrieve_ppi_network(
        protein_ids=protein_ids,
        species=species,
        network_type=network_type,
        add_nodes=add_nodes,
        timeout=timeout,
    )

    mapping_report = {
        "input_proteins": len(protein_ids),
        "mapped_proteins": len(mapping),
        "unmapped_proteins": len(unmapped),
        "retrieved_interactions": len(raw_interactions),
    }

    # Step 3: Clean interactions and preserve original evidence records.
    (
        cleaned_interactions,
        evidence_table,
        preprocessing_report,
    ) = preprocess_interactions(raw_interactions)

    # Step 4: Apply the confidence threshold.
    filtered_interactions, filtering_report = filter_interactions(
        cleaned_interactions,
        threshold=confidence_threshold,
    )

    logger.info(
        "PPI data pipeline completed: %d proteins, "
        "%d mapped, %d filtered interactions.",
        len(protein_ids),
        len(mapping),
        len(filtered_interactions),
    )

    return {
        "protein_ids": protein_ids,
        "mapping": mapping,
        "unmapped": unmapped,
        "raw_interactions": raw_interactions,
        "cleaned_interactions": cleaned_interactions,
        "evidence_table": evidence_table,
        "filtered_interactions": filtered_interactions,
        "reports": {
            "mapping": mapping_report,
            "preprocessing": preprocessing_report,
            "filtering": filtering_report,
        },
        "parameters": {
            "species": species,
            "network_type": network_type,
            "confidence_threshold": confidence_threshold,
            "add_nodes": add_nodes,
            "timeout": timeout,
        },
    }
