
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

from .network import build_ppi_graph
from .metrics import calculate_node_metrics, calculate_network_summary
from .hubs import identify_hubs
from .mapping import map_network_proteins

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




def run_analysis_pipeline(
    protein_file: str | Path,
    species: int = 9606,
    network_type: str = "functional",
    confidence_threshold: float = 700,
    add_nodes: int = 0,
    timeout: int = DEFAULT_TIMEOUT,
    hub_method: str = "top_n",
    hub_value: int | float = 10,
) -> dict[str, Any]:
    """Execute data retrieval, network construction and network analysis.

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
    hub_method : str, default="top_n"
        Hub selection method: "top_n" or "percentile".
    hub_value : int or float, default=10
        Number of hubs or percentile threshold, depending on hub_method.

    Returns
    -------
    dict
        Data retrieval results, graph, node-level metrics,
        network summary and hub selections.
    """
    logger.info("Starting complete PPI network analysis.")

    # Step 1: Retrieve and preprocess PPI data.
    data_results = run_data_pipeline(
        protein_file=protein_file,
        species=species,
        network_type=network_type,
        confidence_threshold=confidence_threshold,
        add_nodes=add_nodes,
        timeout=timeout,
    )

    # Step 2: Construct the undirected PPI graph.
    graph = build_ppi_graph(
        protein_ids=data_results["protein_ids"],
        mapping=data_results["mapping"],
        filtered_interactions=data_results["filtered_interactions"],
    )

    logger.info(
        "PPI graph constructed: %d nodes and %d edges.",
        graph.number_of_nodes(),
        graph.number_of_edges(),
    )

    # Step 3: Map all network proteins to gene identifiers.
    gene_mapping = map_network_proteins(
        graph=graph,
        species=species,
        timeout=timeout,
    )

    # Step 4: Calculate node-level metrics.
    metrics = calculate_node_metrics(graph)

    # Step 5: Calculate global network statistics.
    network_summary = calculate_network_summary(graph)

    # Step 6: Identify candidate hub proteins.
    hubs = identify_hubs(
        metrics,
        method=hub_method,
        value=hub_value,
    )



    logger.info(
        "Network analysis completed: %d degree hubs and "
        "%d betweenness hubs selected.",
        len(hubs["degree_hubs"]),
        len(hubs["betweenness_hubs"]),
    )

    # Preserve all previous data pipeline results.
    results = {
        **data_results,
        "graph": graph,
        "gene_mapping": gene_mapping,
        "metrics": metrics,
        "network_summary": network_summary,
        "hubs": hubs,
    }

    return results
