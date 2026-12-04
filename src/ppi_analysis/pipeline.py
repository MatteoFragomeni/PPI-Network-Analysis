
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
from .enrichment import (
    ENRICHMENT_COLUMNS,
    SUPPORTED_SOURCES,
    prepare_enrichment_inputs,
    run_gprofiler_enrichment,
)
from .gsea import (
    GSEA_COLLECTIONS,
    GSEA_RESULT_COLUMNS,
    prepare_gsea_rankings,
    run_gsea,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_GENE_SETS_DIR = (
    PROJECT_ROOT / "data" / "gene_sets" / "msigdb"
)

GSEA_GMT_FILENAMES = {
    "go_bp": "c5.go.bp.v2026.2.Hs.symbols.gmt",
    "go_mf": "c5.go.mf.v2026.2.Hs.symbols.gmt",
    "go_cc": "c5.go.cc.v2026.2.Hs.symbols.gmt",
    "pathways": "c2.cp.v2026.2.Hs.symbols.gmt",
}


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
    gene_sets_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the complete PPI network and functional analysis workflow.

    Parameters
    ----------
    protein_file : str or pathlib.Path
        CSV or TSV file containing the input protein identifiers.
    species : int, default=9606
        NCBI taxonomy identifier. Functional enrichment currently
        supports Homo sapiens only (9606).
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
    gene_sets_dir : str or pathlib.Path, optional
        Directory containing the four MSigDB GMT files.
        Defaults to data/gene_sets/msigdb relative to the project root.

    Returns
    -------
    dict
        Data retrieval results, graph, gene mapping, network metrics,
        hub selections, ORA results and GSEA results.

    Raises
    ------
    ValueError
        If functional enrichment is requested for an unsupported organism.
    FileNotFoundError
        If a required GMT file is missing when GSEA is executed.
    """
    logger.info("Starting complete PPI network analysis.")

    # Functional enrichment and selected gene-set resources
    # currently support Homo sapiens only.
    if species != 9606:
        raise ValueError(
            "Functional enrichment and GSEA are currently "
            "supported only for Homo sapiens (taxonomy ID 9606)."
        )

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

    # Step 7: Prepare functional enrichment inputs.
    enrichment_inputs = prepare_enrichment_inputs(
        mapping=gene_mapping,
        hubs=hubs,
    )

    # Initialize both ORA result tables with a consistent schema.
    ora_results = {
        "degree": pd.DataFrame(columns=ENRICHMENT_COLUMNS),
        "betweenness": pd.DataFrame(columns=ENRICHMENT_COLUMNS),
    }

    background_genes = enrichment_inputs["background_genes"]

    # Step 8: Perform over-representation analysis.
    if background_genes:
        sources = sorted(SUPPORTED_SOURCES)

        logger.info(
            "Starting ORA: %d background genes, "
            "%d degree genes and %d betweenness genes.",
            len(background_genes),
            len(enrichment_inputs["degree_genes"]),
            len(enrichment_inputs["betweenness_genes"]),
        )

        ora_results["degree"] = run_gprofiler_enrichment(
            query_genes=enrichment_inputs["degree_genes"],
            background_genes=background_genes,
            sources=sources,
            organism="hsapiens",
            timeout=timeout,
        )

        ora_results["betweenness"] = run_gprofiler_enrichment(
            query_genes=enrichment_inputs["betweenness_genes"],
            background_genes=background_genes,
            sources=sources,
            organism="hsapiens",
            timeout=timeout,
        )

        logger.info(
            "ORA completed: %d degree terms and "
            "%d betweenness terms returned.",
            len(ora_results["degree"]),
            len(ora_results["betweenness"]),
        )

    else:
        logger.warning(
            "ORA skipped: no eligible proteins are available "
            "for the enrichment background."
        )

    # Step 9: Prepare pre-ranked GSEA inputs.
    prepared_rankings = prepare_gsea_rankings(
        metrics=metrics,
        mapping=gene_mapping,
    )

    gsea_rankings = {
        "degree": prepared_rankings["degree"],
        "betweenness": prepared_rankings["betweenness"],
    }

    gsea_statistics = prepared_rankings["statistics"]

    # Initialize all eight result tables with a consistent schema.
    gsea_results = {
        f"{ranking}_{collection}": pd.DataFrame(
            columns=GSEA_RESULT_COLUMNS
        )
        for ranking in ("degree", "betweenness")
        for collection in GSEA_COLLECTIONS
    }

    # Resolve the GMT directory relative to the project root by default.
    resolved_gene_sets_dir = (
        Path(gene_sets_dir)
        if gene_sets_dir is not None
        else DEFAULT_GENE_SETS_DIR
    )

    gene_set_files = {
        collection: resolved_gene_sets_dir / filename
        for collection, filename in GSEA_GMT_FILENAMES.items()
    }

    # Step 10: Run GSEA only when both rankings are non-empty.
    degree_ranking = gsea_rankings["degree"]
    betweenness_ranking = gsea_rankings["betweenness"]

    if degree_ranking.empty or betweenness_ranking.empty:
        logger.warning(
            "GSEA skipped: at least one ranking is empty. "
            "Degree genes: %d; betweenness genes: %d.",
            len(degree_ranking),
            len(betweenness_ranking),
        )

    else:
        logger.info(
            "Starting GSEA with %d degree genes and "
            "%d betweenness genes.",
            len(degree_ranking),
            len(betweenness_ranking),
        )

        gsea_results = run_gsea(
            rankings=gsea_rankings,
            gene_set_files=gene_set_files,
        )

        logger.info(
            "GSEA completed: %d independent analyses returned.",
            len(gsea_results),
        )

    # Preserve all pipeline results.
    results = {
        **data_results,
        "graph": graph,
        "gene_mapping": gene_mapping,
        "metrics": metrics,
        "network_summary": network_summary,
        "hubs": hubs,
        "enrichment_inputs": enrichment_inputs,
        "ora_results": ora_results,
        "gsea_rankings": gsea_rankings,
        "gsea_statistics": gsea_statistics,
        "gene_set_files": gene_set_files,
        "gsea_results": gsea_results,
    }

    logger.info("Complete PPI analysis pipeline finished successfully.")

    return results
