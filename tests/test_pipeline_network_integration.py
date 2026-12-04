
"""Integration tests for the PPI data pipeline and graph construction."""

import networkx as nx
import pandas as pd

from ppi_analysis import pipeline
from ppi_analysis.network import build_ppi_graph


def test_data_pipeline_to_graph_integration(monkeypatch):
    """Test that pipeline output can be used to construct a PPI graph."""

    protein_ids = ["TP53", "MDM2", "EGFR", "BRCA1"]

    mapping = pd.DataFrame(
        {
            "input_protein": ["TP53", "MDM2", "EGFR"],
            "string_id": [
                "9606.ENSP0001",
                "9606.ENSP0002",
                "9606.ENSP0003",
            ],
            "preferred_name": ["TP53", "MDM2", "EGFR"],
            "taxon_id": ["9606", "9606", "9606"],
        }
    )

    raw_interactions = pd.DataFrame(
        {
            "protein_a": ["TP53", "MDM2", "TP53"],
            "protein_b": ["MDM2", "TP53", "EGFR"],
            "string_id_a": [
                "9606.ENSP0001",
                "9606.ENSP0002",
                "9606.ENSP0001",
            ],
            "string_id_b": [
                "9606.ENSP0002",
                "9606.ENSP0001",
                "9606.ENSP0003",
            ],
            "preferred_name_a": ["TP53", "MDM2", "TP53"],
            "preferred_name_b": ["MDM2", "TP53", "EGFR"],
            "combined_score": [900, 950, 650],
            "neighborhood": [0, 0, 0],
            "fusion": [0, 0, 0],
            "phylogenetic_profile": [0, 0, 0],
            "coexpression": [100, 100, 200],
            "experimental": [300, 350, 300],
            "database": [500, 500, 400],
            "textmining": [700, 700, 600],
        }
    )

    monkeypatch.setattr(
        pipeline,
        "read_protein_list",
        lambda file_path: protein_ids,
    )

    monkeypatch.setattr(
        pipeline,
        "retrieve_ppi_network",
        lambda **kwargs: (
            mapping,
            raw_interactions,
            ["BRCA1"],
        ),
    )

    # Step 1: execute the real data-processing pipeline.
    pipeline_result = pipeline.run_data_pipeline(
        protein_file="dummy.csv",
        confidence_threshold=700,
    )

    # Step 2: construct the graph using the pipeline output.
    graph = build_ppi_graph(
        protein_ids=pipeline_result["protein_ids"],
        mapping=pipeline_result["mapping"],
        filtered_interactions=pipeline_result["filtered_interactions"],
    )

    # Step 3: verify the resulting graph.
    assert isinstance(graph, nx.Graph)
    assert graph.number_of_nodes() == 4
    assert graph.number_of_edges() == 1

    assert set(graph.nodes) == {"TP53", "MDM2", "EGFR", "BRCA1"}

    assert graph.has_edge("TP53", "MDM2")
    assert not graph.has_edge("TP53", "EGFR")

    assert graph.edges["TP53", "MDM2"]["combined_score"] == 950

    # All input proteins must remain in the graph, including unmapped ones.
    assert graph.nodes["BRCA1"]["is_seed"] is True
    assert graph.nodes["BRCA1"]["is_mapped"] is False

    # EGFR is a mapped seed, even though its interaction was filtered out.
    assert graph.nodes["EGFR"]["is_seed"] is True
    assert graph.nodes["EGFR"]["is_mapped"] is True

    # The graph must contain the STRING identifiers of mapped proteins.
    assert graph.nodes["TP53"]["string_id"] == "9606.ENSP0001"
