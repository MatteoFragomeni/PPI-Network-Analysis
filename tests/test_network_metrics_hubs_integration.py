
"""Integration tests for graph construction, metrics and hub identification."""

import pandas as pd

from ppi_analysis.network import build_ppi_graph
from ppi_analysis.metrics import calculate_node_metrics
from ppi_analysis.hubs import identify_hubs


def test_network_metrics_hubs_integration():
    """Test graph construction, metric calculation and hub identification."""

    protein_ids = ["TP53", "MDM2", "EGFR", "BRCA1"]

    mapping = pd.DataFrame(
        {
            "input_protein": protein_ids,
            "string_id": [
                "9606.ENSP0001",
                "9606.ENSP0002",
                "9606.ENSP0003",
                "9606.ENSP0004",
            ],
            "preferred_name": protein_ids,
        }
    )

    interactions = pd.DataFrame(
        {
            "protein_a": ["MDM2", "EGFR", "TP53", "TP53"],
            "protein_b": ["TP53", "MDM2", "BRCA1", "EGFR"],
            "string_id_a": [
                "9606.ENSP0002",
                "9606.ENSP0003",
                "9606.ENSP0001",
                "9606.ENSP0001",
            ],
            "string_id_b": [
                "9606.ENSP0001",
                "9606.ENSP0002",
                "9606.ENSP0004",
                "9606.ENSP0003",
            ],
            "preferred_name_a": ["MDM2", "EGFR", "TP53", "TP53"],
            "preferred_name_b": ["TP53", "MDM2", "BRCA1", "EGFR"],
            "combined_score": [950, 900, 850, 800],
        }
    )

    # Step 1: Build the graph.
    graph = build_ppi_graph(
        protein_ids=protein_ids,
        mapping=mapping,
        filtered_interactions=interactions,
    )

    assert graph.number_of_nodes() == 4
    assert graph.number_of_edges() == 4

    # Step 2: Calculate node-level metrics.
    metrics = calculate_node_metrics(graph)

    assert len(metrics) == 4
    assert set(metrics["protein"]) == set(protein_ids)

    # Step 3: Identify hubs using degree and betweenness.
    hubs = identify_hubs(
        metrics,
        method="top_n",
        value=2,
    )

    degree_hubs = hubs["degree_hubs"]
    betweenness_hubs = hubs["betweenness_hubs"]
    
    # Verify degree-based hub identification.
    # TP53 has degree 3; EGFR and MDM2 have degree 2.
    # Alphabetical ordering resolves the tie.
    assert degree_hubs["protein"].tolist() == ["TP53", "EGFR"]

    # Verify betweenness-based hub identification.
    # TP53 connects BRCA1 to the rest of the network.
    # The remaining nodes have zero betweenness.
    assert betweenness_hubs["protein"].tolist() == ["TP53", "BRCA1"]

    # Verify the hub results preserve the calculated metrics.
    assert "degree" in degree_hubs.columns
    assert "betweenness_centrality" in betweenness_hubs.columns

    assert len(degree_hubs) == 2
    assert len(betweenness_hubs) == 2
