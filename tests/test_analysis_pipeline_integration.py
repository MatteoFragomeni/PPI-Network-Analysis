
import networkx as nx
import pandas as pd

import ppi_analysis.pipeline as pipeline_module


def test_analysis_pipeline_integrates_network_metrics_and_hubs(monkeypatch):
    """Test data pipeline integration with graph, mapping and network analysis."""

    # Synthetic STRING mapping.
    mapping = pd.DataFrame(
        {
            "input_protein": ["TP53", "EGFR", "MDM2", "BRCA1"],
            "string_id": [
                "9606.ENSP000001",
                "9606.ENSP000002",
                "9606.ENSP000003",
                "9606.ENSP000004",
            ],
            "preferred_name": ["TP53", "EGFR", "MDM2", "BRCA1"],
        }
    )

    # Synthetic filtered interaction table.
    interactions = pd.DataFrame(
        {
            "protein_a": ["EGFR", "MDM2", "MDM2", "BRCA1"],
            "protein_b": ["TP53", "TP53", "EGFR", "MDM2"],
            "string_id_a": [
                "9606.ENSP000002",
                "9606.ENSP000003",
                "9606.ENSP000003",
                "9606.ENSP000004",
            ],
            "string_id_b": [
                "9606.ENSP000001",
                "9606.ENSP000001",
                "9606.ENSP000002",
                "9606.ENSP000003",
            ],
            "preferred_name_a": ["EGFR", "MDM2", "MDM2", "BRCA1"],
            "preferred_name_b": ["TP53", "TP53", "EGFR", "MDM2"],
            "combined_score": [900, 950, 850, 800],
        }
    )

    # Synthetic data pipeline results.
    data_results = {
        "protein_ids": ["TP53", "EGFR", "MDM2", "BRCA1"],
        "mapping": mapping,
        "unmapped": [],
        "raw_interactions": interactions.copy(),
        "cleaned_interactions": interactions.copy(),
        "evidence_table": interactions.copy(),
        "filtered_interactions": interactions,
        "reports": {},
        "parameters": {"species": 9606},
    }

    # Synthetic MyGene.info mapping results.
    gene_mapping = pd.DataFrame(
        {
            "protein_id": ["TP53", "EGFR", "MDM2", "BRCA1"],
            "string_id": [
                "9606.ENSP000001",
                "9606.ENSP000002",
                "9606.ENSP000003",
                "9606.ENSP000004",
            ],
            "preferred_name": ["TP53", "EGFR", "MDM2", "BRCA1"],
            "gene_symbol": ["TP53", "EGFR", "MDM2", "BRCA1"],
            "gene_name": [
                "tumor protein p53",
                "epidermal growth factor receptor",
                "MDM2 proto-oncogene",
                "BRCA1 DNA repair associated",
            ],
            "ensembl_gene_id": [
                "ENSG00000141510",
                "ENSG00000146648",
                "ENSG00000135679",
                "ENSG00000012048",
            ],
            "entrez_gene_id": ["7157", "1956", "4193", "672"],
            "mapping_status": ["mapped", "mapped", "mapped", "mapped"],
        }
    )

    # Mock the external data pipeline.
    def mock_run_data_pipeline(**kwargs):
        return data_results

    # Mock MyGene.info mapping.
    def mock_map_network_proteins(graph, species, timeout):
        assert isinstance(graph, nx.Graph)
        assert not graph.is_directed()
        assert species == 9606
        assert timeout == 30

        return gene_mapping

    monkeypatch.setattr(
        pipeline_module,
        "run_data_pipeline",
        mock_run_data_pipeline,
    )

    monkeypatch.setattr(
        pipeline_module,
        "map_network_proteins",
        mock_map_network_proteins,
    )

    # Execute the complete analysis pipeline.
    results = pipeline_module.run_analysis_pipeline(
        protein_file="synthetic_proteins.csv",
        hub_method="top_n",
        hub_value=2,
    )

    # Check that previous pipeline outputs are preserved.
    assert results["protein_ids"] == data_results["protein_ids"]
    assert results["mapping"].equals(mapping)
    assert results["filtered_interactions"].equals(interactions)

    # Check graph construction.
    graph = results["graph"]

    assert isinstance(graph, nx.Graph)
    assert not graph.is_directed()
    assert graph.number_of_nodes() == 4
    assert graph.number_of_edges() == 4

    # Check node-level metrics.
    metrics = results["metrics"]

    assert set(metrics["protein"]) == {
        "TP53",
        "EGFR",
        "MDM2",
        "BRCA1",
    }

    assert {
        "degree",
        "degree_centrality",
        "betweenness_centrality",
        "clustering_coefficient",
    }.issubset(metrics.columns)

    # Check global network statistics.
    summary = results["network_summary"]

    assert summary["number_of_nodes"] == 4
    assert summary["number_of_edges"] == 4
    assert summary["number_of_connected_components"] == 1

    # Check hub selection.
    hubs = results["hubs"]

    assert set(hubs) == {"degree_hubs", "betweenness_hubs"}
    assert len(hubs["degree_hubs"]) == 2
    assert len(hubs["betweenness_hubs"]) == 2

    # Check gene mapping integration.
    assert "gene_mapping" in results
    assert results["gene_mapping"].equals(gene_mapping)
    assert len(results["gene_mapping"]) == 4
    assert set(results["gene_mapping"]["mapping_status"]) == {"mapped"}
    assert results["gene_mapping"]["ensembl_gene_id"].notna().all()
