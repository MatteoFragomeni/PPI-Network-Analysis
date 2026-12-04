
"""Tests for PPI analysis result reporting and export."""

import json

import networkx as nx
import pandas as pd
import pytest

from ppi_analysis.reporting import (
    _prepare_graphml_copy,
    _validate_results,
    create_output_directory,
    export_analysis_results,
    generate_report,
    save_enrichment_results,
    save_network_results,
)


@pytest.fixture
def test_graph():
    """Create a small synthetic undirected PPI network."""

    graph = nx.Graph()

    graph.add_node(
        "TP53",
        gene_symbol="TP53",
        string_id="9606.ENSP00000269305",
        preferred_name="TP53",
        is_seed=True,
        is_mapped=True,
    )
    graph.add_node(
        "EGFR",
        gene_symbol="EGFR",
        string_id="9606.ENSP00000275493",
        preferred_name="EGFR",
        is_seed=True,
        is_mapped=True,
    )
    graph.add_node(
        "MDM2",
        gene_symbol="MDM2",
        string_id="9606.ENSP00000258149",
        preferred_name="MDM2",
        is_seed=False,
        is_mapped=True,
    )
    graph.add_node(
        "BRCA1",
        gene_symbol="BRCA1",
        string_id=None,
        preferred_name=None,
        is_seed=True,
        is_mapped=False,
    )

    graph.add_edge(
        "TP53",
        "EGFR",
        combined_score=950,
        experimental=700,
        database=800,
    )
    graph.add_edge(
        "TP53",
        "MDM2",
        combined_score=850,
        experimental=600,
        database=750,
    )
    graph.add_edge(
        "EGFR",
        "MDM2",
        combined_score=720,
        experimental=500,
        database=650,
    )

    return graph


@pytest.fixture
def test_metrics():
    """Create synthetic node-level network metrics."""

    return pd.DataFrame(
        {
            "protein": ["TP53", "EGFR", "MDM2", "BRCA1"],
            "degree": [2, 2, 2, 0],
            "degree_centrality": [2 / 3, 2 / 3, 2 / 3, 0.0],
            "betweenness_centrality": [0.0, 0.0, 0.0, 0.0],
            "clustering_coefficient": [1.0, 1.0, 1.0, 0.0],
        }
    )


@pytest.fixture
def test_hubs():
    """Create synthetic degree and betweenness hub tables."""

    return {
        "degree_hubs": pd.DataFrame(
            {
                "protein": ["TP53", "EGFR"],
                "rank": [1, 2],
            }
        ),
        "betweenness_hubs": pd.DataFrame(
            {
                "protein": ["TP53", "MDM2"],
                "rank": [1, 2],
            }
        ),
    }


@pytest.fixture
def test_results(test_graph, test_metrics, test_hubs):
    """Create a synthetic result dictionary from the analysis pipeline."""

    mapping = pd.DataFrame(
        {
            "input_protein": ["TP53", "EGFR", "MDM2", "BRCA1"],
            "string_id": [
                "9606.ENSP00000269305",
                "9606.ENSP00000275493",
                "9606.ENSP00000258149",
                None,
            ],
            "preferred_name": ["TP53", "EGFR", "MDM2", None],
        }
    )

    unmapped = pd.DataFrame(
        {"input_protein": ["BRCA1"]}
    )

    filtered_interactions = pd.DataFrame(
        {
            "protein_a": ["TP53", "TP53", "EGFR"],
            "protein_b": ["EGFR", "MDM2", "MDM2"],
            "combined_score": [950, 850, 720],
        }
    )

    gene_mapping = pd.DataFrame(
        {
            "protein_id": ["TP53", "EGFR", "MDM2", "BRCA1"],
            "string_id": [
                "9606.ENSP00000269305",
                "9606.ENSP00000275493",
                "9606.ENSP00000258149",
                None,
            ],
            "preferred_name": ["TP53", "EGFR", "MDM2", None],
            "gene_symbol": ["TP53", "EGFR", "MDM2", "BRCA1"],
            "gene_name": [
                "Tumor protein p53",
                "Epidermal growth factor receptor",
                "MDM2 proto-oncogene",
                None,
            ],
            "ensembl_gene_id": [
                "ENSG00000141510",
                "ENSG00000146648",
                "ENSG00000135679",
                None,
            ],
            "entrez_gene_id": ["7157", "1956", "4193", None],
            "mapping_status": [
                "mapped",
                "mapped",
                "mapped",
                "unmapped",
            ],
        }
    )

    ora_table = pd.DataFrame(
        {
            "source": ["GO:BP"],
            "term_id": ["GO:0007165"],
            "term_name": ["Signal transduction"],
            "p_value_adjusted": [0.01],
            "significant": [True],
        }
    )

    gsea_table = pd.DataFrame(
        {
            "analysis_id": ["degree_go_bp"],
            "ranking_metric": ["degree"],
            "gene_set_collection": ["GO Biological Process"],
            "term": ["GO:0007165"],
            "description": ["Signal transduction"],
            "nes": [1.8],
            "fdr_q_value": [0.01],
            "significant": [True],
        }
    )

    gsea_results = {
        f"{metric}_{collection}": gsea_table.copy()
        for metric in ("degree", "betweenness")
        for collection in ("go_bp", "go_mf", "go_cc", "pathways")
    }

    return {
        "protein_ids": ["TP53", "EGFR", "MDM2", "BRCA1"],
        "mapping": mapping,
        "unmapped": unmapped,
        "raw_interactions": pd.DataFrame(),
        "cleaned_interactions": pd.DataFrame(),
        "evidence_table": pd.DataFrame(),
        "filtered_interactions": filtered_interactions,
        "reports": {
            "mapping": {"mapped": 3, "unmapped": 1},
            "preprocessing": {"input_rows": 4},
            "filtering": {"retained_interactions": 3},
        },
        "parameters": {
            "species": 9606,
            "network_type": "functional",
            "confidence_threshold": 700,
            "add_nodes": 0,
            "timeout": 30,
        },
        "graph": test_graph,
        "gene_mapping": gene_mapping,
        "metrics": test_metrics,
        "network_summary": {
            "number_of_nodes": 4,
            "number_of_edges": 3,
            "density": 0.5,
            "average_degree": 1.5,
            "average_clustering": 0.75,
            "number_of_connected_components": 2,
            "largest_component_size": 3,
            "number_of_isolated_nodes": 1,
        },
        "hubs": test_hubs,
        "enrichment_inputs": {
            "degree_genes": ["TP53", "EGFR"],
            "betweenness_genes": ["TP53", "MDM2"],
            "background_genes": ["TP53", "EGFR", "MDM2"],
            "statistics": {
                "mapping": {"mapped": 3},
                "degree_hubs": {"selected": 2},
                "betweenness_hubs": {"selected": 2},
            },
        },
        "ora_results": {
            "degree": ora_table.copy(),
            "betweenness": ora_table.iloc[0:0].copy(),
        },
        "gsea_rankings": {
            "degree": pd.DataFrame(
                {
                    "gene_symbol": ["TP53", "EGFR", "MDM2"],
                    "ranking_score": [2.0, 1.0, 0.5],
                }
            ),
            "betweenness": pd.DataFrame(
                {
                    "gene_symbol": ["TP53", "MDM2", "EGFR"],
                    "ranking_score": [0.5, 0.2, 0.0],
                }
            ),
            "statistics": {"mapped_genes": 3},
        },
        "gsea_statistics": {
            "degree": {"tested_gene_sets": 4},
            "betweenness": {"tested_gene_sets": 4},
        },
        "gene_set_files": {
            "go_bp": "data/gene_sets/msigdb/c5.go.bp.v2026.2.Hs.symbols.gmt",
            "go_mf": "data/gene_sets/msigdb/c5.go.mf.v2026.2.Hs.symbols.gmt",
            "go_cc": "data/gene_sets/msigdb/c5.go.cc.v2026.2.Hs.symbols.gmt",
            "pathways": "data/gene_sets/msigdb/c2.cp.v2026.2.Hs.symbols.gmt",
        },
        "gsea_results": gsea_results,
    }


# ---------------------------------------------------------------------
# Output directory tests
# ---------------------------------------------------------------------

def test_creates_timestamped_output_directory(tmp_path):
    """A timestamped analysis directory is created."""

    output_path = create_output_directory(tmp_path)

    assert output_path.is_dir()
    assert output_path.parent == tmp_path.resolve()
    assert output_path.name.startswith("analysis_")


def test_creates_unique_directory_on_collision(tmp_path):
    """A suffix is added when a timestamped directory already exists."""

    first = create_output_directory(tmp_path)
    second = create_output_directory(tmp_path)

    assert first != second
    assert first.is_dir()
    assert second.is_dir()


# ---------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------

def test_rejects_non_dictionary_results():
    """Results must be supplied as a dictionary."""

    with pytest.raises(TypeError, match="dictionary"):
        _validate_results([])


def test_rejects_missing_result_keys():
    """Missing required result keys raise a ValueError."""

    with pytest.raises(ValueError, match="missing required keys"):
        _validate_results({})


def test_rejects_directed_graph(test_results):
    """Directed graphs cannot be exported as PPI networks."""

    test_results["graph"] = nx.DiGraph()

    with pytest.raises(ValueError, match="undirected"):
        _validate_results(test_results)


# ---------------------------------------------------------------------
# GraphML tests
# ---------------------------------------------------------------------

def test_graphml_copy_removes_none_attributes(test_graph):
    """None attributes are removed from the exported graph copy."""

    graph_copy = _prepare_graphml_copy(test_graph)

    assert graph_copy is not test_graph
    assert graph_copy.nodes["BRCA1"].get("string_id") is None
    assert "string_id" not in graph_copy.nodes["BRCA1"]
    assert "preferred_name" not in graph_copy.nodes["BRCA1"]

    assert test_graph.nodes["BRCA1"]["string_id"] is None
    assert test_graph.nodes["BRCA1"]["preferred_name"] is None


def test_graphml_round_trip_preserves_graph_structure(
    test_graph,
    tmp_path,
):
    """The exported GraphML can be read back with its structure intact."""

    graph_copy = _prepare_graphml_copy(test_graph)

    output_file = tmp_path / "test.graphml"
    nx.write_graphml(graph_copy, output_file)

    loaded_graph = nx.read_graphml(output_file)

    assert set(loaded_graph.nodes) == set(test_graph.nodes)
    assert {
        frozenset(edge)
        for edge in loaded_graph.edges
    } == {
        frozenset(edge)
        for edge in test_graph.edges
    }

    assert loaded_graph.nodes["TP53"]["string_id"] == (
        "9606.ENSP00000269305"
    )
    assert int(loaded_graph["TP53"]["EGFR"]["combined_score"]) == 950


def test_graphml_export_does_not_modify_original_graph(
    test_results,
    tmp_path,
):
    """Saving GraphML must not mutate the original analysis graph."""

    original_graph = test_results["graph"]
    original_nodes = {
        node: dict(attributes)
        for node, attributes in original_graph.nodes(data=True)
    }
    original_edges = {
        frozenset((source, target)): dict(attributes)
        for source, target, attributes
        in original_graph.edges(data=True)
    }

    save_network_results(test_results, tmp_path)

    assert {
        node: dict(attributes)
        for node, attributes in original_graph.nodes(data=True)
    } == original_nodes

    assert {
        frozenset((source, target)): dict(attributes)
        for source, target, attributes
        in original_graph.edges(data=True)
    } == original_edges


# ---------------------------------------------------------------------
# Network export tests
# ---------------------------------------------------------------------

def test_exports_network_files(test_results, tmp_path):
    """Network graph, metrics, interactions and summary are exported."""

    save_network_results(test_results, tmp_path)

    network_dir = tmp_path / "network"

    expected_files = [
        "ppi_network.graphml",
        "node_metrics.csv",
        "edge_data.csv",
        "network_summary.json",
    ]

    for filename in expected_files:
        assert (network_dir / filename).is_file()

    metrics = pd.read_csv(network_dir / "node_metrics.csv")
    interactions = pd.read_csv(network_dir / "edge_data.csv")

    assert len(metrics) == 4
    assert len(interactions) == 3


def test_exports_empty_interaction_dataframe(test_results, tmp_path):
    """An empty filtered interaction table is exported with its headers."""

    test_results["filtered_interactions"] = pd.DataFrame(
        columns=["protein_a", "protein_b", "combined_score"]
    )

    save_network_results(test_results, tmp_path)

    exported = pd.read_csv(
        tmp_path / "network" / "edge_data.csv"
    )

    assert exported.empty
    assert list(exported.columns) == [
        "protein_a",
        "protein_b",
        "combined_score",
    ]


# ---------------------------------------------------------------------
# Enrichment export tests
# ---------------------------------------------------------------------

def test_exports_all_gsea_tables(test_results, tmp_path):
    """All eight GSEA result tables are exported separately."""

    save_enrichment_results(test_results, tmp_path)

    enrichment_dir = tmp_path / "enrichment"

    for metric in ("degree", "betweenness"):
        for collection in ("go_bp", "go_mf", "go_cc", "pathways"):
            filename = f"gsea_{metric}_{collection}.csv"
            assert (enrichment_dir / filename).is_file()


def test_exports_empty_ora_table_with_headers(test_results, tmp_path):
    """Empty ORA results retain their column names in the CSV."""

    save_enrichment_results(test_results, tmp_path)

    exported = pd.read_csv(
        tmp_path / "enrichment" / "ora_betweenness.csv"
    )

    assert exported.empty
    assert list(exported.columns) == list(
        test_results["ora_results"]["betweenness"].columns
    )


def test_exports_gsea_rankings(test_results, tmp_path):
    """The complete GSEA ranking tables are exported."""

    save_enrichment_results(test_results, tmp_path)

    enrichment_dir = tmp_path / "enrichment"

    degree = pd.read_csv(
        enrichment_dir / "gsea_degree.csv"
    )
    betweenness = pd.read_csv(
        enrichment_dir / "gsea_betweenness.csv"
    )

    assert len(degree) == 3
    assert len(betweenness) == 3
    assert list(degree.columns) == ["gene_symbol", "ranking_score"]


# ---------------------------------------------------------------------
# HTML report tests
# ---------------------------------------------------------------------

def test_generates_html_report(test_results, tmp_path):
    """The HTML report contains the main analysis sections."""

    report_file = generate_report(
        results=test_results,
        output_path=tmp_path,
        analysis_timestamp="2026-12-04T10:00:00+01:00",
    )

    assert report_file.is_file()

    content = report_file.read_text(encoding="utf-8")

    expected_sections = [
        "Analysis overview",
        "Data retrieval and preprocessing",
        "Network topology",
        "Hub identification",
        "Functional enrichment",
        "Interactive network",
    ]

    for section in expected_sections:
        assert section in content


def test_report_distinguishes_empty_from_non_significant_results(
    test_results,
    tmp_path,
):
    """Empty results and non-significant results have distinct messages."""

    test_results["ora_results"]["degree"] = pd.DataFrame(
        columns=["significant"]
    )

    test_results["ora_results"]["betweenness"] = pd.DataFrame(
        {"significant": [False, False]}
    )

    report_file = generate_report(
        results=test_results,
        output_path=tmp_path,
        analysis_timestamp="2026-12-04T10:00:00+01:00",
    )

    content = report_file.read_text(encoding="utf-8")

    assert "No results were returned." in content
    assert "none met the significance criterion" in content


# ---------------------------------------------------------------------
# Complete export integration test
# ---------------------------------------------------------------------

def test_exports_complete_analysis_results(test_results, tmp_path):
    """The complete analysis result dictionary is exported successfully."""

    output_path = export_analysis_results(
        results=test_results,
        output_dir=tmp_path,
    )

    assert output_path.is_dir()

    expected_files = [
        "input/input_proteins.csv",
        "input/string_mapping.csv",
        "input/unmapped_proteins.csv",
        "preprocessing/processing_summary.json",
        "network/ppi_network.graphml",
        "network/node_metrics.csv",
        "network/edge_data.csv",
        "network/network_summary.json",
        "hubs/degree_hubs.csv",
        "hubs/betweenness_hubs.csv",
        "mapping/gene_mapping.csv",
        "enrichment/enrichment_inputs.json",
        "enrichment/ora_degree.csv",
        "enrichment/ora_betweenness.csv",
        "enrichment/gsea_degree.csv",
        "enrichment/gsea_betweenness.csv",
        "enrichment/gsea_statistics.json",
        "visualization/network.html",
        "report.html",
        "analysis_metadata.json",
    ]

    for relative_path in expected_files:
        assert (output_path / relative_path).is_file(), relative_path

    for metric in ("degree", "betweenness"):
        for collection in ("go_bp", "go_mf", "go_cc", "pathways"):
            filename = (
                f"enrichment/gsea_{metric}_{collection}.csv"
            )
            assert (output_path / filename).is_file()

    metadata = json.loads(
        (output_path / "analysis_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    assert metadata["parameters"]["species"] == 9606
    assert metadata["network_summary"]["number_of_nodes"] == 4
    assert metadata["statistics"]["input_proteins"] == 4

    report = (output_path / "report.html").read_text(
        encoding="utf-8"
    )

    assert "visualization/network.html" in report


def test_export_does_not_modify_input_results(test_results, tmp_path):
    """The export process does not modify the original graph or tables."""

    original_graph = test_results["graph"].copy()
    original_metrics = test_results["metrics"].copy(deep=True)
    original_mapping = test_results["gene_mapping"].copy(deep=True)

    export_analysis_results(
        results=test_results,
        output_dir=tmp_path,
    )

    assert nx.utils.graphs_equal(
        test_results["graph"],
        original_graph,
    )

    pd.testing.assert_frame_equal(
        test_results["metrics"],
        original_metrics,
    )

    pd.testing.assert_frame_equal(
        test_results["gene_mapping"],
        original_mapping,
    )
