
"""Tests for PPI network construction."""

import networkx as nx
import pandas as pd
import pytest

from ppi_analysis.network import build_ppi_graph


@pytest.fixture
def mapping():
    """Example mapping between Gene Symbols and STRING identifiers."""
    return pd.DataFrame(
        {
            "input_protein": ["TP53", "MDM2"],
            "string_id": ["9606.ENSP0001", "9606.ENSP0002"],
            "preferred_name": ["TP53", "MDM2"],
        }
    )


@pytest.fixture
def interactions():
    """Example filtered PPI interaction table."""
    return pd.DataFrame(
        {
            "protein_a": ["TP53", "MDM2"],
            "protein_b": ["MDM2", "EGFR"],
            "string_id_a": ["9606.ENSP0001", "9606.ENSP0002"],
            "string_id_b": ["9606.ENSP0002", "9606.ENSP0003"],
            "preferred_name_a": ["TP53", "MDM2"],
            "preferred_name_b": ["MDM2", "EGFR"],
            "combined_score": [950, 850],
            "neighborhood": [0, 0],
            "fusion": [0, 0],
            "phylogenetic_profile": [0, 0],
            "coexpression": [100, 200],
            "experimental": [300, 400],
            "database": [500, 600],
            "textmining": [700, 800],
            "duplicate_count": [1, 1],
        }
    )


def test_build_standard_graph(mapping, interactions):
    """The graph should contain expected nodes, edges and attributes."""
    graph = build_ppi_graph(
        ["TP53", "MDM2"],
        mapping,
        interactions,
    )

    assert isinstance(graph, nx.Graph)
    assert graph.number_of_nodes() == 3
    assert graph.number_of_edges() == 2

    assert set(graph.nodes) == {"TP53", "MDM2", "EGFR"}

    assert graph.has_edge("TP53", "MDM2")
    assert graph.has_edge("MDM2", "EGFR")

    assert graph.nodes["TP53"]["string_id"] == "9606.ENSP0001"
    assert graph.nodes["TP53"]["gene_symbol"] == "TP53"
    assert graph.nodes["TP53"]["preferred_name"] == "TP53"
    assert graph.nodes["TP53"]["is_seed"] is True
    assert graph.nodes["TP53"]["is_mapped"] is True

    assert graph.nodes["EGFR"]["string_id"] == "9606.ENSP0003"
    assert graph.nodes["EGFR"]["preferred_name"] == "EGFR"
    assert graph.nodes["EGFR"]["is_seed"] is False
    assert graph.nodes["EGFR"]["is_mapped"] is True

    assert graph.edges["TP53", "MDM2"]["combined_score"] == 950
    assert graph.edges["TP53", "MDM2"]["experimental"] == 300


def test_preserve_isolated_seed_protein(mapping):
    """Seed proteins without interactions should remain in the graph."""
    graph = build_ppi_graph(
        ["TP53", "MDM2", "BRCA1"],
        mapping,
        pd.DataFrame(),
    )

    assert graph.number_of_nodes() == 3
    assert graph.number_of_edges() == 0
    assert "BRCA1" in graph
    assert graph.nodes["BRCA1"]["is_seed"] is True
    assert graph.nodes["BRCA1"]["is_mapped"] is False
    assert graph.nodes["BRCA1"]["string_id"] is None
    assert graph.nodes["BRCA1"]["preferred_name"] == "BRCA1"


def test_preserve_unmapped_seed_protein():
    """An unmapped seed protein should be retained and marked accordingly."""
    mapping = pd.DataFrame(
        {
            "input_protein": ["TP53"],
            "string_id": ["9606.ENSP0001"],
            "preferred_name": ["TP53"],
        }
    )

    graph = build_ppi_graph(
        ["TP53", "UNKNOWN"],
        mapping,
        pd.DataFrame(),
    )

    assert "UNKNOWN" in graph
    assert graph.nodes["UNKNOWN"]["is_seed"] is True
    assert graph.nodes["UNKNOWN"]["is_mapped"] is False
    assert graph.nodes["UNKNOWN"]["string_id"] is None
    assert graph.nodes["UNKNOWN"]["preferred_name"] == "UNKNOWN"


def test_additional_interactor_is_not_seed(mapping, interactions):
    """Additional interaction partners should be marked as non-seed nodes."""
    graph = build_ppi_graph(
        ["TP53", "MDM2"],
        mapping,
        interactions,
    )

    assert "EGFR" in graph
    assert graph.nodes["EGFR"]["is_seed"] is False
    assert graph.nodes["EGFR"]["is_mapped"] is True
    assert graph.nodes["EGFR"]["preferred_name"] == "EGFR"


def test_preserve_distinct_preferred_name(mapping):
    """The STRING preferred name should be preserved independently."""
    mapping = mapping.copy()
    mapping.loc[
        mapping["input_protein"] == "TP53",
        "preferred_name",
    ] = "P53"

    graph = build_ppi_graph(
        ["TP53"],
        mapping,
        pd.DataFrame(),
    )

    assert graph.nodes["TP53"]["gene_symbol"] == "TP53"
    assert graph.nodes["TP53"]["preferred_name"] == "P53"


def test_empty_interactions_return_valid_graph(mapping):
    """An empty interaction table should produce a valid graph."""
    graph = build_ppi_graph(
        ["TP53", "MDM2"],
        mapping,
        pd.DataFrame(),
    )

    assert isinstance(graph, nx.Graph)
    assert graph.number_of_nodes() == 2
    assert graph.number_of_edges() == 0


def test_empty_mapping_and_interactions_return_seed_nodes():
    """An empty mapping and interaction table should preserve seeds."""
    graph = build_ppi_graph(
        ["TP53", "BRCA1"],
        pd.DataFrame(),
        pd.DataFrame(),
    )

    assert graph.number_of_nodes() == 2
    assert graph.number_of_edges() == 0
    assert graph.nodes["TP53"]["is_mapped"] is False
    assert graph.nodes["BRCA1"]["is_mapped"] is False
    assert graph.nodes["TP53"]["preferred_name"] == "TP53"


def test_duplicate_input_proteins_are_removed(mapping):
    """Duplicate input identifiers should not create duplicate nodes."""
    graph = build_ppi_graph(
        ["TP53", "MDM2", "TP53"],
        mapping,
        pd.DataFrame(),
    )

    assert graph.number_of_nodes() == 2


def test_inconsistent_mapping_raises_error():
    """A Gene Symbol cannot map to multiple STRING identifiers."""
    mapping = pd.DataFrame(
        {
            "input_protein": ["TP53", "TP53"],
            "string_id": ["9606.ENSP0001", "9606.ENSP9999"],
            "preferred_name": ["TP53", "TP53"],
        }
    )

    with pytest.raises(ValueError, match="multiple STRING identifiers"):
        build_ppi_graph(
            ["TP53"],
            mapping,
            pd.DataFrame(),
        )


def test_inconsistent_interaction_identifier_raises_error(mapping):
    """Interaction data must be consistent with the mapping table."""
    interactions = pd.DataFrame(
        {
            "protein_a": ["TP53"],
            "protein_b": ["EGFR"],
            "string_id_a": ["9606.ENSP9999"],
            "string_id_b": ["9606.ENSP0003"],
            "preferred_name_a": ["TP53"],
            "preferred_name_b": ["EGFR"],
            "combined_score": [900],
        }
    )

    with pytest.raises(ValueError, match="inconsistent STRING identifiers"):
        build_ppi_graph(
            ["TP53", "MDM2"],
            mapping,
            interactions,
        )


def test_inconsistent_interaction_preferred_name_raises_error(
    mapping,
    interactions,
):
    """Conflicting STRING preferred names should be rejected."""
    interactions = interactions.copy()
    interactions.loc[0, "preferred_name_a"] = "DIFFERENT_NAME"

    with pytest.raises(ValueError, match="inconsistent STRING preferred names"):
        build_ppi_graph(
            ["TP53", "MDM2"],
            mapping,
            interactions,
        )


def test_missing_evidence_scores_are_preserved_as_none(mapping):
    """Missing optional evidence scores should be represented as None."""
    interactions = pd.DataFrame(
        {
            "protein_a": ["TP53"],
            "protein_b": ["MDM2"],
            "string_id_a": ["9606.ENSP0001"],
            "string_id_b": ["9606.ENSP0002"],
            "preferred_name_a": ["TP53"],
            "preferred_name_b": ["MDM2"],
            "combined_score": [900],
            "experimental": [None],
        }
    )

    graph = build_ppi_graph(
        ["TP53", "MDM2"],
        mapping,
        interactions,
    )

    assert graph.edges["TP53", "MDM2"]["combined_score"] == 900
    assert graph.edges["TP53", "MDM2"]["experimental"] is None


def test_invalid_protein_ids_type():
    """protein_ids must be a list."""
    with pytest.raises(TypeError, match="protein_ids must be a list"):
        build_ppi_graph(
            "TP53",
            pd.DataFrame(),
            pd.DataFrame(),
        )


def test_empty_protein_identifier_raises_error():
    """Protein identifiers cannot be empty."""
    with pytest.raises(ValueError, match="non-empty strings"):
        build_ppi_graph(
            ["TP53", " "],
            pd.DataFrame(),
            pd.DataFrame(),
        )


def test_invalid_mapping_type():
    """The mapping argument must be a pandas DataFrame."""
    with pytest.raises(TypeError, match="mapping must be a pandas DataFrame"):
        build_ppi_graph(
            ["TP53"],
            [],
            pd.DataFrame(),
        )


def test_invalid_interactions_type():
    """The interactions argument must be a pandas DataFrame."""
    with pytest.raises(
        TypeError,
        match="filtered_interactions must be a pandas DataFrame",
    ):
        build_ppi_graph(
            ["TP53"],
            pd.DataFrame(),
            [],
        )


def test_missing_mapping_columns_raises_error():
    """A non-empty mapping table must contain the required columns."""
    mapping = pd.DataFrame(
        {
            "input_protein": ["TP53"],
        }
    )

    with pytest.raises(ValueError, match="Mapping table is missing"):
        build_ppi_graph(
            ["TP53"],
            mapping,
            pd.DataFrame(),
        )


def test_missing_interaction_columns_raises_error(mapping):
    """A non-empty interaction table must contain required columns."""
    interactions = pd.DataFrame(
        {
            "protein_a": ["TP53"],
            "protein_b": ["MDM2"],
        }
    )

    with pytest.raises(ValueError, match="Interaction table is missing"):
        build_ppi_graph(
            ["TP53", "MDM2"],
            mapping,
            interactions,
        )
