
"""Unit tests for protein-to-gene identifier mapping."""

import networkx as nx
import pandas as pd
import pytest
import requests

from ppi_analysis.mapping import (
    MAPPING_COLUMNS,
    _extract_candidate_ids,
    _extract_ensembl_ids,
    map_network_proteins,
)


def create_test_graph():
    """Create a small PPI graph for testing."""
    graph = nx.Graph()

    graph.add_node(
        "TP53",
        gene_symbol="TP53",
        string_id="9606.ENSP00000269305",
        preferred_name="TP53",
        is_seed=True,
    )

    graph.add_node(
        "EGFR",
        gene_symbol="EGFR",
        string_id="9606.ENSP00000275493",
        preferred_name="EGFR",
        is_seed=True,
    )

    graph.add_node(
        "UNKNOWN",
        gene_symbol="UNKNOWN",
        string_id="9606.ENSP00000000001",
        preferred_name="UNKNOWN",
        is_seed=False,
    )

    graph.add_edge("TP53", "EGFR")

    return graph


def mock_response(results):
    """Create a mock HTTP response."""
    class MockResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return results

    return MockResponse()


def test_extract_ensembl_ids_from_dict():
    """Extract an Ensembl ID from a dictionary."""
    result = _extract_ensembl_ids(
        {"gene": "ENSG00000141510"}
    )

    assert result == ["ENSG00000141510"]


def test_extract_ensembl_ids_from_list():
    """Extract multiple Ensembl IDs from a list."""
    result = _extract_ensembl_ids(
        [
            {"gene": "ENSG00000141510"},
            {"gene": "ENSG00000141511"},
        ]
    )

    assert result == [
        "ENSG00000141510",
        "ENSG00000141511",
    ]


def test_extract_ensembl_ids_from_string():
    """Handle a direct Ensembl identifier string."""
    result = _extract_ensembl_ids(
        "ENSG00000141510"
    )

    assert result == ["ENSG00000141510"]


def test_extract_ensembl_ids_empty():
    """Return an empty list when no Ensembl ID is available."""
    assert _extract_ensembl_ids(None) == []


def test_extract_candidate_ids():
    """Extract unique identifiers from multiple hits."""
    hits = [
        {"entrezgene": 7157},
        {"entrezgene": 7157},
        {"entrezgene": 1017},
    ]

    result = _extract_candidate_ids(
        hits,
        "entrezgene",
    )

    assert result == ["1017", "7157"]


def test_mapping_success(monkeypatch):
    """Test successful mapping of network proteins."""
    graph = create_test_graph()

    api_results = [
        {
            "query": ["TP53", "9606"],
            "_id": "7157",
            "symbol": "TP53",
            "name": "tumor protein p53",
            "taxid": 9606,
            "entrezgene": 7157,
            "ensembl": {
                "gene": "ENSG00000141510"
            },
        },
        {
            "query": ["EGFR", "9606"],
            "_id": "1956",
            "symbol": "EGFR",
            "name": "epidermal growth factor receptor",
            "taxid": 9606,
            "entrezgene": 1956,
            "ensembl": {
                "gene": "ENSG00000146648"
            },
        },
        {
            "query": ["UNKNOWN", "9606"],
            "notfound": True,
        },
    ]

    monkeypatch.setattr(
        "ppi_analysis.mapping.requests.post",
        lambda *args, **kwargs: mock_response(api_results),
    )

    result = map_network_proteins(graph)

    assert len(result) == 3
    assert list(result.columns) == MAPPING_COLUMNS

    tp53 = result[result["protein_id"] == "TP53"].iloc[0]

    assert tp53["mapping_status"] == "mapped"
    assert tp53["gene_symbol"] == "TP53"
    assert tp53["preferred_name"] == "TP53"
    assert tp53["gene_name"] == "tumor protein p53"
    assert tp53["entrez_gene_id"] == "7157"
    assert tp53["ensembl_gene_id"] == "ENSG00000141510"

    egfr = result[result["protein_id"] == "EGFR"].iloc[0]

    assert egfr["preferred_name"] == "EGFR"
    assert egfr["gene_name"] == "epidermal growth factor receptor"

    unknown = result[
        result["protein_id"] == "UNKNOWN"
    ].iloc[0]

    assert unknown["mapping_status"] == "unmapped"
    assert unknown["preferred_name"] == "UNKNOWN"
    assert pd.isna(unknown["gene_name"])
    assert pd.isna(unknown["entrez_gene_id"])


def test_mapping_preserves_string_preferred_name(monkeypatch):
    """MyGene gene names should not overwrite STRING preferred names."""
    graph = nx.Graph()

    graph.add_node(
        "TP53",
        gene_symbol="TP53",
        string_id="9606.ENSP00000269305",
        preferred_name="P53",
    )

    api_results = [
        {
            "query": ["TP53", "9606"],
            "_id": "7157",
            "symbol": "TP53",
            "name": "tumor protein p53",
            "taxid": 9606,
            "entrezgene": 7157,
        }
    ]

    monkeypatch.setattr(
        "ppi_analysis.mapping.requests.post",
        lambda *args, **kwargs: mock_response(api_results),
    )

    result = map_network_proteins(graph)

    assert result.iloc[0]["preferred_name"] == "P53"
    assert result.iloc[0]["gene_name"] == "tumor protein p53"


def test_mapping_ambiguous(monkeypatch):
    """Test handling of multiple valid gene matches."""
    graph = nx.Graph()

    graph.add_node(
        "TP53",
        gene_symbol="TP53",
        string_id="9606.ENSP00000269305",
        preferred_name="TP53",
    )

    api_results = [
        {
            "query": ["TP53", "9606"],
            "_id": "7157",
            "symbol": "TP53",
            "name": "tumor protein p53",
            "taxid": 9606,
            "entrezgene": 7157,
            "ensembl": {
                "gene": "ENSG00000141510"
            },
        },
        {
            "query": ["TP53", "9606"],
            "_id": "9999",
            "symbol": "TP53",
            "name": "another TP53 record",
            "taxid": 9606,
            "entrezgene": 9999,
            "ensembl": {
                "gene": "ENSG00000999999"
            },
        },
    ]

    monkeypatch.setattr(
        "ppi_analysis.mapping.requests.post",
        lambda *args, **kwargs: mock_response(api_results),
    )

    result = map_network_proteins(graph)

    assert len(result) == 1
    assert result.iloc[0]["mapping_status"] == "ambiguous"
    assert result.iloc[0]["preferred_name"] == "TP53"
    assert result.iloc[0]["gene_name"] == (
        "another TP53 record;tumor protein p53"
    )
    assert result.iloc[0]["entrez_gene_id"] == "7157;9999"


def test_mapping_filters_wrong_organism(monkeypatch):
    """Ignore results belonging to a different organism."""
    graph = nx.Graph()

    graph.add_node(
        "TP53",
        gene_symbol="TP53",
        string_id="9606.ENSP00000269305",
        preferred_name="TP53",
    )

    api_results = [
        {
            "query": ["TP53", "9606"],
            "_id": "24842",
            "symbol": "Tp53",
            "name": "tumor protein p53",
            "taxid": 10116,
            "entrezgene": 24842,
        }
    ]

    monkeypatch.setattr(
        "ppi_analysis.mapping.requests.post",
        lambda *args, **kwargs: mock_response(api_results),
    )

    result = map_network_proteins(graph)

    assert result.iloc[0]["mapping_status"] == "unmapped"


def test_mapping_empty_graph():
    """Return an empty DataFrame for an empty graph."""
    result = map_network_proteins(nx.Graph())

    assert result.empty
    assert list(result.columns) == MAPPING_COLUMNS


def test_mapping_batches_requests(monkeypatch):
    """Submit gene symbols in separate batches."""
    graph = nx.Graph()

    for index in range(5):
        symbol = f"GENE{index}"
        graph.add_node(
            symbol,
            gene_symbol=symbol,
            string_id=f"9606.ENS{index}",
            preferred_name=symbol,
        )

    calls = []

    def fake_post(*args, **kwargs):
        calls.append(kwargs["json"]["q"])
        return mock_response([])

    monkeypatch.setattr(
        "ppi_analysis.mapping.requests.post",
        fake_post,
    )

    result = map_network_proteins(
        graph,
        batch_size=2,
    )

    assert len(result) == 5
    assert len(calls) == 3
    assert [len(batch) for batch in calls] == [2, 2, 1]


@pytest.mark.parametrize(
    "kwargs, expected_exception",
    [
        ({"species": "9606"}, TypeError),
        ({"species": 0}, ValueError),
        ({"timeout": 0}, ValueError),
        ({"batch_size": 0}, ValueError),
        ({"batch_size": 5001}, ValueError),
        ({"batch_size": True}, TypeError),
    ],
)
def test_invalid_parameters(kwargs, expected_exception):
    """Reject invalid function parameters."""
    with pytest.raises(expected_exception):
        map_network_proteins(
            create_test_graph(),
            **kwargs,
        )


def test_directed_graph_rejected():
    """Reject directed graphs."""
    graph = nx.DiGraph()
    graph.add_node("TP53", gene_symbol="TP53")

    with pytest.raises(ValueError, match="undirected"):
        map_network_proteins(graph)


def test_invalid_gene_symbol_rejected():
    """Reject nodes without a valid gene symbol."""
    graph = nx.Graph()
    graph.add_node("TP53", gene_symbol="")

    with pytest.raises(ValueError, match="Invalid gene symbol"):
        map_network_proteins(graph)


def test_http_error(monkeypatch):
    """Raise RuntimeError when the API request fails."""
    graph = create_test_graph()

    def fake_post(*args, **kwargs):
        raise requests.exceptions.ConnectionError(
            "Connection failed"
        )

    monkeypatch.setattr(
        "ppi_analysis.mapping.requests.post",
        fake_post,
    )

    with pytest.raises(RuntimeError, match="Failed to retrieve"):
        map_network_proteins(graph)


def test_invalid_json(monkeypatch):
    """Raise RuntimeError when the API returns invalid JSON."""
    graph = create_test_graph()

    class InvalidJSONResponse:
        def raise_for_status(self):
            return None

        def json(self):
            raise ValueError("Invalid JSON")

    monkeypatch.setattr(
        "ppi_analysis.mapping.requests.post",
        lambda *args, **kwargs: InvalidJSONResponse(),
    )

    with pytest.raises(RuntimeError, match="invalid JSON"):
        map_network_proteins(graph)


def test_unexpected_response_format(monkeypatch):
    """Reject an unexpected API response structure."""
    graph = create_test_graph()

    monkeypatch.setattr(
        "ppi_analysis.mapping.requests.post",
        lambda *args, **kwargs: mock_response(
            {"unexpected": "response"}
        ),
    )

    with pytest.raises(RuntimeError, match="unexpected response"):
        map_network_proteins(graph)
