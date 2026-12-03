
"""Tests for PPI network metrics calculation."""

import networkx as nx
import pandas as pd
import pytest

from ppi_analysis.metrics import (
    calculate_node_metrics,
    calculate_network_summary,
)


@pytest.fixture
def example_graph():
    r"""Create a small graph with known metric values.

    Graph structure:
        A ----- B ----- D
         \     /
          \   /
            C

        E (isolated)
    """
    graph = nx.Graph()

    graph.add_edges_from(
        [
            ("A", "B"),
            ("A", "C"),
            ("B", "C"),
            ("B", "D"),
        ]
    )

    graph.add_node("E")

    return graph


def test_calculate_node_metrics_returns_dataframe(example_graph):
    """Node metrics should be returned as a pandas DataFrame."""
    metrics = calculate_node_metrics(example_graph)

    assert isinstance(metrics, pd.DataFrame)
    assert len(metrics) == 5

    expected_columns = {
        "protein",
        "degree",
        "degree_centrality",
        "betweenness_centrality",
        "clustering_coefficient",
    }

    assert set(metrics.columns) == expected_columns


def test_degree_values(example_graph):
    """Degree should correspond to the number of neighboring nodes."""
    metrics = calculate_node_metrics(example_graph)
    metrics = metrics.set_index("protein")

    assert metrics.loc["A", "degree"] == 2
    assert metrics.loc["B", "degree"] == 3
    assert metrics.loc["C", "degree"] == 2
    assert metrics.loc["D", "degree"] == 1
    assert metrics.loc["E", "degree"] == 0


def test_degree_centrality_values(example_graph):
    """Degree centrality should be normalized by N - 1."""
    metrics = calculate_node_metrics(example_graph)
    metrics = metrics.set_index("protein")

    assert metrics.loc["A", "degree_centrality"] == pytest.approx(0.5)
    assert metrics.loc["B", "degree_centrality"] == pytest.approx(0.75)
    assert metrics.loc["C", "degree_centrality"] == pytest.approx(0.5)
    assert metrics.loc["D", "degree_centrality"] == pytest.approx(0.25)
    assert metrics.loc["E", "degree_centrality"] == pytest.approx(0.0)


def test_betweenness_centrality_values(example_graph):
    """Betweenness should identify B as the main bridge in this graph."""
    metrics = calculate_node_metrics(example_graph)
    metrics = metrics.set_index("protein")

    assert metrics.loc["A", "betweenness_centrality"] == pytest.approx(0.0)
    assert metrics.loc["B", "betweenness_centrality"] == pytest.approx(1 / 3)
    assert metrics.loc["C", "betweenness_centrality"] == pytest.approx(0.0)
    assert metrics.loc["D", "betweenness_centrality"] == pytest.approx(0.0)
    assert metrics.loc["E", "betweenness_centrality"] == pytest.approx(0.0)


def test_clustering_coefficient_values(example_graph):
    """Clustering should reflect connections among neighboring nodes."""
    metrics = calculate_node_metrics(example_graph)
    metrics = metrics.set_index("protein")

    assert metrics.loc["A", "clustering_coefficient"] == pytest.approx(1.0)
    assert metrics.loc["B", "clustering_coefficient"] == pytest.approx(1 / 3)
    assert metrics.loc["C", "clustering_coefficient"] == pytest.approx(1.0)
    assert metrics.loc["D", "clustering_coefficient"] == pytest.approx(0.0)
    assert metrics.loc["E", "clustering_coefficient"] == pytest.approx(0.0)


def test_calculate_node_metrics_empty_graph():
    """An empty graph should return an empty DataFrame with the right columns."""
    graph = nx.Graph()

    metrics = calculate_node_metrics(graph)

    assert isinstance(metrics, pd.DataFrame)
    assert metrics.empty
    assert list(metrics.columns) == [
        "protein",
        "degree",
        "degree_centrality",
        "betweenness_centrality",
        "clustering_coefficient",
    ]


def test_calculate_network_summary(example_graph):
    """Global network statistics should match the expected values."""
    summary = calculate_network_summary(example_graph)

    assert summary["number_of_nodes"] == 5
    assert summary["number_of_edges"] == 4
    assert summary["density"] == pytest.approx(0.4)
    assert summary["average_degree"] == pytest.approx(1.6)
    assert summary["average_clustering"] == pytest.approx(7 / 15)
    assert summary["number_of_connected_components"] == 2
    assert summary["largest_component_size"] == 4
    assert summary["number_of_isolated_nodes"] == 1


def test_calculate_network_summary_empty_graph():
    """An empty graph should return zero-valued summary statistics."""
    graph = nx.Graph()

    summary = calculate_network_summary(graph)

    assert summary == {
        "number_of_nodes": 0,
        "number_of_edges": 0,
        "density": 0.0,
        "average_degree": 0.0,
        "average_clustering": 0.0,
        "number_of_connected_components": 0,
        "largest_component_size": 0,
        "number_of_isolated_nodes": 0,
    }


def test_calculate_network_summary_single_node():
    """A graph with one isolated node should have valid statistics."""
    graph = nx.Graph()
    graph.add_node("TP53")

    summary = calculate_network_summary(graph)

    assert summary["number_of_nodes"] == 1
    assert summary["number_of_edges"] == 0
    assert summary["density"] == 0.0
    assert summary["average_degree"] == 0.0
    assert summary["average_clustering"] == 0.0
    assert summary["number_of_connected_components"] == 1
    assert summary["largest_component_size"] == 1
    assert summary["number_of_isolated_nodes"] == 1


def test_directed_graph_raises_error():
    """Directed graphs should not be accepted."""
    graph = nx.DiGraph()
    graph.add_edge("A", "B")

    with pytest.raises(ValueError, match="must be undirected"):
        calculate_node_metrics(graph)

    with pytest.raises(ValueError, match="must be undirected"):
        calculate_network_summary(graph)


def test_multigraph_raises_error():
    """Multigraphs should not be accepted."""
    graph = nx.MultiGraph()
    graph.add_edge("A", "B")
    graph.add_edge("A", "B")

    with pytest.raises(ValueError, match="must be a simple graph"):
        calculate_node_metrics(graph)

    with pytest.raises(ValueError, match="must be a simple graph"):
        calculate_network_summary(graph)


def test_invalid_graph_type_raises_error():
    """Input must be a NetworkX graph."""
    with pytest.raises(TypeError, match="must be a NetworkX Graph"):
        calculate_node_metrics(None)

    with pytest.raises(TypeError, match="must be a NetworkX Graph"):
        calculate_network_summary(None)
