
"""Network metrics calculation for PPI analysis."""

import logging

import networkx as nx
import pandas as pd


logger = logging.getLogger(__name__)


def _validate_graph(graph: nx.Graph) -> None:
    """Validate that the input is an undirected, simple NetworkX graph."""
    if not isinstance(graph, nx.Graph):
        raise TypeError("graph must be a NetworkX Graph.")

    if graph.is_directed():
        raise ValueError("The input graph must be undirected.")

    if graph.is_multigraph():
        raise ValueError("The input graph must be a simple graph.")


def calculate_node_metrics(graph: nx.Graph) -> pd.DataFrame:
    """Calculate centrality and clustering metrics for every protein.

    Parameters
    ----------
    graph : networkx.Graph
        Undirected PPI graph with Gene Symbols as node identifiers.

    Returns
    -------
    pandas.DataFrame
        One row per protein, containing:
        - protein
        - degree
        - degree_centrality
        - betweenness_centrality
        - clustering_coefficient
    """
    _validate_graph(graph)

    if graph.number_of_nodes() == 0:
        return pd.DataFrame(
            columns=[
                "protein",
                "degree",
                "degree_centrality",
                "betweenness_centrality",
                "clustering_coefficient",
            ]
        )

    degrees = dict(graph.degree())
    degree_centrality = nx.degree_centrality(graph)
    betweenness = nx.betweenness_centrality(
        graph,
        normalized=True,
        weight=None,
    )
    clustering = nx.clustering(graph, weight=None)

    metrics = pd.DataFrame(
        {
            "protein": list(graph.nodes),
            "degree": [degrees[node] for node in graph.nodes],
            "degree_centrality": [
                degree_centrality[node] for node in graph.nodes
            ],
            "betweenness_centrality": [
                betweenness[node] for node in graph.nodes
            ],
            "clustering_coefficient": [
                clustering[node] for node in graph.nodes
            ],
        }
    )

    logger.info(
        "Calculated network metrics for %d proteins.",
        graph.number_of_nodes(),
    )

    return metrics


def calculate_network_summary(graph: nx.Graph) -> dict:
    """Calculate global statistics describing the PPI network.

    Parameters
    ----------
    graph : networkx.Graph
        Undirected PPI graph.

    Returns
    -------
    dict
        Global network statistics, including node and edge counts,
        density, average degree, average clustering, connected
        components, largest component and isolated nodes.
    """
    _validate_graph(graph)

    number_of_nodes = graph.number_of_nodes()
    number_of_edges = graph.number_of_edges()

    if number_of_nodes == 0:
        return {
            "number_of_nodes": 0,
            "number_of_edges": 0,
            "density": 0.0,
            "average_degree": 0.0,
            "average_clustering": 0.0,
            "number_of_connected_components": 0,
            "largest_component_size": 0,
            "number_of_isolated_nodes": 0,
        }

    components = list(nx.connected_components(graph))
    isolated_nodes = list(nx.isolates(graph))

    summary = {
        "number_of_nodes": number_of_nodes,
        "number_of_edges": number_of_edges,
        "density": nx.density(graph),
        "average_degree": sum(dict(graph.degree()).values())
        / number_of_nodes,
        "average_clustering": nx.average_clustering(
            graph,
            weight=None,
        ),
        "number_of_connected_components": len(components),
        "largest_component_size": max(len(component) for component in components),
        "number_of_isolated_nodes": len(isolated_nodes),
    }

    logger.info(
        "Calculated network summary: %d nodes, %d edges, %d components.",
        number_of_nodes,
        number_of_edges,
        len(components),
    )

    return summary
