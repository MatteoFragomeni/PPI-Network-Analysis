
"""Interactive visualization of protein-protein interaction networks."""


import logging
import math
from pathlib import Path

import networkx as nx
import pandas as pd
from pyvis.network import Network


logger = logging.getLogger(__name__)

REQUIRED_METRIC_COLUMNS = {
    "protein",
    "degree",
    "betweenness_centrality",
}

REQUIRED_HUB_COLUMNS = {"protein", "rank"}

EVIDENCE_ATTRIBUTES = (
    "neighborhood",
    "fusion",
    "phylogenetic_profile",
    "coexpression",
    "experimental",
    "database",
    "textmining",
)


def _validate_visualization_inputs(
    graph: nx.Graph,
    metrics: pd.DataFrame,
    hubs: dict[str, pd.DataFrame],
    output_file: str | Path,
) -> Path:
    """Validate graph, metrics, hub tables and output path."""

    if not isinstance(graph, nx.Graph):
        raise TypeError("graph must be a NetworkX graph.")

    if graph.is_directed():
        raise ValueError("graph must be undirected.")

    if graph.is_multigraph():
        raise ValueError("graph must be a simple graph, not a multigraph.")

    if not isinstance(metrics, pd.DataFrame):
        raise TypeError("metrics must be a pandas DataFrame.")

    missing_metrics = REQUIRED_METRIC_COLUMNS.difference(metrics.columns)
    if missing_metrics:
        raise ValueError(
            "metrics is missing required columns: "
            f"{sorted(missing_metrics)}."
        )

    if metrics["protein"].isna().any():
        raise ValueError("metrics contains missing protein identifiers.")

    if metrics["protein"].duplicated().any():
        raise ValueError("metrics contains duplicated protein identifiers.")

    if not isinstance(hubs, dict):
        raise TypeError("hubs must be a dictionary.")

    required_hub_keys = {"degree_hubs", "betweenness_hubs"}
    if set(hubs) != required_hub_keys:
        raise ValueError(
            "hubs must contain exactly 'degree_hubs' and "
            "'betweenness_hubs'."
        )

    for key, table in hubs.items():
        if not isinstance(table, pd.DataFrame):
            raise TypeError(f"hubs['{key}'] must be a pandas DataFrame.")

        missing_columns = REQUIRED_HUB_COLUMNS.difference(table.columns)
        if missing_columns:
            raise ValueError(
                f"hubs['{key}'] is missing required columns: "
                f"{sorted(missing_columns)}."
            )

        if table["protein"].isna().any():
            raise ValueError(f"hubs['{key}'] contains missing proteins.")

        if table["protein"].duplicated().any():
            raise ValueError(f"hubs['{key}'] contains duplicated proteins.")

    if not isinstance(output_file, (str, Path)):
        raise TypeError("output_file must be a string or Path.")

    output_path = Path(output_file)

    if output_path.suffix.lower() != ".html":
        raise ValueError("output_file must have an .html extension.")

    metric_proteins = set(metrics["protein"])
    graph_proteins = set(graph.nodes)

    missing_nodes = graph_proteins.difference(metric_proteins)
    if missing_nodes:
        raise ValueError(
            "metrics does not contain values for all graph nodes: "
            f"{sorted(missing_nodes)}."
        )

    for key, table in hubs.items():
        unknown_hubs = set(table["protein"]).difference(graph_proteins)
        if unknown_hubs:
            raise ValueError(
                f"hubs['{key}'] contains proteins absent from the graph: "
                f"{sorted(unknown_hubs)}."
            )

    return output_path


def _format_node_title(
    protein: str,
    attributes: dict,
    degree: float,
    betweenness: float,
    degree_rank: int | None,
    betweenness_rank: int | None,
) -> str:
    """Build a plain-text tooltip containing node metadata."""

    def safe(value) -> str:
        if value is None or pd.isna(value):
            return "Not available"
        return str(value)

    title_lines = [
        f"Protein: {safe(protein)}",
        f"STRING ID: {safe(attributes.get('string_id'))}",
        f"Preferred name: {safe(attributes.get('preferred_name'))}",
        f"Degree: {degree:g}",
        f"Betweenness: {betweenness:.6g}",
        f"Seed protein: {safe(attributes.get('is_seed'))}",
        f"Mapped: {safe(attributes.get('is_mapped'))}",
    ]

    if degree_rank is not None:
        title_lines.append(f"Degree hub rank: {degree_rank}")

    if betweenness_rank is not None:
        title_lines.append(
            f"Betweenness hub rank: {betweenness_rank}"
        )

    return " | ".join(title_lines)


def _format_edge_title(attributes: dict) -> str:
    """Build a plain-text tooltip containing interaction evidence."""

    score = attributes.get("combined_score")

    if score is None or pd.isna(score):
        score_text = "Not available"
    else:
        score_text = str(score)

    title_lines = [
        f"Combined score: {score_text}"
    ]

    for evidence in EVIDENCE_ATTRIBUTES:
        value = attributes.get(evidence)

        if value is not None and not pd.isna(value):
            title_lines.append(f"{evidence}: {value}")

    return " | ".join(title_lines)


def create_interactive_network(
    graph: nx.Graph,
    metrics: pd.DataFrame,
    hubs: dict[str, pd.DataFrame],
    output_file: str | Path,
) -> Path:
    """Create and save an interactive HTML representation of a PPI network.

    Node size is proportional to degree. Node fill color distinguishes
    seed proteins from additional interactors. Border color identifies
    degree hubs, betweenness hubs or proteins selected by both methods.

    Edge thickness is proportional to the STRING combined score.

    Parameters
    ----------
    graph : networkx.Graph
        Undirected PPI graph returned by build_ppi_graph().
    metrics : pandas.DataFrame
        Node-level metrics returned by calculate_node_metrics().
    hubs : dict
        Hub tables returned by identify_hubs(), with keys
        'degree_hubs' and 'betweenness_hubs'.
    output_file : str or pathlib.Path
        Destination HTML file.

    Returns
    -------
    pathlib.Path
        Path to the generated HTML file.

    Raises
    ------
    TypeError, ValueError
        If input objects or their contents are invalid.
    """

    output_path = _validate_visualization_inputs(
        graph=graph,
        metrics=metrics,
        hubs=hubs,
        output_file=output_file,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    metric_lookup = metrics.set_index("protein").to_dict("index")

    degree_hub_ranks = (
        hubs["degree_hubs"]
        .set_index("protein")["rank"]
        .to_dict()
    )

    betweenness_hub_ranks = (
        hubs["betweenness_hubs"]
        .set_index("protein")["rank"]
        .to_dict()
    )

    network = Network(
        height="800px",
        width="100%",
        directed=False,
        notebook=False,
        cdn_resources="in_line",
        bgcolor="#ffffff",
        font_color="#222222",
    )

    # Add protein nodes.
    for protein, attributes in graph.nodes(data=True):

        node_metrics = metric_lookup[protein]

        degree = float(node_metrics["degree"])
        betweenness = float(node_metrics["betweenness_centrality"])

        if (
            not math.isfinite(degree)
            or not math.isfinite(betweenness)
            or degree < 0
            or betweenness < 0
        ):
            raise ValueError(
                f"Invalid network metrics for protein '{protein}'."
            )

        is_seed = attributes.get("is_seed", False)

        if not isinstance(is_seed, bool):
            raise ValueError(
                f"Node '{protein}' has an invalid is_seed attribute."
            )

        if protein in degree_hub_ranks and protein in betweenness_hub_ranks:
            border_color = "#8e44ad"
        elif protein in degree_hub_ranks:
            border_color = "#2980b9"
        elif protein in betweenness_hub_ranks:
            border_color = "#e67e22"
        else:
            border_color = "#7f8c8d"

        fill_color = "#4c78a8" if is_seed else "#f2a541"

        node_title = _format_node_title(
            protein=protein,
            attributes=attributes,
            degree=degree,
            betweenness=betweenness,
            degree_rank=degree_hub_ranks.get(protein),
            betweenness_rank=betweenness_hub_ranks.get(protein),
        )

        network.add_node(
            n_id=str(protein),
            label="",
            title=node_title,
            size=10 + 5 * math.sqrt(degree),
            color={
                "background": fill_color,
                "border": border_color,
                "highlight": {
                    "background": fill_color,
                    "border": border_color,
                },
                "hover": {
                    "background": fill_color,
                    "border": border_color,
                },
            },
            borderWidth=3 if border_color != "#7f8c8d" else 1,
            font={"size": 14},
        )

    # Add undirected interaction edges.
    for protein_a, protein_b, attributes in graph.edges(data=True):

        score = attributes.get("combined_score")

        if score is None or pd.isna(score):
            edge_width = 1.0
        else:
            score = float(score)

            if not math.isfinite(score) or not 0 <= score <= 1000:
                raise ValueError(
                    f"Invalid combined score for edge "
                    f"'{protein_a}' - '{protein_b}'."
                )

            edge_width = 1.0 + 4.0 * score / 1000.0

        network.add_edge(
            str(protein_a),
            str(protein_b),
            width=0.5 + 2.0 * (edge_width - 1.0) / 4.0,
            title=_format_edge_title(attributes),
            color={
                "color": "rgba(140, 140, 140, 0.30)",
                "highlight": "rgba(100, 100, 100, 0.65)",
                "hover": "rgba(100, 100, 100, 0.65)",
                "inherit": False,
            },
        )

    # Configure the interactive force-directed layout.
    network.set_options(
        """
        {
        "physics": {
            "enabled": true,
            "solver": "barnesHut",
            "barnesHut": {
            "gravitationalConstant": -5000,
            "centralGravity": 0.1,
            "springLength": 180,
            "springConstant": 0.03,
            "damping": 0.2
            },
            "stabilization": {
            "enabled": true,
            "iterations": 1500
            }
        },
        "interaction": {
            "hover": true,
            "navigationButtons": true,
            "keyboard": true
        },
        "edges": {
            "smooth": {
            "enabled": false
            }
        }
        }
        """
    )

    html_content = network.generate_html(notebook=False)

    output_path.write_text(
        html_content,
        encoding="utf-8",
    )

    logger.info(
        "Interactive PPI network saved to %s (%d nodes, %d edges).",
        output_path,
        graph.number_of_nodes(),
        graph.number_of_edges(),
    )

    return output_path
