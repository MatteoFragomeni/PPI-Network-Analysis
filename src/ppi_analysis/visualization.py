
"""Interactive and statistical visualizations for PPI networks."""

import logging
import math
from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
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


# ---------------------------------------------------------------------
# Shared validation and plotting utilities
# ---------------------------------------------------------------------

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


def _validate_metric_table(
    metrics: pd.DataFrame,
    required_columns: set[str],
) -> None:
    """Validate a metric table used to generate statistical plots."""

    if not isinstance(metrics, pd.DataFrame):
        raise TypeError("metrics must be a pandas DataFrame.")

    missing_columns = required_columns.difference(metrics.columns)
    if missing_columns:
        raise ValueError(
            "metrics is missing required columns: "
            f"{sorted(missing_columns)}."
        )

    if metrics["protein"].isna().any():
        raise ValueError("metrics contains missing protein identifiers.")

    if metrics["protein"].duplicated().any():
        raise ValueError("metrics contains duplicated protein identifiers.")


def _validate_html_output(output_file: str | Path) -> Path:
    """Validate an HTML output path."""

    if not isinstance(output_file, (str, Path)):
        raise TypeError("output_file must be a string or Path.")

    output_path = Path(output_file)

    if output_path.suffix.lower() != ".html":
        raise ValueError("output_file must have an .html extension.")

    return output_path


def _validate_numeric_metric(
    metrics: pd.DataFrame,
    column: str,
) -> pd.Series:
    """Return a validated numeric metric column."""

    try:
        values = pd.to_numeric(metrics[column], errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Metric '{column}' must contain numeric values."
        ) from error

    if values.isna().any():
        raise ValueError(
            f"Metric '{column}' contains missing values."
        )

    if not values.map(math.isfinite).all():
        raise ValueError(
            f"Metric '{column}' contains non-finite values."
        )

    if (values < 0).any():
        raise ValueError(
            f"Metric '{column}' cannot contain negative values."
        )

    return values.astype(float)


def _write_plotly_figure(
    figure: go.Figure,
    output_file: str | Path,
) -> Path:
    """Save a Plotly figure as a self-contained offline HTML page.

    Plotly JavaScript is stored once in the output directory and shared
    by all HTML visualizations generated in that directory.
    """

    output_path = _validate_html_output(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure.write_html(
        str(output_path),
        full_html=True,
        include_plotlyjs="directory",
        config={
            "responsive": True,
            "displaylogo": False,
        },
    )

    logger.info("Plotly visualization saved to %s.", output_path)

    return output_path


def _create_distribution_plot(
    metrics: pd.DataFrame,
    metric_column: str,
    title: str,
    x_axis_title: str,
    output_file: str | Path,
) -> Path:
    """Create and save a histogram for a network metric."""

    _validate_metric_table(
        metrics,
        {"protein", metric_column},
    )

    values = _validate_numeric_metric(metrics, metric_column)

    number_of_bins = (
        min(30, max(5, int(math.sqrt(len(values)))))
        if len(values) > 0
        else 10
    )

    figure = go.Figure()

    figure.add_trace(
        go.Histogram(
            x=values,
            nbinsx=number_of_bins,
            marker={
                "color": "#4c78a8",
                "line": {
                    "color": "#ffffff",
                    "width": 1,
                },
            },
            hovertemplate=(
                f"{x_axis_title}: %{{x}}"
                "<br>Number of proteins: %{y}"
                "<extra></extra>"
            ),
        )
    )

    figure.update_layout(
        title={
            "text": title,
            "x": 0.5,
            "xanchor": "center",
        },
        xaxis_title=x_axis_title,
        yaxis_title="Number of proteins",
        template="plotly_white",
        bargap=0.08,
        height=500,
        margin={
            "l": 70,
            "r": 30,
            "t": 80,
            "b": 70,
        },
    )

    figure.update_xaxes(showgrid=False)
    figure.update_yaxes(
        rangemode="tozero",
        gridcolor="#e5e5e5",
    )

    return _write_plotly_figure(figure, output_file)


def _create_hub_ranking_plot(
    metrics: pd.DataFrame,
    hubs: pd.DataFrame,
    metric_column: str,
    title: str,
    x_axis_title: str,
    output_file: str | Path,
) -> Path:
    """Create and save a horizontal bar chart of ranked hub proteins."""

    _validate_metric_table(
        metrics,
        {"protein", metric_column},
    )

    if not isinstance(hubs, pd.DataFrame):
        raise TypeError("hubs must be a pandas DataFrame.")

    missing_columns = REQUIRED_HUB_COLUMNS.difference(hubs.columns)
    if missing_columns:
        raise ValueError(
            "hubs is missing required columns: "
            f"{sorted(missing_columns)}."
        )

    if hubs["protein"].isna().any():
        raise ValueError("hubs contains missing protein identifiers.")

    if hubs["protein"].duplicated().any():
        raise ValueError("hubs contains duplicated protein identifiers.")

    try:
        ranks = pd.to_numeric(hubs["rank"], errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError("Hub ranks must be numeric.") from error

    if ranks.isna().any() or not ranks.map(math.isfinite).all():
        raise ValueError("Hub ranks must be finite and non-missing.")

    if (ranks <= 0).any():
        raise ValueError("Hub ranks must be greater than zero.")

    metric_values = _validate_numeric_metric(
        metrics,
        metric_column,
    )

    metric_lookup = pd.Series(
        metric_values.to_numpy(),
        index=metrics["protein"],
    )

    unknown_proteins = set(hubs["protein"]).difference(metric_lookup.index)

    if unknown_proteins:
        raise ValueError(
            "Hub proteins are absent from metrics: "
            f"{sorted(unknown_proteins)}."
        )

    plot_data = hubs[["protein"]].copy()
    plot_data["rank"] = ranks.to_numpy()
    plot_data["metric_value"] = (
        plot_data["protein"].map(metric_lookup).astype(float)
    )

    plot_data = plot_data.sort_values(
        ["rank", "protein"],
        ascending=[True, True],
    )

    # Reversing the arrays places rank 1 at the top of the horizontal chart.
    proteins = plot_data["protein"].astype(str).tolist()[::-1]
    values = plot_data["metric_value"].tolist()[::-1]
    rank_values = plot_data["rank"].tolist()[::-1]

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            x=values,
            y=proteins,
            orientation="h",
            marker_color="#4c78a8",
            customdata=rank_values,
            hovertemplate=(
                "Protein: %{y}"
                "<br>Rank: %{customdata}"
                f"<br>{x_axis_title}: %{{x}}"
                "<extra></extra>"
            ),
        )
    )

    figure.update_layout(
        title={
            "text": title,
            "x": 0.5,
            "xanchor": "center",
        },
        xaxis_title=x_axis_title,
        yaxis_title="Protein",
        template="plotly_white",
        height=max(400, 35 * len(proteins) + 150),
        margin={
            "l": 120,
            "r": 40,
            "t": 80,
            "b": 70,
        },
        showlegend=False,
    )

    figure.update_xaxes(
        rangemode="tozero",
        gridcolor="#e5e5e5",
    )
    figure.update_yaxes(
        categoryorder="array",
        categoryarray=proteins,
        showgrid=False,
    )

    return _write_plotly_figure(figure, output_file)


# ---------------------------------------------------------------------
# Interactive PyVis network
# ---------------------------------------------------------------------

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


# ---------------------------------------------------------------------
# Network metric distributions
# ---------------------------------------------------------------------

def plot_degree_distribution(
    metrics: pd.DataFrame,
    output_file: str | Path,
) -> Path:
    """Plot the distribution of node degree values."""

    return _create_distribution_plot(
        metrics=metrics,
        metric_column="degree",
        title="Degree distribution",
        x_axis_title="Degree",
        output_file=output_file,
    )


def plot_betweenness_distribution(
    metrics: pd.DataFrame,
    output_file: str | Path,
) -> Path:
    """Plot the distribution of betweenness centrality values."""

    return _create_distribution_plot(
        metrics=metrics,
        metric_column="betweenness_centrality",
        title="Betweenness centrality distribution",
        x_axis_title="Betweenness centrality",
        output_file=output_file,
    )


def plot_clustering_distribution(
    metrics: pd.DataFrame,
    output_file: str | Path,
) -> Path:
    """Plot the distribution of clustering coefficient values."""

    _validate_metric_table(
        metrics,
        {"protein", "clustering_coefficient"},
    )

    values = _validate_numeric_metric(
        metrics,
        "clustering_coefficient",
    )

    if (values > 1).any():
        raise ValueError(
            "Clustering coefficients must be between zero and one."
        )

    return _create_distribution_plot(
        metrics=metrics,
        metric_column="clustering_coefficient",
        title="Clustering coefficient distribution",
        x_axis_title="Clustering coefficient",
        output_file=output_file,
    )


# ---------------------------------------------------------------------
# Hub ranking plots
# ---------------------------------------------------------------------

def plot_degree_hubs(
    metrics: pd.DataFrame,
    hubs: pd.DataFrame,
    output_file: str | Path,
) -> Path:
    """Plot degree values for proteins selected as degree hubs."""

    return _create_hub_ranking_plot(
        metrics=metrics,
        hubs=hubs,
        metric_column="degree",
        title="Top proteins ranked by degree",
        x_axis_title="Degree",
        output_file=output_file,
    )


def plot_betweenness_hubs(
    metrics: pd.DataFrame,
    hubs: pd.DataFrame,
    output_file: str | Path,
) -> Path:
    """Plot betweenness values for proteins selected as betweenness hubs."""

    return _create_hub_ranking_plot(
        metrics=metrics,
        hubs=hubs,
        metric_column="betweenness_centrality",
        title="Top proteins ranked by betweenness centrality",
        x_axis_title="Betweenness centrality",
        output_file=output_file,
    )
