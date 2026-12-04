
import json
import re

import networkx as nx
import pandas as pd
import pytest

from ppi_analysis.visualization import (
    _format_edge_title,
    _format_node_title,
    create_interactive_network,
    plot_betweenness_distribution,
    plot_betweenness_hubs,
    plot_clustering_distribution,
    plot_degree_distribution,
    plot_degree_hubs,
)

def extract_pyvis_dataset(html_content: str, dataset_name: str) -> list:
    """Extract a serialized PyVis node or edge dataset from HTML."""

    pattern = (
        rf"{dataset_name}\s*=\s*new vis\.DataSet\((.*?)\);"
    )

    match = re.search(pattern, html_content, re.DOTALL)

    if match is None:
        raise AssertionError(
            f"Could not find the PyVis {dataset_name} dataset."
        )

    return json.loads(match.group(1))


@pytest.fixture
def test_graph():
    """Create a small synthetic undirected PPI network."""

    graph = nx.Graph()

    graph.add_node(
        "TP53",
        string_id="9606.ENSP00000269305",
        preferred_name="TP53",
        is_seed=True,
        is_mapped=True,
    )
    graph.add_node(
        "EGFR",
        string_id="9606.ENSP00000275493",
        preferred_name="EGFR",
        is_seed=True,
        is_mapped=True,
    )
    graph.add_node(
        "MDM2",
        string_id="9606.ENSP00000258149",
        preferred_name="MDM2",
        is_seed=False,
        is_mapped=True,
    )
    graph.add_node(
        "BRCA1",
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


def test_creates_html_file(
    test_graph,
    test_metrics,
    test_hubs,
    tmp_path,
):
    """The function creates an HTML file in the requested directory."""

    output_file = tmp_path / "nested" / "network.html"

    result = create_interactive_network(
        graph=test_graph,
        metrics=test_metrics,
        hubs=test_hubs,
        output_file=output_file,
    )

    assert result == output_file
    assert output_file.is_file()
    assert output_file.stat().st_size > 0


def test_returns_path_object(
    test_graph,
    test_metrics,
    test_hubs,
    tmp_path,
):
    """The function returns a pathlib.Path object."""

    result = create_interactive_network(
        graph=test_graph,
        metrics=test_metrics,
        hubs=test_hubs,
        output_file=tmp_path / "network.html",
    )

    assert isinstance(result, type(tmp_path))


def test_html_contains_all_nodes_and_edges(
    test_graph,
    test_metrics,
    test_hubs,
    tmp_path,
):
    """All graph proteins and interactions are represented in the HTML."""

    output_file = tmp_path / "network.html"

    create_interactive_network(
        graph=test_graph,
        metrics=test_metrics,
        hubs=test_hubs,
        output_file=output_file,
    )

    html_content = output_file.read_text(encoding="utf-8")

    nodes = extract_pyvis_dataset(html_content, "nodes")
    edges = extract_pyvis_dataset(html_content, "edges")

    assert len(nodes) == test_graph.number_of_nodes()
    assert len(edges) == test_graph.number_of_edges()

    node_ids = {node["id"] for node in nodes}

    assert node_ids == set(test_graph.nodes)


def test_node_tooltips_contain_metadata(
    test_graph,
    test_metrics,
    test_hubs,
    tmp_path,
):
    """Node tooltips contain protein identifiers and network metrics."""

    output_file = tmp_path / "network.html"

    create_interactive_network(
        graph=test_graph,
        metrics=test_metrics,
        hubs=test_hubs,
        output_file=output_file,
    )

    html_content = output_file.read_text(encoding="utf-8")
    nodes = extract_pyvis_dataset(html_content, "nodes")

    tp53 = next(node for node in nodes if node["id"] == "TP53")

    expected_content = [
        "Protein: TP53",
        "STRING ID: 9606.ENSP00000269305",
        "Preferred name: TP53",
        "Degree: 2",
        "Betweenness: 0",
        "Seed protein: True",
        "Mapped: True",
        "Degree hub rank: 1",
        "Betweenness hub rank: 1",
    ]

    for item in expected_content:
        assert item in tp53["title"]


def test_edge_tooltips_contain_interaction_evidence(
    test_graph,
    test_metrics,
    test_hubs,
    tmp_path,
):
    """Edge tooltips contain combined score and available evidence."""

    output_file = tmp_path / "network.html"

    create_interactive_network(
        graph=test_graph,
        metrics=test_metrics,
        hubs=test_hubs,
        output_file=output_file,
    )

    html_content = output_file.read_text(encoding="utf-8")
    edges = extract_pyvis_dataset(html_content, "edges")

    tp53_egfr = next(
        edge
        for edge in edges
        if {edge["from"], edge["to"]} == {"TP53", "EGFR"}
    )

    assert "Combined score: 950" in tp53_egfr["title"]
    assert "experimental: 700" in tp53_egfr["title"]
    assert "database: 800" in tp53_egfr["title"]


def test_tooltips_use_plain_text():
    """Node and edge tooltips do not contain HTML formatting tags."""

    node_title = _format_node_title(
        protein="TP53",
        attributes={
            "string_id": "9606.ENSP00000269305",
            "preferred_name": "TP53",
            "is_seed": True,
            "is_mapped": True,
        },
        degree=2,
        betweenness=0.5,
        degree_rank=1,
        betweenness_rank=1,
    )

    edge_title = _format_edge_title(
        {
            "combined_score": 950,
            "experimental": 700,
            "database": 800,
        }
    )

    for title in (node_title, edge_title):
        assert "<b>" not in title
        assert "<br>" not in title
        assert "</b>" not in title

    assert "Protein: TP53" in node_title
    assert "Combined score: 950" in edge_title


def test_node_hub_colors_are_present(
    test_graph,
    test_metrics,
    test_hubs,
    tmp_path,
):
    """The HTML contains the expected hub border colors."""

    output_file = tmp_path / "network.html"

    create_interactive_network(
        graph=test_graph,
        metrics=test_metrics,
        hubs=test_hubs,
        output_file=output_file,
    )

    html_content = output_file.read_text(encoding="utf-8")
    nodes = extract_pyvis_dataset(html_content, "nodes")

    node_lookup = {node["id"]: node for node in nodes}

    assert node_lookup["TP53"]["color"]["border"] == "#8e44ad"
    assert node_lookup["EGFR"]["color"]["border"] == "#2980b9"
    assert node_lookup["MDM2"]["color"]["border"] == "#e67e22"
    assert node_lookup["BRCA1"]["color"]["border"] == "#7f8c8d"


def test_node_labels_are_hidden(
    test_graph,
    test_metrics,
    test_hubs,
    tmp_path,
):
    """Permanent node labels are disabled."""

    from unittest.mock import patch

    from ppi_analysis import visualization

    output_file = tmp_path / "network.html"

    original_add_node = visualization.Network.add_node
    captured_nodes = []

    def capture_add_node(self, *args, **kwargs):
        captured_nodes.append(kwargs.copy())
        return original_add_node(self, *args, **kwargs)

    with patch.object(
        visualization.Network,
        "add_node",
        capture_add_node,
    ):
        create_interactive_network(
            graph=test_graph,
            metrics=test_metrics,
            hubs=test_hubs,
            output_file=output_file,
        )

    assert len(captured_nodes) == test_graph.number_of_nodes()

    for node in captured_nodes:
        assert node["label"] == ""


def test_edges_use_transparent_colors(
    test_graph,
    test_metrics,
    test_hubs,
    tmp_path,
):
    """Edges use the configured transparent colors."""

    output_file = tmp_path / "network.html"

    create_interactive_network(
        graph=test_graph,
        metrics=test_metrics,
        hubs=test_hubs,
        output_file=output_file,
    )

    html_content = output_file.read_text(encoding="utf-8")
    edges = extract_pyvis_dataset(html_content, "edges")

    assert len(edges) == test_graph.number_of_edges()

    for edge in edges:
        assert edge["color"]["color"] == "rgba(140, 140, 140, 0.30)"
        assert edge["color"]["highlight"] == "rgba(100, 100, 100, 0.65)"


def test_html_is_saved_using_utf8(
    test_graph,
    test_metrics,
    test_hubs,
    tmp_path,
):
    """The generated HTML preserves Unicode characters."""

    unicode_name = "TP53 – tumor protein"
    test_graph.nodes["TP53"]["preferred_name"] = unicode_name

    output_file = tmp_path / "network.html"

    create_interactive_network(
        graph=test_graph,
        metrics=test_metrics,
        hubs=test_hubs,
        output_file=output_file,
    )

    html_content = output_file.read_text(encoding="utf-8")
    nodes = extract_pyvis_dataset(html_content, "nodes")

    tp53 = next(node for node in nodes if node["id"] == "TP53")

    assert unicode_name in tp53["title"]


def test_rejects_directed_graph(
    test_metrics,
    test_hubs,
    tmp_path,
):
    """Directed graphs are rejected."""

    graph = nx.DiGraph()
    graph.add_node("TP53")

    with pytest.raises(ValueError, match="undirected"):
        create_interactive_network(
            graph=graph,
            metrics=test_metrics,
            hubs=test_hubs,
            output_file=tmp_path / "network.html",
        )


def test_rejects_multigraph(
    test_metrics,
    test_hubs,
    tmp_path,
):
    """Multigraphs are rejected."""

    graph = nx.MultiGraph()
    graph.add_node("TP53")

    with pytest.raises(ValueError, match="simple graph"):
        create_interactive_network(
            graph=graph,
            metrics=test_metrics,
            hubs=test_hubs,
            output_file=tmp_path / "network.html",
        )


def test_rejects_missing_metric_columns(
    test_graph,
    test_hubs,
    tmp_path,
):
    """Missing required metric columns raise a ValueError."""

    metrics = pd.DataFrame({"protein": ["TP53"]})

    with pytest.raises(ValueError, match="missing required columns"):
        create_interactive_network(
            graph=test_graph,
            metrics=metrics,
            hubs=test_hubs,
            output_file=tmp_path / "network.html",
        )


def test_rejects_duplicate_protein_metrics(
    test_graph,
    test_metrics,
    test_hubs,
    tmp_path,
):
    """Duplicate protein identifiers in metrics are rejected."""

    metrics = pd.concat(
        [test_metrics, test_metrics.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="duplicated protein"):
        create_interactive_network(
            graph=test_graph,
            metrics=metrics,
            hubs=test_hubs,
            output_file=tmp_path / "network.html",
        )


def test_rejects_missing_graph_node_metrics(
    test_graph,
    test_metrics,
    test_hubs,
    tmp_path,
):
    """Every graph node must have corresponding metrics."""

    metrics = test_metrics[test_metrics["protein"] != "BRCA1"]

    with pytest.raises(ValueError, match="all graph nodes"):
        create_interactive_network(
            graph=test_graph,
            metrics=metrics,
            hubs=test_hubs,
            output_file=tmp_path / "network.html",
        )


def test_rejects_invalid_hub_keys(
    test_graph,
    test_metrics,
    tmp_path,
):
    """Hub dictionary must contain exactly the expected keys."""

    invalid_hubs = {"degree_hubs": pd.DataFrame()}

    with pytest.raises(ValueError, match="exactly"):
        create_interactive_network(
            graph=test_graph,
            metrics=test_metrics,
            hubs=invalid_hubs,
            output_file=tmp_path / "network.html",
        )


def test_rejects_hubs_not_present_in_graph(
    test_graph,
    test_metrics,
    test_hubs,
    tmp_path,
):
    """Hub proteins must belong to the graph."""

    invalid_hubs = {
        "degree_hubs": pd.DataFrame(
            {"protein": ["UNKNOWN"], "rank": [1]}
        ),
        "betweenness_hubs": test_hubs["betweenness_hubs"],
    }

    with pytest.raises(ValueError, match="absent from the graph"):
        create_interactive_network(
            graph=test_graph,
            metrics=test_metrics,
            hubs=invalid_hubs,
            output_file=tmp_path / "network.html",
        )


def test_rejects_non_html_output(
    test_graph,
    test_metrics,
    test_hubs,
    tmp_path,
):
    """Output path must have an HTML extension."""

    with pytest.raises(ValueError, match=r"\.html"):
        create_interactive_network(
            graph=test_graph,
            metrics=test_metrics,
            hubs=test_hubs,
            output_file=tmp_path / "network.csv",
        )


def test_rejects_invalid_node_metrics(
    test_graph,
    test_metrics,
    test_hubs,
    tmp_path,
):
    """Negative node metrics are rejected."""

    metrics = test_metrics.copy()
    metrics.loc[metrics["protein"] == "TP53", "degree"] = -1

    with pytest.raises(ValueError, match="Invalid network metrics"):
        create_interactive_network(
            graph=test_graph,
            metrics=metrics,
            hubs=test_hubs,
            output_file=tmp_path / "network.html",
        )


def test_rejects_invalid_edge_score(
    test_graph,
    test_metrics,
    test_hubs,
    tmp_path,
):
    """Combined scores outside the STRING range are rejected."""

    test_graph["TP53"]["EGFR"]["combined_score"] = 1200

    with pytest.raises(ValueError, match="Invalid combined score"):
        create_interactive_network(
            graph=test_graph,
            metrics=test_metrics,
            hubs=test_hubs,
            output_file=tmp_path / "network.html",
        )


# ---------------------------------------------------------------------
# Plotly metric distribution tests
# ---------------------------------------------------------------------

def test_creates_degree_distribution_plot(test_metrics, tmp_path):
    """The degree distribution is exported as an HTML visualization."""

    output_file = tmp_path / "degree_distribution.html"

    result = plot_degree_distribution(
        metrics=test_metrics,
        output_file=output_file,
    )

    assert result == output_file
    assert output_file.is_file()

    content = output_file.read_text(encoding="utf-8")

    assert "Degree distribution" in content
    assert "Degree" in content
    assert "Number of proteins" in content


def test_creates_betweenness_distribution_plot(test_metrics, tmp_path):
    """The betweenness distribution is exported as HTML."""

    output_file = tmp_path / "betweenness_distribution.html"

    result = plot_betweenness_distribution(
        metrics=test_metrics,
        output_file=output_file,
    )

    assert result == output_file
    assert output_file.is_file()

    content = output_file.read_text(encoding="utf-8")

    assert "Betweenness centrality distribution" in content
    assert "Betweenness centrality" in content


def test_creates_clustering_distribution_plot(test_metrics, tmp_path):
    """The clustering coefficient distribution is exported as HTML."""

    output_file = tmp_path / "clustering_distribution.html"

    result = plot_clustering_distribution(
        metrics=test_metrics,
        output_file=output_file,
    )

    assert result == output_file
    assert output_file.is_file()

    content = output_file.read_text(encoding="utf-8")

    assert "Clustering coefficient distribution" in content
    assert "Clustering coefficient" in content


# ---------------------------------------------------------------------
# Plotly hub ranking tests
# ---------------------------------------------------------------------

def test_creates_degree_hub_plot(test_metrics, test_hubs, tmp_path):
    """The degree hub ranking is exported as an HTML bar chart."""

    output_file = tmp_path / "degree_hubs.html"

    result = plot_degree_hubs(
        metrics=test_metrics,
        hubs=test_hubs["degree_hubs"],
        output_file=output_file,
    )

    assert result == output_file
    assert output_file.is_file()

    content = output_file.read_text(encoding="utf-8")

    assert "Top proteins ranked by degree" in content
    assert "Degree" in content
    assert "TP53" in content
    assert "EGFR" in content


def test_creates_betweenness_hub_plot(test_metrics, test_hubs, tmp_path):
    """The betweenness hub ranking is exported as an HTML bar chart."""

    output_file = tmp_path / "betweenness_hubs.html"

    result = plot_betweenness_hubs(
        metrics=test_metrics,
        hubs=test_hubs["betweenness_hubs"],
        output_file=output_file,
    )

    assert result == output_file
    assert output_file.is_file()

    content = output_file.read_text(encoding="utf-8")

    assert "Top proteins ranked by betweenness centrality" in content
    assert "Betweenness centrality" in content
    assert "TP53" in content
    assert "MDM2" in content


def test_hub_plot_preserves_rank_order(
    test_metrics,
    test_hubs,
    tmp_path,
):
    """Rank 1 is displayed above rank 2 in the horizontal bar chart."""

    from unittest.mock import patch

    from ppi_analysis import visualization

    captured_figures = []

    def capture_figure(figure, output_file):
        captured_figures.append(figure)
        return output_file

    with patch.object(
        visualization,
        "_write_plotly_figure",
        side_effect=capture_figure,
    ):
        plot_degree_hubs(
            metrics=test_metrics,
            hubs=test_hubs["degree_hubs"],
            output_file=tmp_path / "degree_hubs.html",
        )

    assert len(captured_figures) == 1

    figure = captured_figures[0]

    # The trace contains the proteins in reverse order.
    assert list(figure.data[0].y) == ["EGFR", "TP53"]

    # For a horizontal bar chart, the last category is displayed at the top.
    assert list(figure.layout.yaxis.categoryarray) == ["EGFR", "TP53"]
    assert figure.layout.yaxis.categoryarray[-1] == "TP53"


# ---------------------------------------------------------------------
# Plotly offline support tests
# ---------------------------------------------------------------------

def test_plotly_javascript_is_saved_locally(test_metrics, tmp_path):
    """Plotly JavaScript is saved locally for offline visualization."""

    output_file = tmp_path / "degree_distribution.html"

    plot_degree_distribution(
        metrics=test_metrics,
        output_file=output_file,
    )

    javascript_file = tmp_path / "plotly.min.js"

    assert javascript_file.is_file()
    assert javascript_file.stat().st_size > 0

    content = output_file.read_text(encoding="utf-8")

    assert "plotly.min.js" in content


def test_multiple_plots_share_local_plotly_javascript(
    test_metrics,
    tmp_path,
):
    """Multiple visualizations share one local Plotly JavaScript file."""

    plot_degree_distribution(
        metrics=test_metrics,
        output_file=tmp_path / "degree_distribution.html",
    )

    plot_betweenness_distribution(
        metrics=test_metrics,
        output_file=tmp_path / "betweenness_distribution.html",
    )

    javascript_file = tmp_path / "plotly.min.js"

    assert javascript_file.is_file()

    degree_html = (
        tmp_path / "degree_distribution.html"
    ).read_text(encoding="utf-8")

    betweenness_html = (
        tmp_path / "betweenness_distribution.html"
    ).read_text(encoding="utf-8")

    assert "plotly.min.js" in degree_html
    assert "plotly.min.js" in betweenness_html


# ---------------------------------------------------------------------
# Plotly input validation tests
# ---------------------------------------------------------------------

def test_rejects_missing_degree_column(tmp_path):
    """Degree distribution requires the degree column."""

    metrics = pd.DataFrame(
        {
            "protein": ["TP53", "EGFR"],
            "betweenness_centrality": [0.1, 0.2],
        }
    )

    with pytest.raises(ValueError, match="missing required columns"):
        plot_degree_distribution(
            metrics=metrics,
            output_file=tmp_path / "degree.html",
        )


def test_rejects_missing_clustering_column(tmp_path):
    """Clustering distribution requires clustering coefficients."""

    metrics = pd.DataFrame(
        {
            "protein": ["TP53", "EGFR"],
            "degree": [2, 1],
            "betweenness_centrality": [0.1, 0.2],
        }
    )

    with pytest.raises(ValueError, match="missing required columns"):
        plot_clustering_distribution(
            metrics=metrics,
            output_file=tmp_path / "clustering.html",
        )


def test_rejects_negative_degree_values(test_metrics, tmp_path):
    """Negative degree values are rejected."""

    metrics = test_metrics.copy()
    metrics.loc[0, "degree"] = -1

    with pytest.raises(ValueError, match="negative values"):
        plot_degree_distribution(
            metrics=metrics,
            output_file=tmp_path / "degree.html",
        )


def test_rejects_clustering_coefficient_above_one(
    test_metrics,
    tmp_path,
):
    """Clustering coefficients greater than one are rejected."""

    metrics = test_metrics.copy()
    metrics.loc[0, "clustering_coefficient"] = 1.5

    with pytest.raises(ValueError, match="between zero and one"):
        plot_clustering_distribution(
            metrics=metrics,
            output_file=tmp_path / "clustering.html",
        )


def test_rejects_hub_missing_from_metrics(test_metrics, tmp_path):
    """Hub proteins must have corresponding network metrics."""

    hubs = pd.DataFrame(
        {
            "protein": ["UNKNOWN"],
            "rank": [1],
        }
    )

    with pytest.raises(ValueError, match="absent from metrics"):
        plot_degree_hubs(
            metrics=test_metrics,
            hubs=hubs,
            output_file=tmp_path / "degree_hubs.html",
        )


def test_rejects_invalid_hub_rank(test_metrics, tmp_path):
    """Hub ranks must be positive."""

    hubs = pd.DataFrame(
        {
            "protein": ["TP53"],
            "rank": [0],
        }
    )

    with pytest.raises(ValueError, match="greater than zero"):
        plot_degree_hubs(
            metrics=test_metrics,
            hubs=hubs,
            output_file=tmp_path / "degree_hubs.html",
        )


def test_rejects_invalid_plot_output_extension(test_metrics, tmp_path):
    """Plotly visualizations require an HTML output path."""

    with pytest.raises(ValueError, match=r"\.html"):
        plot_degree_distribution(
            metrics=test_metrics,
            output_file=tmp_path / "degree.csv",
        )


# ---------------------------------------------------------------------
# Empty input tests
# ---------------------------------------------------------------------

def test_creates_distribution_plot_with_empty_metrics(tmp_path):
    """An empty metric table produces a valid empty histogram."""

    metrics = pd.DataFrame(
        {
            "protein": pd.Series(dtype=str),
            "degree": pd.Series(dtype=float),
        }
    )

    output_file = tmp_path / "degree_distribution.html"

    result = plot_degree_distribution(
        metrics=metrics,
        output_file=output_file,
    )

    assert result.is_file()


def test_creates_hub_plot_with_empty_hubs(test_metrics, tmp_path):
    """An empty hub table produces a valid empty ranking chart."""

    hubs = pd.DataFrame(
        {
            "protein": pd.Series(dtype=str),
            "rank": pd.Series(dtype=int),
        }
    )

    output_file = tmp_path / "degree_hubs.html"

    result = plot_degree_hubs(
        metrics=test_metrics,
        hubs=hubs,
        output_file=output_file,
    )

    assert result.is_file()
