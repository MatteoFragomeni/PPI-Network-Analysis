
"""Export PPI analysis results and generate an HTML report."""

from __future__ import annotations

import html
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from .visualization import (
    create_interactive_network,
    plot_betweenness_distribution,
    plot_betweenness_hubs,
    plot_clustering_distribution,
    plot_degree_distribution,
    plot_degree_hubs,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

REPORTING_VERSION = "1.0"

REQUIRED_RESULT_KEYS = {
    "protein_ids",
    "mapping",
    "unmapped",
    "filtered_interactions",
    "reports",
    "parameters",
    "graph",
    "metrics",
    "network_summary",
    "hubs",
    "gene_mapping",
    "enrichment_inputs",
    "ora_results",
    "gsea_rankings",
    "gsea_statistics",
    "gene_set_files",
    "gsea_results",
}

GSEA_COLLECTIONS = (
    "go_bp",
    "go_mf",
    "go_cc",
    "pathways",
)


# ---------------------------------------------------------------------
# Validation and serialization helpers
# ---------------------------------------------------------------------

def _validate_results(results: dict) -> None:
    """Validate the structure of the analysis results dictionary."""

    if not isinstance(results, dict):
        raise TypeError("results must be a dictionary.")

    missing = REQUIRED_RESULT_KEYS.difference(results)

    if missing:
        raise ValueError(
            "Analysis results are missing required keys: "
            + ", ".join(sorted(missing))
        )

    if not isinstance(results["graph"], nx.Graph):
        raise TypeError("results['graph'] must be a NetworkX Graph.")

    if results["graph"].is_directed():
        raise ValueError("The PPI graph must be undirected.")

    if results["graph"].is_multigraph():
        raise ValueError("The PPI graph must be a simple graph.")

    dataframe_keys = (
        "mapping",
        "filtered_interactions",
        "metrics",
        "gene_mapping",
    )

    for key in dataframe_keys:
        if not isinstance(results[key], pd.DataFrame):
            raise TypeError(
                f"results[{key!r}] must be a pandas DataFrame."
            )

    if not isinstance(results["network_summary"], dict):
        raise TypeError("network_summary must be a dictionary.")

    if not isinstance(results["parameters"], dict):
        raise TypeError("parameters must be a dictionary.")

    if not isinstance(results["reports"], dict):
        raise TypeError("reports must be a dictionary.")

    if not isinstance(results["hubs"], dict):
        raise TypeError("hubs must be a dictionary.")

    for key in ("degree_hubs", "betweenness_hubs"):
        if key not in results["hubs"]:
            raise ValueError(f"Missing hub result: {key}")

        if not isinstance(results["hubs"][key], pd.DataFrame):
            raise TypeError(f"hubs[{key!r}] must be a DataFrame.")

    for key in ("degree", "betweenness"):
        if key not in results["ora_results"]:
            raise ValueError(f"Missing ORA result: {key}")

        if not isinstance(results["ora_results"][key], pd.DataFrame):
            raise TypeError(f"ora_results[{key!r}] must be a DataFrame.")

        if key not in results["gsea_rankings"]:
            raise ValueError(f"Missing GSEA ranking: {key}")

        if not isinstance(results["gsea_rankings"][key], pd.DataFrame):
            raise TypeError(
                f"gsea_rankings[{key!r}] must be a DataFrame."
            )

    if not isinstance(results["gsea_results"], dict):
        raise TypeError("gsea_results must be a dictionary.")

    if not isinstance(results["enrichment_inputs"], dict):
        raise TypeError("enrichment_inputs must be a dictionary.")


def _json_safe(value: Any) -> Any:
    """Convert common scientific Python objects into JSON-safe values."""

    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()

    if isinstance(value, np.generic):
        return _json_safe(value.item())

    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]

    if value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, float) and not np.isfinite(value):
        return None

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return str(value)


def _write_json(data: Any, output_file: Path) -> None:
    """Write JSON data using UTF-8 encoding."""

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(
            _json_safe(data),
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )


def _write_csv(data: pd.DataFrame, output_file: Path) -> None:
    """Write a DataFrame to CSV without exporting its index."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("CSV data must be a pandas DataFrame.")

    data.to_csv(
        output_file,
        index=False,
        encoding="utf-8",
    )


# ---------------------------------------------------------------------
# Output directory
# ---------------------------------------------------------------------

def create_output_directory(output_dir: str | Path = "results") -> Path:
    """Create a unique timestamped directory for one analysis run."""

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    base_name = f"analysis_{timestamp}"

    candidate = root / base_name
    suffix = 1

    while candidate.exists():
        candidate = root / f"{base_name}_{suffix:02d}"
        suffix += 1

    candidate.mkdir(parents=False)

    logger.info("Created analysis output directory: %s", candidate)

    return candidate.resolve()


# ---------------------------------------------------------------------
# Input and preprocessing results
# ---------------------------------------------------------------------

def save_input_results(results: dict, output_path: Path) -> None:
    """Export input proteins and STRING mapping results."""

    input_dir = output_path / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    protein_ids = results["protein_ids"]

    input_table = pd.DataFrame({
        "protein_id": list(protein_ids)
    })

    _write_csv(input_table, input_dir / "input_proteins.csv")

    _write_csv(
        results["mapping"],
        input_dir / "string_mapping.csv",
    )

    unmapped = results["unmapped"]

    if isinstance(unmapped, pd.DataFrame):
        unmapped_table = unmapped
    elif isinstance(unmapped, pd.Series):
        unmapped_table = unmapped.to_frame()
    else:
        unmapped_table = pd.DataFrame({
            "protein_id": list(unmapped)
        })

    _write_csv(
        unmapped_table,
        input_dir / "unmapped_proteins.csv",
    )


def save_processing_results(results: dict, output_path: Path) -> None:
    """Export data retrieval and preprocessing summaries."""

    preprocessing_dir = output_path / "preprocessing"
    preprocessing_dir.mkdir(parents=True, exist_ok=True)

    _write_json(
        results["reports"],
        preprocessing_dir / "processing_summary.json",
    )


# ---------------------------------------------------------------------
# Network results
# ---------------------------------------------------------------------

def _prepare_graphml_copy(graph: nx.Graph) -> nx.Graph:
    """Create a GraphML-compatible copy without modifying the original."""

    graph_copy = graph.copy()

    for _, attributes in graph_copy.nodes(data=True):
        for key in list(attributes):
            value = attributes[key]

            if value is None:
                del attributes[key]
                continue

            if isinstance(value, np.generic):
                attributes[key] = value.item()

            if not isinstance(
                attributes.get(key),
                (str, int, float, bool),
            ):
                raise TypeError(
                    f"Unsupported GraphML node attribute: {key!r}"
                )

    for _, _, attributes in graph_copy.edges(data=True):
        for key in list(attributes):
            value = attributes[key]

            if value is None:
                del attributes[key]
                continue

            if isinstance(value, np.generic):
                attributes[key] = value.item()

            if not isinstance(
                attributes.get(key),
                (str, int, float, bool),
            ):
                raise TypeError(
                    f"Unsupported GraphML edge attribute: {key!r}"
                )

    return graph_copy


def save_network_results(results: dict, output_path: Path) -> None:
    """Export the PPI graph, metrics, filtered interactions and summary."""

    network_dir = output_path / "network"
    network_dir.mkdir(parents=True, exist_ok=True)

    graph_copy = _prepare_graphml_copy(results["graph"])

    nx.write_graphml(
        graph_copy,
        network_dir / "ppi_network.graphml",
    )

    _write_csv(
        results["metrics"],
        network_dir / "node_metrics.csv",
    )

    # Only confidence-filtered interactions are exported.
    _write_csv(
        results["filtered_interactions"],
        network_dir / "edge_data.csv",
    )

    _write_json(
        results["network_summary"],
        network_dir / "network_summary.json",
    )


# ---------------------------------------------------------------------
# Hub and gene mapping results
# ---------------------------------------------------------------------

def save_hub_results(results: dict, output_path: Path) -> None:
    """Export degree-based and betweenness-based hub rankings."""

    hubs_dir = output_path / "hubs"
    hubs_dir.mkdir(parents=True, exist_ok=True)

    _write_csv(
        results["hubs"]["degree_hubs"],
        hubs_dir / "degree_hubs.csv",
    )

    _write_csv(
        results["hubs"]["betweenness_hubs"],
        hubs_dir / "betweenness_hubs.csv",
    )


def save_mapping_results(results: dict, output_path: Path) -> None:
    """Export protein-to-gene identifier mapping."""

    mapping_dir = output_path / "mapping"
    mapping_dir.mkdir(parents=True, exist_ok=True)

    _write_csv(
        results["gene_mapping"],
        mapping_dir / "gene_mapping.csv",
    )


# ---------------------------------------------------------------------
# Functional enrichment results
# ---------------------------------------------------------------------

def save_enrichment_results(results: dict, output_path: Path) -> None:
    """Export ORA, GSEA, rankings and enrichment statistics."""

    enrichment_dir = output_path / "enrichment"
    enrichment_dir.mkdir(parents=True, exist_ok=True)

    # Export enrichment input statistics.
    _write_json(
        results["enrichment_inputs"].get("statistics", {}),
        enrichment_dir / "enrichment_inputs.json",
    )

    # Export ORA results without modifying their original columns.
    for ranking_metric in ("degree", "betweenness"):
        _write_csv(
            results["ora_results"][ranking_metric],
            enrichment_dir / f"ora_{ranking_metric}.csv",
        )

    # Export the complete pre-ranked gene lists.
    for ranking_metric in ("degree", "betweenness"):
        _write_csv(
            results["gsea_rankings"][ranking_metric],
            enrichment_dir / f"gsea_{ranking_metric}.csv",
        )

    # Export GSEA execution statistics.
    _write_json(
        results["gsea_statistics"],
        enrichment_dir / "gsea_statistics.json",
    )

    # Export all eight GSEA result tables.
    for ranking_metric in ("degree", "betweenness"):
        for collection in GSEA_COLLECTIONS:
            result_key = f"{ranking_metric}_{collection}"

            if result_key not in results["gsea_results"]:
                raise ValueError(
                    f"Missing GSEA result table: {result_key}"
                )

            _write_csv(
                results["gsea_results"][result_key],
                enrichment_dir / f"gsea_{result_key}.csv",
            )


# ---------------------------------------------------------------------
# Interactive visualization
# ---------------------------------------------------------------------

def save_visualization(results: dict, output_path: Path) -> Path:
    """Generate the interactive PPI network and metric visualizations."""

    visualization_dir = output_path / "visualization"
    visualization_dir.mkdir(parents=True, exist_ok=True)

    # Interactive PPI network.
    network_file = visualization_dir / "network.html"

    create_interactive_network(
        graph=results["graph"],
        metrics=results["metrics"],
        hubs=results["hubs"],
        output_file=network_file,
    )

    # Node-level metric distributions.
    plot_degree_distribution(
        metrics=results["metrics"],
        output_file=visualization_dir / "degree_distribution.html",
    )

    plot_betweenness_distribution(
        metrics=results["metrics"],
        output_file=visualization_dir / "betweenness_distribution.html",
    )

    plot_clustering_distribution(
        metrics=results["metrics"],
        output_file=visualization_dir / "clustering_distribution.html",
    )

    # Hub ranking plots.
    plot_degree_hubs(
        metrics=results["metrics"],
        hubs=results["hubs"]["degree_hubs"],
        output_file=visualization_dir / "degree_hubs.html",
    )

    plot_betweenness_hubs(
        metrics=results["metrics"],
        hubs=results["hubs"]["betweenness_hubs"],
        output_file=visualization_dir / "betweenness_hubs.html",
    )

    logger.info(
        "Generated network visualization and five metric plots in %s.",
        visualization_dir,
    )

    return network_file


# ---------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------

def save_metadata(
    results: dict,
    output_path: Path,
    generated_files: list[Path],
    analysis_timestamp: str,
) -> Path:
    """Export metadata describing the analysis execution."""

    metadata = {
        "analysis_id": output_path.name,
        "analysis_timestamp": analysis_timestamp,
        "reporting_version": REPORTING_VERSION,
        "parameters": results["parameters"],
        "network_summary": results["network_summary"],
        "statistics": {
            "input_proteins": len(results["protein_ids"]),
            "string_mapping_rows": len(results["mapping"]),
            "unmapped_proteins": len(results["unmapped"]),
            "network_proteins": results["graph"].number_of_nodes(),
            "network_interactions": results["graph"].number_of_edges(),
            "gene_mapping_rows": len(results["gene_mapping"]),
            "ora_degree_results": len(
                results["ora_results"]["degree"]
            ),
            "ora_betweenness_results": len(
                results["ora_results"]["betweenness"]
            ),
        },
        "gene_set_files": [
            Path(file).name
            for file in results["gene_set_files"].values()
        ],
        "generated_files": [
            str(file.relative_to(output_path))
            for file in generated_files
        ],
    }

    output_file = output_path / "analysis_metadata.json"
    _write_json(metadata, output_file)

    return output_file


# ---------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------

def _format_number(value: Any) -> str:
    """Format numerical values for display in the HTML report."""

    if isinstance(value, (int, float, np.number)):
        if pd.isna(value):
            return "—"
        return f"{value:,.4g}"

    return html.escape(str(value))


def _format_cell(value: Any, column: str | None = None) -> str:
    """Format a table cell, using scientific notation for p-values."""

    if value is None or value is pd.NA or value is pd.NaT:
        return "—"

    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return "—"

    if isinstance(value, (list, tuple, set, np.ndarray)):
        value = ", ".join(str(item) for item in value)

    if isinstance(value, (int, float, np.number)):
        column_name = (column or "").strip().lower()
        is_p_value = (
            "p-value" in column_name
            or "p_value" in column_name
            or column_name in {"fdr", "fdr q-value", "fdr q-val"}
        )

        if is_p_value:
            numeric_value = float(value)
            if numeric_value == 0:
                return "0"
            if abs(numeric_value) < 0.001:
                return f"{numeric_value:.2e}"
            return f"{numeric_value:.4g}"

        return _format_number(value)

    return html.escape(str(value))


def _html_table(
    data: pd.DataFrame,
    columns: list[str] | None = None,
    max_rows: int | None = None,
    empty_message: str = "No rows to display.",
) -> str:
    """Render a DataFrame as a compact, escaped HTML table."""

    if not isinstance(data, pd.DataFrame) or data.empty:
        return f'<p class="empty-state">{html.escape(empty_message)}</p>'

    display = data.copy()

    if columns is not None:
        selected = [column for column in columns if column in display.columns]
        if selected:
            display = display.loc[:, selected]

    if max_rows is not None:
        display = display.head(max_rows)

    numeric_columns = {
        "NES",
        "Nominal p-value",
        "FDR q-value",
        "FWER p-value",
        "nes",
        "nominal_p_value",
        "fdr_q_value",
        "fwer_p_value",
    }

    headers = "".join(
        (
            f'<th class="numeric-column">{html.escape(str(column))}</th>'
            if str(column) in numeric_columns
            else f"<th>{html.escape(str(column))}</th>"
        )
        for column in display.columns
    )
    body_rows = []

    for row in display.itertuples(index=False, name=None):
        cells_list = []
        for column, value in zip(display.columns, row):
            cell_class = (
                ' class="numeric-column"'
                if str(column) in numeric_columns
                else ""
            )
            cells_list.append(
                f"<td{cell_class}>{_format_cell(value, str(column))}</td>"
            )
        body_rows.append(f"<tr>{''.join(cells_list)}</tr>")

    return (
        '<div class="table-wrap"><table>'
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )


def _expandable_html_table(
    data: pd.DataFrame,
    initial_rows: int = 10,
    label: str = "Show all rows",
) -> str:
    """Show a short preview and place the complete table inside a disclosure."""

    if not isinstance(data, pd.DataFrame) or data.empty:
        return _html_table(data)

    preview = _html_table(data, max_rows=initial_rows)
    if len(data) <= initial_rows:
        return preview

    full_table = _html_table(data)
    safe_label = html.escape(f"{label} ({len(data)} total)")
    return (
        preview
        + '<details class="expandable-table">'
        + f"<summary>{safe_label}</summary>"
        + full_table
        + "</details>"
    )


def _summary_table(summary: dict) -> str:
    """Create an HTML table from network summary statistics."""

    rows = []

    for key, value in summary.items():
        label = key.replace("_", " ").capitalize()
        rows.append(
            "<tr>"
            f"<td>{html.escape(label)}</td>"
            f"<td>{_format_number(value)}</td>"
            "</tr>"
        )

    return (
        '<div class="table-wrap"><table>'
        "<thead><tr><th>Metric</th><th>Value</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div>"
    )


def _result_status(data: pd.DataFrame) -> str:
    """Describe the status of an enrichment result table."""

    if data.empty:
        return "No results were returned."

    if "significant" not in data.columns:
        return f"{len(data)} results returned."

    significant_count = int(data["significant"].fillna(False).sum())

    if significant_count == 0:
        return (
            f"{len(data)} results returned, "
            "but none met the significance criterion."
        )

    return (
        f"{len(data)} results returned; "
        f"{significant_count} significant."
    )


def _significant_results(data: pd.DataFrame) -> pd.DataFrame:
    """Return significant enrichment rows, ordered by adjusted p-value."""

    if data.empty:
        return data.copy()

    if "significant" in data.columns:
        significant = data.loc[data["significant"].fillna(False)].copy()
    else:
        fdr_column = next(
            (
                column for column in
                ("FDR q-val", "FDR", "adjusted_p_value", "p_value")
                if column in data.columns
            ),
            None,
        )
        if fdr_column is None:
            return data.iloc[0:0].copy()

        significant = data.loc[pd.to_numeric(
            data[fdr_column], errors="coerce"
        ) < 0.05].copy()

    sort_column = next(
        (
            column for column in
            (
                "fdr_q_value",
                "FDR q-val",
                "FDR",
                "adjusted_p_value",
                "p_value",
            )
            if column in significant.columns
        ),
        None,
    )

    if sort_column is not None and not significant.empty:
        significant[sort_column] = pd.to_numeric(
            significant[sort_column], errors="coerce"
        )
        significant = significant.sort_values(
            sort_column, ascending=True, na_position="last"
        )

    return significant


def _ora_display_columns(data: pd.DataFrame) -> list[str]:
    """Choose informative ORA columns while adapting to result schemas."""

    preferred = [
        "source",
        "native",
        "term_id",
        "term_name",
        "name",
        "p_value",
        "adjusted_p_value",
        "significant",
        "term_size",
        "query_size",
        "intersection_size",
        "intersections",
    ]
    return [column for column in preferred if column in data.columns]


def _gsea_display_columns(data: pd.DataFrame) -> list[str]:
    """Choose informative columns from the actual GSEA result schema."""

    column_mapping = {
        "Collection": "Collection",
        "gene_set_collection": "Collection",
        "term": "Term",
        "description": "Description",
        "nes": "NES",
        "nominal_p_value": "Nominal p-value",
        "fdr_q_value": "FDR q-value",
        "fwer_p_value": "FWER p-value",
        "gene_set_size": "Gene set size",
        "leading_edge_genes": "Leading-edge genes",
        "significant": "Significant",
    }

    selected = [
        column for column in (
            "Collection",
            "term",
            "nes",
            "nominal_p_value",
            "fdr_q_value",
            "leading_edge_genes",
        )
        if column in data.columns
    ]

    display = data.loc[:, selected].copy()
    display = display.rename(
        columns={
            column: column_mapping[column]
            for column in selected
        }
    )
    return display


def _combined_gsea_results(results: dict, metric: str) -> pd.DataFrame:
    """Combine significant GSEA terms from all collections for one ranking."""

    frames = []

    for collection in GSEA_COLLECTIONS:
        key = f"{metric}_{collection}"
        table = results["gsea_results"][key]
        significant = _significant_results(table)

        if significant.empty:
            continue

        significant = significant.copy()
        significant.insert(
            0,
            "Collection",
            collection.replace("_", " ").upper(),
        )
        frames.append(significant)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True, sort=False)

    fdr_column = next(
        (
            column for column in ("FDR q-val", "FDR", "adjusted_p_value")
            if column in combined.columns
        ),
        None,
    )

    if fdr_column is not None:
        combined[fdr_column] = pd.to_numeric(
            combined[fdr_column], errors="coerce"
        )
        combined = combined.sort_values(
            fdr_column, ascending=True, na_position="last"
        )

    return combined.reset_index(drop=True)


def _gsea_collection_summary(results: dict, metric: str) -> pd.DataFrame:
    """Summarize returned and significant GSEA terms by collection."""

    rows = []

    for collection in GSEA_COLLECTIONS:
        key = f"{metric}_{collection}"
        table = results["gsea_results"][key]
        significant = _significant_results(table)

        rows.append({
            "Collection": collection.replace("_", " ").upper(),
            "Terms returned": len(table),
            "Significant terms": len(significant),
        })

    return pd.DataFrame(rows)


def _enrichment_section(results: dict) -> str:
    """Build consolidated ORA and GSEA tables with links to complete CSVs."""

    sections = [
        '<h2 id="functional-enrichment">5. Functional enrichment</h2>', 
        "<h3>Over-representation analysis (ORA)</h3>",
        (
            '<p class="section-note">The tables show up to 20 significant '
            "terms ordered by statistical significance. Download the CSV "
            "files for the complete results.</p>"
        ),
    ]

    for metric in ("degree", "betweenness"):
        table = results["ora_results"][metric]
        significant = _significant_results(table)
        sections.append(f"<h4>{html.escape(metric.capitalize())}</h4>")
        sections.append(f"<p>{_result_status(table)}</p>")

        if significant.empty:
            sections.append(
                '<p class="empty-state">No significant ORA terms to display.</p>'
            )
        else:
            sections.append(
                _html_table(
                    significant,
                    columns=_ora_display_columns(significant),
                    max_rows=20,
                )
            )

        sections.append(
            f'<p><a href="enrichment/ora_{metric}.csv">'
            "Download complete ORA results (CSV)</a></p>"
        )

    sections.extend([
        "<h3>Gene Set Enrichment Analysis (GSEA)</h3>",
        (
            '<p class="section-note">For each ranking, significant terms '
            "from GO Biological Process, GO Molecular Function, GO Cellular "
            "Component and pathway collections are combined into one table, "
            "ordered by FDR. The summary above the table reports how many "
            "terms were returned and how many were significant in each "
            "collection. Complete result tables, including non-significant "
            "terms, remain available as CSV files.</p>"
        ),
    ])

    for metric in ("degree", "betweenness"):
        sections.append(f"<h4>{html.escape(metric.capitalize())}</h4>")

        collection_summary = _gsea_collection_summary(results, metric)
        sections.append(_html_table(collection_summary))

        combined = _combined_gsea_results(results, metric)

        if combined.empty:
            sections.append(
                '<p class="empty-state">No significant GSEA terms were '
                "identified for this ranking.</p>"
            )
        else:
            sections.append(
                _html_table(
                    _gsea_display_columns(combined),
                )
            )

        links = [
            f'<a href="enrichment/gsea_{metric}_{collection}.csv">'
            f'{html.escape(collection.replace("_", " ").upper())} CSV</a>'
            for collection in GSEA_COLLECTIONS
        ]
        sections.append(
            '<p class="download-links">Complete GSEA results: '
            + " | ".join(links)
            + "</p>"
        )

    return "\n".join(sections)


def _visualization_embed(
    output_path: Path,
    title: str,
    filename: str,
) -> str:
    """Embed one Plotly visualization when its HTML file is available."""

    visualization_file = output_path / "visualization" / filename

    if not visualization_file.is_file():
        return ""

    relative_path = f"visualization/{filename}"
    safe_title = html.escape(title)

    return "\n".join([
        f'<div class="plot-frame">',
        f'<iframe src="{relative_path}" title="{safe_title}" loading="lazy"></iframe>',
        "</div>",
        (
            f'<p><a href="{relative_path}" target="_blank" '
            f'rel="noopener">Open {safe_title.lower()} separately</a></p>'
        ),
    ])


def generate_report(
    results: dict,
    output_path: Path,
    analysis_timestamp: str,
) -> Path:
    """Generate an HTML report with on-screen tables and relative file links."""

    summary = results["network_summary"]

    input_count = len(results["protein_ids"])
    mapped_count = int(
        (results["gene_mapping"]["mapping_status"] == "mapped").sum()
    )
    unmapped_count = int(
        (results["gene_mapping"]["mapping_status"] == "unmapped").sum()
    )
    ambiguous_count = int(
        (results["gene_mapping"]["mapping_status"] == "ambiguous").sum()
    )

    degree_hubs = results["hubs"]["degree_hubs"]
    betweenness_hubs = results["hubs"]["betweenness_hubs"]
    node_metrics = results["metrics"]

    ora_significant = sum(
        len(_significant_results(results["ora_results"][metric]))
        for metric in ("degree", "betweenness")
    )
    gsea_significant = sum(
        len(_significant_results(results["gsea_results"][f"{metric}_{collection}"]))
        for metric in ("degree", "betweenness")
        for collection in GSEA_COLLECTIONS
    )

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PPI Network Analysis Report</title>
<style>
:root {{
    color-scheme: light;
    --ink: #263238;
    --muted: #607080;
    --accent: #17365d;
    --border: #d5dce3;
    --surface: #f5f8fb;
}}
* {{ box-sizing: border-box; }}
body {{
    font-family: Arial, sans-serif;
    margin: 0;
    line-height: 1.55;
    color: var(--ink);
    background: #ffffff;
}}
.report-index {{
    position: fixed;
    top: 0;
    left: 0;
    bottom: 0;
    width: 260px;
    overflow-y: auto;
    padding: 28px 20px;
    background: var(--surface);
    border-right: 1px solid var(--border);
}}
.report-index h2 {{
    margin: 0 0 16px;
    padding: 0;
    border: 0;
    font-size: 1.15em;
}}
.report-index ol {{
    margin: 0;
    padding-left: 22px;
}}
.report-index li {{ margin: 11px 0; }}
.report-index a {{ text-decoration: none; }}
.report-index a:hover {{ text-decoration: underline; }}
.report-content {{
    max-width: 1260px;
    margin-left: 260px;
    padding: 32px 36px 56px;
}}
h1, h2, h3, h4, h5 {{ color: var(--accent); }}
h1 {{ border-bottom: 3px solid var(--accent); padding-bottom: 12px; }}
h2 {{ margin-top: 42px; padding-bottom: 8px; border-bottom: 1px solid var(--border); }}
h3 {{ margin-top: 28px; }}
h4 {{ margin-top: 24px; }}
h5 {{ margin-top: 20px; margin-bottom: 6px; }}
a {{ color: #1769aa; }}
a:hover {{ text-decoration: none; }}
.metadata, .section-note {{ color: var(--muted); font-size: 0.92em; }}
.summary-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 12px;
    margin: 20px 0;
}}
.stat-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 16px;
}}
.stat-value {{ display: block; font-size: 1.7em; font-weight: 700; color: var(--accent); }}
.stat-label {{ color: var(--muted); font-size: 0.9em; }}
.table-wrap {{
    width: 100%;
    overflow-x: auto;
    margin: 12px 0 18px;
    border: 1px solid var(--border);
    border-radius: 6px;
}}
table {{ border-collapse: collapse; width: 100%; font-size: 0.9em; }}
th, td {{
    border-bottom: 1px solid var(--border);
    padding: 8px 10px;
    text-align: left;
    vertical-align: top;
}}
th {{ background: #edf2f7; position: sticky; top: 0; }}
tr:nth-child(even) {{ background: #f8fafc; }}
td {{ overflow-wrap: anywhere; }}
th.numeric-column, td.numeric-column {{
    white-space: nowrap;
    min-width: 105px;
    text-align: right;
    overflow-wrap: normal;
}}
.empty-state {{ color: var(--muted); font-style: italic; }}
.expandable-table {{ margin: 12px 0 18px; }}
.expandable-table summary {{
    cursor: pointer;
    color: #1769aa;
    font-weight: 600;
    padding: 8px 0;
}}
.expandable-table summary:hover {{ text-decoration: underline; }}
.download-links {{ margin: 12px 0 20px; }}
.network-frame {{
    width: 100%;
    height: 820px;
    margin: 16px 0;
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    background: var(--surface);
}}
.network-frame iframe {{
    display: block;
    width: 100%;
    height: 100%;
    border: 0;
}}
.plot-frame {{
    width: 100%;
    height: 540px;
    margin: 16px 0;
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    background: var(--surface);
}}
.plot-frame iframe {{
    display: block;
    width: 100%;
    height: 100%;
    border: 0;
}}
@media (max-width: 850px) {{
    .report-index {{
        position: sticky;
        top: 0;
        z-index: 1000;
        width: 100%;
        max-height: none;
        padding: 12px 18px;
        border-right: 0;
        border-bottom: 1px solid var(--border);
    }}
    .report-index h2 {{ margin-bottom: 6px; }}
    .report-index ol {{ columns: 2; column-gap: 24px; }}
    .report-index li {{ margin: 4px 0; }}
    .report-content {{
        margin-left: 0;
        padding: 22px 18px 40px;
    }}
}}
@media (max-width: 650px) {{
    .network-frame {{ height: 680px; }}
    .plot-frame {{ height: 460px; }}
    .report-index ol {{ columns: 1; }}
    .report-content {{ padding: 18px 12px 32px; }}
    th, td {{ padding: 7px; }}
}}
</style>
</head>
<body>

<nav class="report-index" aria-label="Report contents">
    <h2>Contents</h2>
    <ol>
        <li><a href="#analysis-overview">Analysis overview</a></li>
        <li><a href="#data-retrieval">Data retrieval and preprocessing</a></li>
        <li><a href="#network-topology">Network topology and metrics</a></li>
        <li><a href="#hub-identification">Hub identification</a></li>
        <li><a href="#functional-enrichment">Functional enrichment</a></li>
        <li><a href="#interactive-network">Interactive network</a></li>
        <li><a href="#output-files">Reproducibility metadata</a></li>
    </ol>
</nav>

<main class="report-content">
<h1>Protein-Protein Interaction Network Analysis</h1>
<p class="metadata">
Analysis ID: {html.escape(output_path.name)}<br>
Execution timestamp: {html.escape(analysis_timestamp)}
</p>

<h2 id="analysis-overview">1. Analysis overview</h2>
<p>
This report summarizes STRING data retrieval, network construction,
topological metrics, hub identification, gene identifier mapping
and functional enrichment.
</p>
<div class="summary-grid">
    <div class="stat-card"><span class="stat-value">{input_count}</span>
    <span class="stat-label">Input proteins</span></div>
    <div class="stat-card"><span class="stat-value">{summary.get("number_of_nodes", 0)}</span>
    <span class="stat-label">Network proteins</span></div>
    <div class="stat-card"><span class="stat-value">{summary.get("number_of_edges", 0)}</span>
    <span class="stat-label">Network interactions</span></div>
    <div class="stat-card"><span class="stat-value">{ora_significant}</span>
    <span class="stat-label">Significant ORA terms</span></div>
    <div class="stat-card"><span class="stat-value">{gsea_significant}</span>
    <span class="stat-label">Significant GSEA terms</span></div>
</div>

<h2 id="data-retrieval">2. Data retrieval and preprocessing</h2>
{_html_table(pd.DataFrame([
    ["Input proteins", input_count],
    ["STRING mapped proteins", len(results["mapping"])],
    ["Unmapped input proteins", len(results["unmapped"])],
    ["Retrieved interactions", len(results.get("raw_interactions", []))],
    ["Filtered interactions", len(results["filtered_interactions"])],
    ["Gene mapping: mapped", mapped_count],
    ["Gene mapping: unmapped", unmapped_count],
    ["Gene mapping: ambiguous", ambiguous_count],
], columns=["Metric", "Value"]))}
<p class="download-links">
<a href="input/input_proteins.csv">Input proteins (CSV)</a> |
<a href="input/string_mapping.csv">STRING mapping (CSV)</a> |
<a href="input/unmapped_proteins.csv">Unmapped proteins (CSV)</a> |
<a href="preprocessing/processing_summary.json">Preprocessing summary (JSON)</a>
</p>

<h2 id="network-topology">3. Network topology</h2>
{_summary_table(summary)}
<h3>Node-level metrics</h3>
<p class="section-note">Metrics for all proteins in the network.</p>
{_expandable_html_table(node_metrics, initial_rows=10, label="Show all proteins")}
<h4>Degree distribution</h4>
{_visualization_embed(output_path, "Degree distribution", "degree_distribution.html")}
<h4>Betweenness centrality distribution</h4>
{_visualization_embed(output_path, "Betweenness centrality distribution", "betweenness_distribution.html")}
<h4>Clustering coefficient distribution</h4>
{_visualization_embed(output_path, "Clustering coefficient distribution", "clustering_distribution.html")}
<p class="download-links">
<a href="network/ppi_network.graphml">PPI graph (GraphML)</a> |
<a href="network/node_metrics.csv">Node metrics (CSV)</a> |
<a href="network/edge_data.csv">Filtered interactions (CSV)</a> |
<a href="network/network_summary.json">Network summary (JSON)</a>
</p>

<h2 id="hub-identification">4. Hub identification</h2>
<h3>Degree-based hubs</h3>
<p>{len(degree_hubs)} candidate hubs identified.</p>
{_html_table(degree_hubs)}
{_visualization_embed(output_path, "Degree hub ranking", "degree_hubs.html")}
<p><a href="hubs/degree_hubs.csv">Download complete degree hub table (CSV)</a></p>

<h3>Betweenness-based hubs</h3>
<p>{len(betweenness_hubs)} candidate hubs identified.</p>
{_html_table(betweenness_hubs)}
{_visualization_embed(output_path, "Betweenness hub ranking", "betweenness_hubs.html")}
<p><a href="hubs/betweenness_hubs.csv">Download complete betweenness hub table (CSV)</a></p>
<p><a href="mapping/gene_mapping.csv">Download complete gene mapping (CSV)</a></p>

{_enrichment_section(results)}

<h2 id="interactive-network">6. Interactive network</h2>
<p class="section-note">
Explore the network directly below. The visualization supports interactive
navigation and node/edge inspection. A standalone version is also available.
</p>
<div class="network-frame">
    <iframe
        src="visualization/network.html"
        title="Interactive PPI network"
        loading="lazy"
        allowfullscreen>
    </iframe>
</div>
<p>
<a href="visualization/network.html" target="_blank" rel="noopener">
Open the network visualization in a separate tab
</a>
</p>

<h2 id="output-files">7. Reproducibility metadata</h2>
<p>
This JSON file records the parameters used for the analysis, network
statistics, gene-set files and the list of generated output files.
It is intended for traceability and reproducibility.
</p>
<p><a href="analysis_metadata.json">Open technical metadata (JSON)</a></p>

<p class="metadata">Generated by PPI Network Analysis reporting module.</p>
</main>
</body>
</html>
"""

    output_file = output_path / "report.html"
    output_file.write_text(html_content, encoding="utf-8")

    return output_file


# ---------------------------------------------------------------------
# Public orchestration function
# ---------------------------------------------------------------------

def export_analysis_results(
    results: dict,
    output_dir: str | Path = "results",
) -> Path:
    """Export all results from a completed PPI analysis.

    Parameters
    ----------
    results : dict
        Dictionary returned by run_analysis_pipeline().
    output_dir : str or pathlib.Path, default="results"
        Parent directory where the timestamped analysis directory
        will be created.

    Returns
    -------
    pathlib.Path
        Absolute path to the directory containing the exported results.
    """

    _validate_results(results)

    output_path = create_output_directory(output_dir)

    analysis_timestamp = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    logger.info("Starting export of analysis results.")

    save_input_results(results, output_path)
    save_processing_results(results, output_path)
    save_network_results(results, output_path)
    save_hub_results(results, output_path)
    save_mapping_results(results, output_path)
    save_enrichment_results(results, output_path)

    visualization_file = save_visualization(results, output_path)

    generated_files = sorted(
        file
        for file in output_path.rglob("*")
        if file.is_file()
    )

    metadata_file = save_metadata(
        results=results,
        output_path=output_path,
        generated_files=generated_files,
        analysis_timestamp=analysis_timestamp,
    )

    report_file = generate_report(
        results=results,
        output_path=output_path,
        analysis_timestamp=analysis_timestamp,
    )

    logger.info(
        "Analysis export completed: %s",
        output_path,
    )

    return output_path