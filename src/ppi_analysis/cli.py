
"""Command-line interface for PPI network analysis."""

import argparse
import logging
import math
from pathlib import Path

from .pipeline import run_analysis_pipeline
from .reporting import export_analysis_results


logger = logging.getLogger(__name__)


def _existing_file(value: str) -> Path:
    """Validate that the input path exists and points to a file."""
    path = Path(value).expanduser()

    if not path.exists():
        raise argparse.ArgumentTypeError(
            f"Input file does not exist: {path}"
        )

    if not path.is_file():
        raise argparse.ArgumentTypeError(
            f"Input path is not a file: {path}"
        )

    return path


def _positive_int(value: str) -> int:
    """Parse a strictly positive integer."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Value must be an integer."
        )

    if number <= 0:
        raise argparse.ArgumentTypeError(
            "Value must be greater than zero."
        )

    return number


def _non_negative_int(value: str) -> int:
    """Parse a non-negative integer."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Value must be an integer."
        )

    if number < 0:
        raise argparse.ArgumentTypeError(
            "Value cannot be negative."
        )

    return number


def _confidence_score(value: str) -> float:
    """Parse a confidence threshold between 0 and 1000."""
    try:
        score = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Confidence threshold must be a number."
        )

    if not math.isfinite(score) or not 0 <= score <= 1000:
        raise argparse.ArgumentTypeError(
            "Confidence threshold must be between 0 and 1000."
        )

    return score


def build_parser() -> argparse.ArgumentParser:
    """Create and configure the command-line argument parser."""

    parser = argparse.ArgumentParser(
        prog="ppi-analysis",
        description=(
            "Perform protein-protein interaction network analysis "
            "using STRING, including network metrics, hub "
            "identification and functional enrichment."
        ),
    )

    parser.add_argument(
        "--input",
        type=_existing_file,
        required=True,
        help="Path to a CSV or TSV file containing a protein_id column.",
    )

    parser.add_argument(
        "--organism",
        type=_positive_int,
        default=9606,
        help="NCBI taxonomy identifier (default: 9606, Homo sapiens).",
    )

    parser.add_argument(
        "--network-type",
        choices=["functional", "physical"],
        default="functional",
        help="STRING network type (default: functional).",
    )

    parser.add_argument(
        "--confidence",
        type=_confidence_score,
        default=700,
        help="Minimum combined score, from 0 to 1000 (default: 700).",
    )

    parser.add_argument(
        "--add-nodes",
        type=_non_negative_int,
        default=0,
        help="Number of additional interactors (default: 0).",
    )

    parser.add_argument(
        "--timeout",
        type=_positive_int,
        default=30,
        help="HTTP request timeout in seconds (default: 30).",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Parent directory for analysis outputs (default: results).",
    )

    return parser


def _count_significant_results(results: dict) -> dict:
    """Count significant ORA and GSEA results."""

    ora_counts = {
        metric: int(
            table["significant"].fillna(False).sum()
        )
        if "significant" in table.columns
        else 0
        for metric, table in results["ora_results"].items()
    }

    gsea_counts = {
        analysis: int(
            table["significant"].fillna(False).sum()
        )
        if "significant" in table.columns
        else 0
        for analysis, table in results["gsea_results"].items()
    }

    return {
        "ora": ora_counts,
        "gsea": gsea_counts,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the complete PPI network analysis from the command line."""

    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    logger.info("Starting complete PPI network analysis.")

    try:
        results = run_analysis_pipeline(
            protein_file=args.input,
            species=args.organism,
            network_type=args.network_type,
            confidence_threshold=args.confidence,
            add_nodes=args.add_nodes,
            timeout=args.timeout,
        )

        output_path = export_analysis_results(
            results=results,
            output_dir=args.output_dir,
        )

    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        logger.error("Analysis failed: %s", exc)
        return 1

    summary = results["network_summary"]
    significant = _count_significant_results(results)

    print("\nPPI network analysis completed successfully.")
    print("---------------------------------------------")

    print("\nData retrieval")
    print(f"Input proteins: {len(results['protein_ids'])}")
    print(f"STRING mapped proteins: {len(results['mapping'])}")
    print(f"Unmapped input proteins: {len(results['unmapped'])}")
    print(
        "Retrieved interactions: "
        f"{len(results['raw_interactions'])}"
    )
    print(
        "Filtered interactions: "
        f"{len(results['filtered_interactions'])}"
    )

    print("\nNetwork topology")
    print(f"Network nodes: {summary['number_of_nodes']}")
    print(f"Network edges: {summary['number_of_edges']}")
    print(f"Network density: {summary['density']:.4f}")
    print(
        "Connected components: "
        f"{summary['number_of_connected_components']}"
    )
    print(
        "Isolated proteins: "
        f"{summary['number_of_isolated_nodes']}"
    )

    print("\nHub identification")
    print(
        "Degree hubs: "
        f"{len(results['hubs']['degree_hubs'])}"
    )
    print(
        "Betweenness hubs: "
        f"{len(results['hubs']['betweenness_hubs'])}"
    )

    print("\nFunctional enrichment")
    print(
        "Significant ORA terms (degree): "
        f"{significant['ora']['degree']}"
    )
    print(
        "Significant ORA terms (betweenness): "
        f"{significant['ora']['betweenness']}"
    )

    print(
        "Significant GSEA analyses: "
        f"{sum(significant['gsea'].values())}"
    )

    print("\nOutput files")
    print(f"Analysis directory: {output_path}")
    print(f"HTML report: {output_path / 'report.html'}")
    print(
        "Interactive network: "
        f"{output_path / 'visualization' / 'network.html'}"
    )

    return 0
