
"""Command-line interface for PPI network analysis."""

import argparse
import logging
import math
from pathlib import Path

from .pipeline import run_data_pipeline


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
            "Retrieve and preprocess protein-protein interactions "
            "using the STRING database."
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

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the PPI data pipeline using command-line arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    logger.info("Starting PPI data retrieval and preprocessing.")

    try:
        results = run_data_pipeline(
            protein_file=args.input,
            species=args.organism,
            network_type=args.network_type,
            confidence_threshold=args.confidence,
            add_nodes=args.add_nodes,
            timeout=args.timeout,
        )

    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("Analysis failed: %s", exc)
        return 1

    print("\nPPI data pipeline completed successfully.")
    print("------------------------------------------")
    print(f"Input proteins: {len(results['protein_ids'])}")
    print(f"Mapped proteins: {len(results['mapping'])}")
    print(f"Unmapped proteins: {len(results['unmapped'])}")
    print(f"Retrieved interactions: {len(results['raw_interactions'])}")
    print(f"Filtered interactions: {len(results['filtered_interactions'])}")

    return 0
