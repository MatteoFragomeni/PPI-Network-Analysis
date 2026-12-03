
"""Hub identification and ranking utilities for PPI analysis."""

import logging

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


def _validate_metrics(
    metrics: pd.DataFrame,
    required_metric: str,
) -> None:
    """Validate a node metrics DataFrame."""
    if not isinstance(metrics, pd.DataFrame):
        raise TypeError("metrics must be a pandas DataFrame.")

    required_columns = {"protein", required_metric}
    missing_columns = required_columns - set(metrics.columns)

    if missing_columns:
        raise ValueError(
            f"Metrics DataFrame is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if metrics["protein"].isna().any():
        raise ValueError("Protein identifiers cannot be missing.")

    if metrics["protein"].duplicated().any():
        raise ValueError("Protein identifiers must be unique.")

    if not metrics["protein"].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    ).all():
        raise ValueError("Protein identifiers must be non-empty strings.")

    values = pd.to_numeric(metrics[required_metric], errors="coerce")

    if values.isna().any() or not np.isfinite(values).all():
        raise ValueError(
            f"{required_metric} must contain finite numeric values."
        )

    if (values < 0).any():
        raise ValueError(f"{required_metric} cannot contain negative values.")


def rank_by_degree(metrics: pd.DataFrame) -> pd.DataFrame:
    """Rank proteins according to degree, from highest to lowest.

    Ties are resolved alphabetically by Gene Symbol.

    Parameters
    ----------
    metrics : pandas.DataFrame
        Node metrics DataFrame containing protein and degree columns.

    Returns
    -------
    pandas.DataFrame
        All proteins sorted by degree, with an additional rank column.
    """
    _validate_metrics(metrics, "degree")

    ranked = metrics.copy()

    ranked = ranked.sort_values(
        by=["degree", "protein"],
        ascending=[False, True],
    ).reset_index(drop=True)

    ranked.insert(1, "rank", range(1, len(ranked) + 1))

    return ranked


def rank_by_betweenness(metrics: pd.DataFrame) -> pd.DataFrame:
    """Rank proteins according to betweenness centrality.

    Ties are resolved alphabetically by Gene Symbol.

    Parameters
    ----------
    metrics : pandas.DataFrame
        Node metrics DataFrame containing protein and
        betweenness_centrality columns.

    Returns
    -------
    pandas.DataFrame
        All proteins sorted by betweenness centrality, with an
        additional rank column.
    """
    _validate_metrics(metrics, "betweenness_centrality")

    ranked = metrics.copy()

    ranked = ranked.sort_values(
        by=["betweenness_centrality", "protein"],
        ascending=[False, True],
    ).reset_index(drop=True)

    ranked.insert(1, "rank", range(1, len(ranked) + 1))

    return ranked


def select_hubs(
    ranked_metrics: pd.DataFrame,
    metric: str,
    method: str = "top_n",
    value: int | float = 10,
) -> pd.DataFrame:
    """Select candidate hubs using Top N or percentile selection.

    Parameters
    ----------
    ranked_metrics : pandas.DataFrame
        Previously ranked node metrics DataFrame.
    metric : str
        Metric used for selection: "degree" or
        "betweenness_centrality".
    method : str, default="top_n"
        Selection method: "top_n" or "percentile".
    value : int or float, default=10
        Number of proteins for Top N, or percentile threshold
        between 0 and 100 for percentile selection.

    Returns
    -------
    pandas.DataFrame
        Selected candidate hubs, preserving the original metrics
        and ranking information.
    """
    if metric not in {"degree", "betweenness_centrality"}:
        raise ValueError(
            "metric must be 'degree' or 'betweenness_centrality'."
        )

    _validate_metrics(ranked_metrics, metric)

    if method not in {"top_n", "percentile"}:
        raise ValueError(
            "method must be 'top_n' or 'percentile'."
        )

    if method == "top_n":
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 1
        ):
            raise ValueError(
                "Top N selection requires a positive integer."
            )

        selected = ranked_metrics.head(value).copy()

    else:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or not 0 < value < 100
        ):
            raise ValueError(
                "Percentile must be a number between 0 and 100."
            )

        positive_values = ranked_metrics.loc[
            ranked_metrics[metric] > 0,
            metric,
        ]

        if positive_values.empty:
            selected = ranked_metrics.iloc[0:0].copy()
        else:
            threshold = positive_values.quantile(value / 100)

            selected = ranked_metrics.loc[
                ranked_metrics[metric] >= threshold
            ].copy()

    selected["selection_method"] = method
    selected["selection_value"] = value

    logger.info(
        "Selected %d candidate hubs using %s (%s).",
        len(selected),
        method,
        value,
    )

    return selected.reset_index(drop=True)


def identify_hubs(
    metrics: pd.DataFrame,
    method: str = "top_n",
    value: int | float = 10,
) -> dict[str, pd.DataFrame]:
    """Identify candidate hubs using independent degree and betweenness rankings.

    Parameters
    ----------
    metrics : pandas.DataFrame
        Node metrics DataFrame.
    method : str, default="top_n"
        Selection method: "top_n" or "percentile".
    value : int or float, default=10
        Number of proteins or percentile threshold.

    Returns
    -------
    dict
        Dictionary containing:
        - degree_hubs: candidate hubs selected by degree.
        - betweenness_hubs: candidate hubs selected by betweenness.
    """
    degree_ranking = rank_by_degree(metrics)
    betweenness_ranking = rank_by_betweenness(metrics)

    degree_hubs = select_hubs(
        degree_ranking,
        metric="degree",
        method=method,
        value=value,
    )

    betweenness_hubs = select_hubs(
        betweenness_ranking,
        metric="betweenness_centrality",
        method=method,
        value=value,
    )

    logger.info(
        "Hub identification completed: %d degree hubs, "
        "%d betweenness hubs.",
        len(degree_hubs),
        len(betweenness_hubs),
    )

    return {
        "degree_hubs": degree_hubs,
        "betweenness_hubs": betweenness_hubs,
    }
