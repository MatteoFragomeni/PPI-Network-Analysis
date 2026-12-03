
"""Tests for hub identification and ranking."""

import pandas as pd
import pytest

from ppi_analysis.hubs import (
    identify_hubs,
    rank_by_degree,
    rank_by_betweenness,
    select_hubs,
)


@pytest.fixture
def example_metrics():
    """Create an example node metrics DataFrame."""
    return pd.DataFrame(
        {
            "protein": ["TP53", "MDM2", "EGFR", "BRCA1", "ATM"],
            "degree": [10, 8, 8, 4, 0],
            "degree_centrality": [1.0, 0.8, 0.8, 0.4, 0.0],
            "betweenness_centrality": [0.4, 0.2, 0.1, 0.0, 0.0],
            "clustering_coefficient": [0.5, 0.8, 0.3, 0.0, 0.0],
        }
    )


def test_rank_by_degree(example_metrics):
    """Proteins should be ranked by degree, with alphabetical tie-breaking."""
    ranked = rank_by_degree(example_metrics)

    assert ranked["protein"].tolist() == [
        "TP53",
        "EGFR",
        "MDM2",
        "BRCA1",
        "ATM",
    ]

    assert ranked["rank"].tolist() == [1, 2, 3, 4, 5]


def test_rank_by_betweenness(example_metrics):
    """Proteins should be ranked by betweenness centrality."""
    ranked = rank_by_betweenness(example_metrics)

    assert ranked["protein"].tolist() == [
        "TP53",
        "MDM2",
        "EGFR",
        "ATM",
        "BRCA1",
    ]

    assert ranked["rank"].tolist() == [1, 2, 3, 4, 5]


def test_rankings_preserve_original_metrics(example_metrics):
    """Ranking should preserve all original metric columns."""
    ranked = rank_by_degree(example_metrics)

    for column in example_metrics.columns:
        assert column in ranked.columns


def test_top_n_selection(example_metrics):
    """Top N should return exactly N proteins when enough are available."""
    ranked = rank_by_degree(example_metrics)

    selected = select_hubs(
        ranked,
        metric="degree",
        method="top_n",
        value=3,
    )

    assert selected["protein"].tolist() == ["TP53", "EGFR", "MDM2"]
    assert len(selected) == 3


def test_top_n_selection_default_value(example_metrics):
    """The default Top N selection should be 10."""
    ranked = rank_by_degree(example_metrics)

    selected = select_hubs(
        ranked,
        metric="degree",
    )

    assert len(selected) == 5


def test_top_n_larger_than_network(example_metrics):
    """Top N should return all available proteins if N exceeds network size."""
    ranked = rank_by_degree(example_metrics)

    selected = select_hubs(
        ranked,
        metric="degree",
        method="top_n",
        value=10,
    )

    assert len(selected) == 5


def test_top_n_ties_are_resolved_alphabetically(example_metrics):
    """Tied proteins should follow alphabetical order."""
    ranked = rank_by_degree(example_metrics)

    selected = select_hubs(
        ranked,
        metric="degree",
        method="top_n",
        value=2,
    )

    assert selected["protein"].tolist() == ["TP53", "EGFR"]


def test_percentile_selection_by_degree(example_metrics):
    """Percentile selection should use only positive metric values."""
    ranked = rank_by_degree(example_metrics)

    selected = select_hubs(
        ranked,
        metric="degree",
        method="percentile",
        value=50,
    )

    assert selected["protein"].tolist() == ["TP53", "EGFR", "MDM2"]


def test_percentile_selection_by_betweenness(example_metrics):
    """Betweenness percentile selection should exclude zero values."""
    ranked = rank_by_betweenness(example_metrics)

    selected = select_hubs(
        ranked,
        metric="betweenness_centrality",
        method="percentile",
        value=50,
    )

    assert selected["protein"].tolist() == ["TP53", "MDM2"]


def test_percentile_selection_with_all_zero_values():
    """No hubs should be selected if all metric values are zero."""
    metrics = pd.DataFrame(
        {
            "protein": ["A", "B", "C"],
            "degree": [0, 0, 0],
        }
    )

    selected = select_hubs(
        metrics,
        metric="degree",
        method="percentile",
        value=90,
    )

    assert selected.empty


def test_selection_metadata(example_metrics):
    """Selected hubs should retain selection method and value."""
    ranked = rank_by_degree(example_metrics)

    selected = select_hubs(
        ranked,
        metric="degree",
        method="top_n",
        value=3,
    )

    assert (selected["selection_method"] == "top_n").all()
    assert (selected["selection_value"] == 3).all()


def test_identify_hubs_returns_two_independent_results(example_metrics):
    """Hub identification should return separate degree and betweenness results."""
    results = identify_hubs(example_metrics, method="top_n", value=2)

    assert set(results) == {"degree_hubs", "betweenness_hubs"}

    assert results["degree_hubs"]["protein"].tolist() == [
        "TP53",
        "EGFR",
    ]

    assert results["betweenness_hubs"]["protein"].tolist() == [
        "TP53",
        "MDM2",
    ]


def test_identify_hubs_default_selection(example_metrics):
    """Hub identification should use Top 10 by default."""
    results = identify_hubs(example_metrics)

    assert len(results["degree_hubs"]) == 5
    assert len(results["betweenness_hubs"]) == 5


def test_invalid_metrics_type():
    """Metrics input must be a pandas DataFrame."""
    with pytest.raises(TypeError, match="pandas DataFrame"):
        rank_by_degree(None)


def test_missing_metric_column(example_metrics):
    """Ranking should fail if the required metric column is missing."""
    metrics = example_metrics.drop(columns=["degree"])

    with pytest.raises(ValueError, match="missing required columns"):
        rank_by_degree(metrics)


def test_duplicate_protein_identifiers(example_metrics):
    """Protein identifiers must be unique."""
    metrics = pd.concat(
        [example_metrics, example_metrics.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="must be unique"):
        rank_by_degree(metrics)


def test_negative_metric_values(example_metrics):
    """Centrality metrics cannot contain negative values."""
    metrics = example_metrics.copy()
    metrics.loc[0, "degree"] = -1

    with pytest.raises(ValueError, match="cannot contain negative values"):
        rank_by_degree(metrics)


def test_invalid_selection_method(example_metrics):
    """Only Top N and percentile selection methods are accepted."""
    ranked = rank_by_degree(example_metrics)

    with pytest.raises(ValueError, match="method must be"):
        select_hubs(
            ranked,
            metric="degree",
            method="invalid",
            value=10,
        )


def test_invalid_metric_name(example_metrics):
    """Only degree and betweenness can be used for hub selection."""
    ranked = rank_by_degree(example_metrics)

    with pytest.raises(ValueError, match="metric must be"):
        select_hubs(
            ranked,
            metric="clustering_coefficient",
        )


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_invalid_top_n_values(example_metrics, value):
    """Top N requires a positive integer."""
    ranked = rank_by_degree(example_metrics)

    with pytest.raises(ValueError, match="positive integer"):
        select_hubs(
            ranked,
            metric="degree",
            method="top_n",
            value=value,
        )


@pytest.mark.parametrize("value", [0, 100, -10, 110, float("nan"), True])
def test_invalid_percentile_values(example_metrics, value):
    """Percentile must be strictly between 0 and 100."""
    ranked = rank_by_degree(example_metrics)

    with pytest.raises(ValueError, match="between 0 and 100"):
        select_hubs(
            ranked,
            metric="degree",
            method="percentile",
            value=value,
        )
