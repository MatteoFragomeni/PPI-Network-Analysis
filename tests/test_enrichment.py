"""Tests for functional enrichment input preparation and g:Profiler ORA."""

from unittest.mock import Mock

import pandas as pd
import pytest
from scipy.stats import hypergeom

from ppi_analysis.enrichment import (
    ENRICHMENT_COLUMNS,
    GPROFILER_API_URL,
    prepare_enrichment_inputs,
    run_gprofiler_enrichment,
)


@pytest.fixture
def mapping():
    return pd.DataFrame(
        {
            "protein_id": [
                "TP53",
                "MDM2",
                "EGFR",
                "BAD",
                "AMB",
                "MISS",
                "MULTI",
            ],
            "ensembl_gene_id": [
                "ENSG00000000001",
                "ENSG00000000002",
                "ENSG00000000002",
                None,
                "ENSG00000000005;ENSG00000000006",
                None,
                "ENSG00000000007;ENSG00000000008",
            ],
            "mapping_status": [
                "mapped",
                "mapped",
                "mapped",
                "unmapped",
                "ambiguous",
                "mapped",
                "mapped",
            ],
        }
    )


@pytest.fixture
def hubs():
    return {
        "degree_hubs": pd.DataFrame(
            {
                "protein": [
                    "TP53",
                    "MDM2",
                    "BAD",
                    "UNKNOWN",
                    "MISS",
                    "AMB",
                    "MULTI",
                ]
            }
        ),
        "betweenness_hubs": pd.DataFrame(
            {"protein": ["EGFR", "TP53"]}
        ),
    }


def test_prepare_enrichment_inputs(mapping, hubs):
    result = prepare_enrichment_inputs(mapping, hubs)

    assert result["degree_genes"] == [
        "ENSG00000000001",
        "ENSG00000000002",
    ]
    assert result["betweenness_genes"] == [
        "ENSG00000000002",
        "ENSG00000000001",
    ]
    assert result["background_genes"] == [
        "ENSG00000000001",
        "ENSG00000000002",
    ]


def test_mapping_exclusion_statistics(mapping, hubs):
    result = prepare_enrichment_inputs(mapping, hubs)
    statistics = result["statistics"]["mapping"]

    assert statistics["total_proteins"] == 7
    assert statistics["eligible_proteins"] == 3
    assert statistics["excluded_unmapped"] == 1
    assert statistics["excluded_ambiguous"] == 1
    assert statistics["excluded_missing_ensembl"] == 1
    assert statistics["excluded_multiple_ensembl"] == 1
    assert statistics["duplicate_ensembl_ids"] == 1


def test_degree_hub_exclusion_statistics(mapping, hubs):
    result = prepare_enrichment_inputs(mapping, hubs)
    statistics = result["statistics"]["degree_hubs"]

    assert statistics["input_count"] == 7
    assert statistics["eligible_count"] == 2
    assert statistics["not_in_mapping"] == 1
    assert statistics["unmapped"] == 1
    assert statistics["ambiguous"] == 1
    assert statistics["missing_ensembl"] == 1
    assert statistics["multiple_ensembl"] == 1


def test_same_gene_can_be_present_in_both_hub_lists(mapping, hubs):
    result = prepare_enrichment_inputs(mapping, hubs)

    assert "ENSG00000000001" in result["degree_genes"]
    assert "ENSG00000000001" in result["betweenness_genes"]


def test_empty_hub_list(mapping):
    hubs = {
        "degree_hubs": pd.DataFrame(columns=["protein"]),
        "betweenness_hubs": pd.DataFrame(columns=["protein"]),
    }

    result = prepare_enrichment_inputs(mapping, hubs)

    assert result["degree_genes"] == []
    assert result["betweenness_genes"] == []
    assert len(result["background_genes"]) == 2


def test_empty_mapping():
    mapping = pd.DataFrame(
        columns=[
            "protein_id",
            "ensembl_gene_id",
            "mapping_status",
        ]
    )
    hubs = {
        "degree_hubs": pd.DataFrame(columns=["protein"]),
        "betweenness_hubs": pd.DataFrame(columns=["protein"]),
    }

    result = prepare_enrichment_inputs(mapping, hubs)

    assert result["degree_genes"] == []
    assert result["betweenness_genes"] == []
    assert result["background_genes"] == []


def test_invalid_mapping_type(hubs):
    with pytest.raises(TypeError, match="mapping"):
        prepare_enrichment_inputs([], hubs)


def test_invalid_hubs_type(mapping):
    with pytest.raises(TypeError, match="hubs"):
        prepare_enrichment_inputs(mapping, [])


def test_missing_mapping_column(hubs):
    mapping = pd.DataFrame(
        {
            "protein_id": ["TP53"],
            "mapping_status": ["mapped"],
        }
    )

    with pytest.raises(ValueError, match="missing required columns"):
        prepare_enrichment_inputs(mapping, hubs)


def test_missing_hub_key(mapping):
    hubs = {
        "degree_hubs": pd.DataFrame({"protein": ["TP53"]})
    }

    with pytest.raises(ValueError, match="Missing hub DataFrames"):
        prepare_enrichment_inputs(mapping, hubs)


def test_missing_hub_column(mapping):
    hubs = {
        "degree_hubs": pd.DataFrame({"gene": ["TP53"]}),
        "betweenness_hubs": pd.DataFrame({"protein": ["TP53"]}),
    }

    with pytest.raises(ValueError, match="missing required columns"):
        prepare_enrichment_inputs(mapping, hubs)


def test_duplicate_protein_ids_in_mapping(mapping, hubs):
    duplicated_row = mapping.iloc[[0]]
    mapping = pd.concat([mapping, duplicated_row], ignore_index=True)

    with pytest.raises(ValueError, match="duplicated protein"):
        prepare_enrichment_inputs(mapping, hubs)


def test_missing_mapping_protein_id(mapping, hubs):
    mapping.loc[0, "protein_id"] = None

    with pytest.raises(ValueError, match="missing protein identifiers"):
        prepare_enrichment_inputs(mapping, hubs)


def test_invalid_mapping_status(mapping, hubs):
    mapping.loc[0, "mapping_status"] = "unknown"

    with pytest.raises(ValueError, match="Invalid mapping status"):
        prepare_enrichment_inputs(mapping, hubs)


def test_empty_hub_protein_identifier(mapping, hubs):
    hubs["degree_hubs"].loc[0, "protein"] = ""

    with pytest.raises(ValueError, match="non-empty strings"):
        prepare_enrichment_inputs(mapping, hubs)


@pytest.fixture
def gprofiler_response():
    """Mock a g:Profiler response for a two-gene query.

    The first query gene intersects the term; the second does not.
    Each inner intersections list contains evidence codes for the
    corresponding Ensembl ID in meta.genes_metadata.
    """
    return {
        "meta": {
            "genes_metadata": {
                "query": {
                    "query_1": {
                        "ensgs": [
                            "ENSG00000000001",
                            "ENSG00000000002",
                        ]
                    }
                }
            }
        },
        "result": [
            {
                "source": "GO:BP",
                "native": "GO:0006915",
                "name": "apoptotic process",
                "description": "Programmed cell death",
                "p_value": 0.01,
                "significant": True,
                "term_size": 2,
                "query_size": 1,
                "intersection_size": 1,
                "effective_domain_size": 3,
                "intersections": [["IDA", "IEA"], []],
            }
        ],
    }


def _mock_gprofiler_post(monkeypatch, response_data):
    """Patch requests.post to return a specified g:Profiler response."""
    mock_response = Mock()
    mock_response.json.return_value = response_data
    mock_response.raise_for_status.return_value = None

    mock_post = Mock(return_value=mock_response)
    monkeypatch.setattr(
        "ppi_analysis.enrichment.requests.post",
        mock_post,
    )
    return mock_post


def test_run_gprofiler_enrichment(monkeypatch, gprofiler_response):
    _mock_gprofiler_post(monkeypatch, gprofiler_response)

    result = run_gprofiler_enrichment(
        query_genes=[
            "ENSG00000000001",
            "ENSG00000000002",
        ],
        background_genes=[
            "ENSG00000000001",
            "ENSG00000000002",
            "ENSG00000000003",
        ],
        sources=["GO:BP"],
    )

    assert len(result) == 1
    assert result.loc[0, "source"] == "GO:BP"
    assert result.loc[0, "term_id"] == "GO:0006915"
    assert result.loc[0, "term_name"] == "apoptotic process"
    assert result.loc[0, "p_value_adjusted"] == 0.01
    assert result.loc[0, "significant"] is True or bool(
        result.loc[0, "significant"]
    )
    assert result.loc[0, "intersections"] == ["ENSG00000000001"]
    assert result.loc[0, "evidence_codes"] == {
        "ENSG00000000001": ["IDA", "IEA"]
    }
    assert list(result.columns) == ENRICHMENT_COLUMNS


def test_raw_p_value_calculation(monkeypatch, gprofiler_response):
    # This test uses a one-gene query, so adapt the mock metadata accordingly.
    gprofiler_response["meta"]["genes_metadata"]["query"]["query_1"][
        "ensgs"
    ] = ["ENSG00000000001"]
    gprofiler_response["result"][0]["intersections"] = [["IDA", "IEA"]]

    _mock_gprofiler_post(monkeypatch, gprofiler_response)

    result = run_gprofiler_enrichment(
        query_genes=["ENSG00000000001"],
        background_genes=[
            "ENSG00000000001",
            "ENSG00000000002",
            "ENSG00000000003",
        ],
        sources=["GO:BP"],
    )

    expected = hypergeom.sf(0, 3, 2, 1)

    assert result.loc[0, "p_value_raw"] == pytest.approx(expected)


def test_gprofiler_request_parameters(monkeypatch, gprofiler_response):
    gprofiler_response["meta"]["genes_metadata"]["query"]["query_1"][
        "ensgs"
    ] = ["ENSG00000000001"]
    gprofiler_response["result"][0]["intersections"] = [["IDA", "IEA"]]

    mock_post = _mock_gprofiler_post(monkeypatch, gprofiler_response)

    run_gprofiler_enrichment(
        query_genes=["ENSG00000000001"],
        background_genes=[
            "ENSG00000000001",
            "ENSG00000000002",
            "ENSG00000000003",
        ],
        sources=["GO:BP", "REAC"],
    )

    args, kwargs = mock_post.call_args

    assert args[0] == GPROFILER_API_URL
    assert kwargs["json"]["organism"] == "hsapiens"
    assert kwargs["json"]["domain_scope"] == "custom_annotated"
    assert kwargs["json"]["significance_threshold_method"] == "fdr"
    assert kwargs["json"]["user_threshold"] == 0.05
    assert kwargs["json"]["all_results"] is True
    assert kwargs["json"]["sources"] == ["GO:BP", "REAC"]
    assert kwargs["json"]["no_evidences"] is False


def test_empty_query_returns_empty_dataframe(monkeypatch):
    mock_post = Mock()
    monkeypatch.setattr(
        "ppi_analysis.enrichment.requests.post",
        mock_post,
    )

    result = run_gprofiler_enrichment(
        query_genes=[],
        background_genes=["ENSG00000000001"],
        sources=["GO:BP"],
    )

    assert result.empty
    assert list(result.columns) == ENRICHMENT_COLUMNS
    mock_post.assert_not_called()


def test_empty_api_results(monkeypatch):
    _mock_gprofiler_post(monkeypatch, {"result": []})

    result = run_gprofiler_enrichment(
        query_genes=["ENSG00000000001"],
        background_genes=["ENSG00000000001"],
        sources=["GO:BP"],
    )

    assert result.empty
    assert list(result.columns) == ENRICHMENT_COLUMNS


def test_api_request_error(monkeypatch):
    import requests

    mock_post = Mock(
        side_effect=requests.exceptions.ConnectionError("Connection failed")
    )
    monkeypatch.setattr(
        "ppi_analysis.enrichment.requests.post",
        mock_post,
    )

    with pytest.raises(RuntimeError, match="Failed to retrieve"):
        run_gprofiler_enrichment(
            query_genes=["ENSG00000000001"],
            background_genes=["ENSG00000000001"],
            sources=["GO:BP"],
        )


def test_invalid_source():
    with pytest.raises(ValueError, match="Unsupported sources"):
        run_gprofiler_enrichment(
            query_genes=["ENSG00000000001"],
            background_genes=["ENSG00000000001"],
            sources=["INVALID"],
        )


def test_query_not_in_background():
    with pytest.raises(ValueError, match="included in background"):
        run_gprofiler_enrichment(
            query_genes=["ENSG00000000001"],
            background_genes=["ENSG00000000002"],
            sources=["GO:BP"],
        )


def test_invalid_correction_method():
    with pytest.raises(ValueError, match="Only the 'fdr'"):
        run_gprofiler_enrichment(
            query_genes=["ENSG00000000001"],
            background_genes=["ENSG00000000001"],
            sources=["GO:BP"],
            correction_method="g_SCS",
        )


def test_duplicate_query_genes():
    with pytest.raises(ValueError, match="unique gene IDs"):
        run_gprofiler_enrichment(
            query_genes=[
                "ENSG00000000001",
                "ENSG00000000001",
            ],
            background_genes=["ENSG00000000001"],
            sources=["GO:BP"],
        )


def test_invalid_api_response(monkeypatch):
    _mock_gprofiler_post(monkeypatch, {"unexpected": []})

    with pytest.raises(RuntimeError, match="result list"):
        run_gprofiler_enrichment(
            query_genes=["ENSG00000000001"],
            background_genes=["ENSG00000000001"],
            sources=["GO:BP"],
        )


def test_missing_query_gene_metadata(monkeypatch, gprofiler_response):
    del gprofiler_response["meta"]

    _mock_gprofiler_post(monkeypatch, gprofiler_response)

    with pytest.raises(RuntimeError, match="query gene metadata"):
        run_gprofiler_enrichment(
            query_genes=[
                "ENSG00000000001",
                "ENSG00000000002",
            ],
            background_genes=[
                "ENSG00000000001",
                "ENSG00000000002",
                "ENSG00000000003",
            ],
            sources=["GO:BP"],
        )


def test_intersections_length_must_match_query_metadata(
    monkeypatch,
    gprofiler_response,
):
    gprofiler_response["result"][0]["intersections"] = [["IDA"]]

    _mock_gprofiler_post(monkeypatch, gprofiler_response)

    with pytest.raises(RuntimeError, match="inconsistent intersection data"):
        run_gprofiler_enrichment(
            query_genes=[
                "ENSG00000000001",
                "ENSG00000000002",
            ],
            background_genes=[
                "ENSG00000000001",
                "ENSG00000000002",
                "ENSG00000000003",
            ],
            sources=["GO:BP"],
        )


def test_intersection_size_must_match_genes(
    monkeypatch,
    gprofiler_response,
):
    gprofiler_response["result"][0]["intersection_size"] = 2
    gprofiler_response["result"][0]["query_size"] = 2

    _mock_gprofiler_post(monkeypatch, gprofiler_response)

    with pytest.raises(RuntimeError, match="Intersection size"):
        run_gprofiler_enrichment(
            query_genes=[
                "ENSG00000000001",
                "ENSG00000000002",
            ],
            background_genes=[
                "ENSG00000000001",
                "ENSG00000000002",
                "ENSG00000000003",
            ],
            sources=["GO:BP"],
        )


def test_invalid_evidence_data(monkeypatch, gprofiler_response):
    gprofiler_response["result"][0]["intersections"] = [
        "IDA",
        [],
    ]

    _mock_gprofiler_post(monkeypatch, gprofiler_response)

    with pytest.raises(RuntimeError, match="invalid evidence-code data"):
        run_gprofiler_enrichment(
            query_genes=[
                "ENSG00000000001",
                "ENSG00000000002",
            ],
            background_genes=[
                "ENSG00000000001",
                "ENSG00000000002",
                "ENSG00000000003",
            ],
            sources=["GO:BP"],
        )
