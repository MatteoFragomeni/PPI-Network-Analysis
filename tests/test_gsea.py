"""Tests for preparing pre-ranked GSEA gene lists."""

import pandas as pd
import pytest

from ppi_analysis.gsea import prepare_gsea_rankings, run_gsea


@pytest.fixture
def metrics():
    return pd.DataFrame(
        {
            "protein": ["TP53", "MDM2", "EGFR", "BRCA1", "MYC"],
            "degree": [10, 8, 8, 4, 2],
            "betweenness_centrality": [0.50, 0.10, 0.30, 0.0, 0.20],
        }
    )


@pytest.fixture
def mapping():
    return pd.DataFrame(
        {
            "protein_id": ["TP53", "MDM2", "EGFR", "BRCA1", "MYC"],
            "gene_symbol": ["TP53", "MDM2", "EGFR", "BRCA1", "MYC"],
            "mapping_status": [
                "mapped", "mapped", "mapped", "mapped", "mapped"
            ],
        }
    )


def test_prepare_gsea_rankings_orders_scores(metrics, mapping):
    result = prepare_gsea_rankings(metrics, mapping)

    assert result["degree"].to_dict("records") == [
        {"gene_symbol": "TP53", "ranking_score": 10.0},
        {"gene_symbol": "EGFR", "ranking_score": 8.0},
        {"gene_symbol": "MDM2", "ranking_score": 8.0},
        {"gene_symbol": "BRCA1", "ranking_score": 4.0},
        {"gene_symbol": "MYC", "ranking_score": 2.0},
    ]

    assert result["betweenness"].to_dict("records") == [
        {"gene_symbol": "TP53", "ranking_score": 0.50},
        {"gene_symbol": "EGFR", "ranking_score": 0.30},
        {"gene_symbol": "MYC", "ranking_score": 0.20},
        {"gene_symbol": "MDM2", "ranking_score": 0.10},
        {"gene_symbol": "BRCA1", "ranking_score": 0.0},
    ]


def test_ties_are_sorted_alphabetically(metrics, mapping):
    result = prepare_gsea_rankings(metrics, mapping)

    tied_genes = result["degree"].loc[
        result["degree"]["ranking_score"] == 8,
        "gene_symbol",
    ].tolist()

    assert tied_genes == ["EGFR", "MDM2"]


def test_duplicate_gene_symbols_keep_highest_score(metrics, mapping):
    mapping.loc[mapping["protein_id"] == "EGFR", "gene_symbol"] = "MDM2"

    result = prepare_gsea_rankings(metrics, mapping)

    degree_scores = result["degree"].set_index("gene_symbol")[
        "ranking_score"
    ]
    betweenness_scores = result["betweenness"].set_index("gene_symbol")[
        "ranking_score"
    ]

    assert degree_scores["MDM2"] == 8.0
    assert betweenness_scores["MDM2"] == 0.30
    assert result["statistics"]["degree"][
        "duplicate_gene_symbols_collapsed"
    ] == 1
    assert result["statistics"]["betweenness"][
        "duplicate_gene_symbols_collapsed"
    ] == 1


def test_unmapped_and_ambiguous_proteins_are_excluded(metrics, mapping):
    mapping.loc[mapping["protein_id"] == "MYC", "mapping_status"] = "unmapped"
    mapping.loc[mapping["protein_id"] == "BRCA1", "mapping_status"] = "ambiguous"

    result = prepare_gsea_rankings(metrics, mapping)

    assert "MYC" not in result["degree"]["gene_symbol"].tolist()
    assert "BRCA1" not in result["degree"]["gene_symbol"].tolist()
    assert result["statistics"]["unmapped_proteins"] == 1
    assert result["statistics"]["ambiguous_proteins"] == 1


def test_missing_gene_symbol_is_excluded(metrics, mapping):
    mapping.loc[mapping["protein_id"] == "MYC", "gene_symbol"] = None

    result = prepare_gsea_rankings(metrics, mapping)

    assert "MYC" not in result["degree"]["gene_symbol"].tolist()
    assert result["statistics"]["missing_gene_symbols"] == 1


def test_protein_absent_from_mapping_is_counted(metrics, mapping):
    mapping = mapping.loc[mapping["protein_id"] != "MYC"].copy()

    result = prepare_gsea_rankings(metrics, mapping)

    assert result["statistics"]["not_in_mapping"] == 1
    assert "MYC" not in result["degree"]["gene_symbol"].tolist()


def test_missing_and_invalid_ranking_values_are_excluded(metrics, mapping):
    metrics.loc[metrics["protein"] == "MYC", "degree"] = None
    metrics.loc[metrics["protein"] == "BRCA1", "betweenness_centrality"] = float("inf")

    result = prepare_gsea_rankings(metrics, mapping)

    assert "MYC" not in result["degree"]["gene_symbol"].tolist()
    assert "BRCA1" not in result["betweenness"]["gene_symbol"].tolist()
    assert result["statistics"]["degree"][
        "missing_or_invalid_ranking_values"
    ] == 1
    assert result["statistics"]["betweenness"][
        "missing_or_invalid_ranking_values"
    ] == 1


def test_negative_and_non_integer_degree_are_excluded(metrics, mapping):
    metrics["degree"] = metrics["degree"].astype(float)
    metrics.loc[metrics["protein"] == "MYC", "degree"] = -1
    metrics.loc[metrics["protein"] == "BRCA1", "degree"] = 2.5

    result = prepare_gsea_rankings(metrics, mapping)

    assert "MYC" not in result["degree"]["gene_symbol"].tolist()
    assert "BRCA1" not in result["degree"]["gene_symbol"].tolist()
    assert result["statistics"]["degree"][
        "missing_or_invalid_ranking_values"
    ] == 2


def test_zero_scores_are_retained(metrics, mapping):
    metrics.loc[
        metrics["protein"] == "TP53",
        "betweenness_centrality",
    ] = 0.0

    result = prepare_gsea_rankings(metrics, mapping)

    assert "TP53" in result["betweenness"]["gene_symbol"].tolist()
    assert result["betweenness"].loc[
        result["betweenness"]["gene_symbol"] == "TP53",
        "ranking_score",
    ].iloc[0] == 0.0


def test_empty_inputs_return_empty_rankings():
    metrics = pd.DataFrame(
        columns=[
            "protein",
            "degree",
            "degree_centrality",
            "betweenness_centrality",
            "clustering_coefficient",
        ]
    )
    mapping = pd.DataFrame(
        columns=["protein_id", "gene_symbol", "mapping_status"]
    )

    result = prepare_gsea_rankings(metrics, mapping)

    assert result["degree"].empty
    assert result["betweenness"].empty
    assert result["statistics"]["total_proteins"] == 0


def test_invalid_input_types(metrics, mapping):
    with pytest.raises(TypeError, match="metrics"):
        prepare_gsea_rankings([], mapping)

    with pytest.raises(TypeError, match="mapping"):
        prepare_gsea_rankings(metrics, [])


def test_missing_required_columns(mapping):
    metrics = pd.DataFrame({"protein": ["TP53"], "degree": [1]})

    with pytest.raises(ValueError, match="metrics is missing required columns"):
        prepare_gsea_rankings(metrics, mapping)


def test_duplicate_protein_ids_are_rejected(metrics, mapping):
    mapping = pd.concat([mapping, mapping.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="mapping contains duplicated"):
        prepare_gsea_rankings(metrics, mapping)


def test_invalid_mapping_status_is_rejected(metrics, mapping):
    mapping.loc[0, "mapping_status"] = "unknown"

    with pytest.raises(ValueError, match="Invalid mapping status"):
        prepare_gsea_rankings(metrics, mapping)


def test_inputs_are_not_modified(metrics, mapping):
    metrics_before = metrics.copy(deep=True)
    mapping_before = mapping.copy(deep=True)

    prepare_gsea_rankings(metrics, mapping)

    pd.testing.assert_frame_equal(metrics, metrics_before)
    pd.testing.assert_frame_equal(mapping, mapping_before)



@pytest.fixture
def synthetic_gmt_files(tmp_path):
    collections = ["go_bp", "go_mf", "go_cc", "pathways"]
    paths = {}

    for collection in collections:
        path = tmp_path / f"{collection}.gmt"
        path.write_text(
            "SET_A\tSynthetic description A\tTP53\tMDM2\tEGFR\n"
            "SET_B\tSynthetic description B\tBRCA1\tMYC\tTP53\n",
            encoding="utf-8",
        )
        paths[collection] = path

    return paths


@pytest.fixture
def valid_rankings():
    degree = pd.DataFrame(
        {
            "gene_symbol": ["TP53", "EGFR", "MDM2", "BRCA1", "MYC"],
            "ranking_score": [10.0, 8.0, 8.0, 4.0, 2.0],
        }
    )
    betweenness = pd.DataFrame(
        {
            "gene_symbol": ["TP53", "EGFR", "MYC", "MDM2", "BRCA1"],
            "ranking_score": [0.5, 0.3, 0.2, 0.1, 0.0],
        }
    )
    return {"degree": degree, "betweenness": betweenness}


def test_run_gsea_executes_eight_analyses(
    monkeypatch, valid_rankings, synthetic_gmt_files
):
    class FakeResult:
        res2d = pd.DataFrame(
            {
                "Term": ["SET_A"],
                "ES": [0.6],
                "NES": [1.5],
                "NOM p-val": [0.01],
                "FDR q-val": [0.04],
                "FWER p-val": [0.08],
                "Lead_genes": ["TP53;MDM2"],
            }
        )

    calls = []

    def fake_prerank(**kwargs):
        calls.append(kwargs)
        return FakeResult()

    monkeypatch.setattr("ppi_analysis.gsea.gp.prerank", fake_prerank)

    results = run_gsea(
        valid_rankings,
        synthetic_gmt_files,
        min_size=2,
        max_size=10,
        permutation_num=100,
    )

    assert len(calls) == 8
    assert set(results) == {
        "degree_go_bp",
        "degree_go_mf",
        "degree_go_cc",
        "degree_pathways",
        "betweenness_go_bp",
        "betweenness_go_mf",
        "betweenness_go_cc",
        "betweenness_pathways",
    }
    assert all(len(table) == 1 for table in results.values())


def test_run_gsea_normalises_result_columns(
    monkeypatch, valid_rankings, synthetic_gmt_files
):
    class FakeResult:
        res2d = pd.DataFrame(
            {
                "Term": ["SET_A"],
                "ES": [0.6],
                "NES": [1.5],
                "NOM p-val": [0.01],
                "FDR q-val": [0.04],
                "FWER p-val": [0.08],
                "Lead_genes": ["TP53;MDM2"],
            }
        )

    monkeypatch.setattr(
        "ppi_analysis.gsea.gp.prerank",
        lambda **kwargs: FakeResult(),
    )

    results = run_gsea(
        valid_rankings,
        synthetic_gmt_files,
        min_size=2,
        max_size=10,
        permutation_num=100,
    )

    row = results["degree_go_bp"].iloc[0]
    assert row["term"] == "SET_A"
    assert row["description"] == "Synthetic description A"
    assert row["nes"] == 1.5
    assert row["nominal_p_value"] == 0.01
    assert row["fdr_q_value"] == 0.04
    assert row["gene_set_size"] == 3
    assert row["leading_edge_genes"] == "TP53;MDM2"
    assert bool(row["significant"]) is True


def test_run_gsea_marks_non_significant_terms(
    monkeypatch, valid_rankings, synthetic_gmt_files
):
    class FakeResult:
        res2d = pd.DataFrame(
            {
                "Term": ["SET_A"],
                "ES": [0.6],
                "NES": [1.1],
                "NOM p-val": [0.2],
                "FDR q-val": [0.2],
                "Lead_genes": ["TP53"],
            }
        )

    monkeypatch.setattr(
        "ppi_analysis.gsea.gp.prerank",
        lambda **kwargs: FakeResult(),
    )

    results = run_gsea(
        valid_rankings,
        synthetic_gmt_files,
        min_size=2,
        max_size=10,
        permutation_num=100,
    )

    assert not results["degree_go_bp"].iloc[0]["significant"]


def test_run_gsea_handles_empty_gseapy_results(
    monkeypatch, valid_rankings, synthetic_gmt_files
):
    class FakeResult:
        res2d = pd.DataFrame()

    monkeypatch.setattr(
        "ppi_analysis.gsea.gp.prerank",
        lambda **kwargs: FakeResult(),
    )

    results = run_gsea(
        valid_rankings,
        synthetic_gmt_files,
        min_size=2,
        max_size=10,
        permutation_num=100,
    )

    assert results["degree_go_bp"].empty
    assert list(results["degree_go_bp"].columns)


def test_run_gsea_rejects_unsorted_ranking(
    valid_rankings, synthetic_gmt_files
):
    valid_rankings["degree"] = valid_rankings["degree"].iloc[::-1].reset_index(
        drop=True
    )

    with pytest.raises(ValueError, match="must be sorted"):
        run_gsea(
            valid_rankings,
            synthetic_gmt_files,
            min_size=2,
            max_size=10,
            permutation_num=100,
        )


def test_run_gsea_rejects_missing_gmt_file(valid_rankings, synthetic_gmt_files):
    synthetic_gmt_files["go_bp"] = (
        synthetic_gmt_files["go_bp"].parent / "missing.gmt"
    )

    with pytest.raises(FileNotFoundError, match="was not found"):
        run_gsea(valid_rankings, synthetic_gmt_files)


def test_run_gsea_rejects_missing_collection(
    valid_rankings, synthetic_gmt_files
):
    del synthetic_gmt_files["go_cc"]

    with pytest.raises(ValueError, match="must contain exactly"):
        run_gsea(valid_rankings, synthetic_gmt_files)


def test_run_gsea_rejects_invalid_parameters(
    valid_rankings, synthetic_gmt_files
):
    with pytest.raises(ValueError, match="min_size"):
        run_gsea(
            valid_rankings,
            synthetic_gmt_files,
            min_size=0,
        )

    with pytest.raises(ValueError, match="max_size"):
        run_gsea(
            valid_rankings,
            synthetic_gmt_files,
            min_size=20,
            max_size=10,
        )

    with pytest.raises(ValueError, match="permutation_num"):
        run_gsea(
            valid_rankings,
            synthetic_gmt_files,
            permutation_num=0,
        )


def test_run_gsea_wraps_gseapy_errors(
    monkeypatch, valid_rankings, synthetic_gmt_files
):
    def failing_prerank(**kwargs):
        raise ValueError("synthetic GSEApy failure")

    monkeypatch.setattr(
        "ppi_analysis.gsea.gp.prerank",
        failing_prerank,
    )

    with pytest.raises(RuntimeError, match="degree_go_bp"):
        run_gsea(
            valid_rankings,
            synthetic_gmt_files,
            min_size=2,
            max_size=10,
            permutation_num=100,
        )


def test_run_gsea_passes_reproducibility_parameters(
    monkeypatch, valid_rankings, synthetic_gmt_files
):
    captured = []

    class FakeResult:
        res2d = pd.DataFrame()

    def fake_prerank(**kwargs):
        captured.append(kwargs)
        return FakeResult()

    monkeypatch.setattr(
        "ppi_analysis.gsea.gp.prerank",
        fake_prerank,
    )

    run_gsea(
        valid_rankings,
        synthetic_gmt_files,
        min_size=2,
        max_size=10,
        permutation_num=123,
        seed=17,
        threads=1,
    )

    assert captured[0]["permutation_num"] == 123
    assert captured[0]["seed"] == 17
    assert captured[0]["threads"] == 1
    assert captured[0]["outdir"] is None
