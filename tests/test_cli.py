
"""Tests for the command-line interface."""

from pathlib import Path

import pandas as pd

from ppi_analysis import cli


def _make_pipeline_results(
    protein_ids,
    mapping,
    unmapped,
    raw_interactions,
    filtered_interactions,
    number_of_nodes=2,
    number_of_edges=1,
):
    """Create a complete synthetic result dictionary for CLI tests."""

    empty_enrichment = pd.DataFrame(
        {
            "term_id": [],
            "significant": [],
        }
    )

    return {
        # Data retrieval
        "protein_ids": protein_ids,
        "mapping": mapping,
        "unmapped": unmapped,
        "raw_interactions": raw_interactions,
        "filtered_interactions": filtered_interactions,

        # Network analysis
        "network_summary": {
            "number_of_nodes": number_of_nodes,
            "number_of_edges": number_of_edges,
            "density": 0.5 if number_of_edges else 0.0,
            "number_of_connected_components": 1 if number_of_nodes else 0,
            "number_of_isolated_nodes": (
                number_of_nodes if number_of_edges == 0 else 0
            ),
        },

        # Hub identification
        "hubs": {
            "degree_hubs": pd.DataFrame({"protein": ["TP53"]}),
            "betweenness_hubs": pd.DataFrame({"protein": ["MDM2"]}),
        },

        # Functional enrichment
        "ora_results": {
            "degree": pd.DataFrame(
                {
                    "term_id": ["GO:0000001", "GO:0000002"],
                    "significant": [True, False],
                }
            ),
            "betweenness": pd.DataFrame(
                {
                    "term_id": ["GO:0000003"],
                    "significant": [False],
                }
            ),
        },

        "gsea_results": {
            "degree": pd.DataFrame(
                {
                    "term_id": ["REACTOME_TEST"],
                    "significant": [True],
                }
            ),
            "betweenness": empty_enrichment.copy(),
        },
    }


def _mock_cli_dependencies(monkeypatch, pipeline_results, output_path):
    """Mock the analysis pipeline and the result exporter."""

    calls = {}

    def mock_pipeline(**kwargs):
        calls["pipeline_kwargs"] = kwargs
        return pipeline_results

    def mock_exporter(results, output_dir):
        calls["export_results"] = results
        calls["output_dir"] = output_dir
        return output_path

    monkeypatch.setattr(cli, "run_analysis_pipeline", mock_pipeline)
    monkeypatch.setattr(cli, "export_analysis_results", mock_exporter)

    return calls


def test_main_success(tmp_path, monkeypatch, capsys):
    """Test CLI execution when the complete analysis succeeds."""

    input_file = tmp_path / "proteins.csv"
    input_file.write_text(
        "protein_id\nTP53\nMDM2\n",
        encoding="utf-8",
    )

    output_path = tmp_path / "results" / "analysis_test"

    pipeline_results = _make_pipeline_results(
        protein_ids=["TP53", "MDM2"],
        mapping=pd.DataFrame(
            {"input_protein": ["TP53", "MDM2"]}
        ),
        unmapped=[],
        raw_interactions=pd.DataFrame(
            {"protein_a": ["TP53", "TP53", "MDM2"]}
        ),
        filtered_interactions=pd.DataFrame(
            {"protein_a": ["TP53", "MDM2"]}
        ),
    )

    calls = _mock_cli_dependencies(
        monkeypatch,
        pipeline_results,
        output_path,
    )

    exit_code = cli.main(
        [
            "--input",
            str(input_file),
            "--output-dir",
            str(tmp_path / "results"),
        ]
    )

    captured = capsys.readouterr()

    assert exit_code == 0

    assert "completed successfully" in captured.out
    assert "Input proteins: 2" in captured.out
    assert "STRING mapped proteins: 2" in captured.out
    assert "Unmapped input proteins: 0" in captured.out
    assert "Retrieved interactions: 3" in captured.out
    assert "Filtered interactions: 2" in captured.out

    assert "Network nodes: 2" in captured.out
    assert "Network edges: 1" in captured.out
    assert "Degree hubs: 1" in captured.out
    assert "Betweenness hubs: 1" in captured.out

    assert "Significant ORA terms (degree): 1" in captured.out
    assert "Significant ORA terms (betweenness): 0" in captured.out
    assert "Significant GSEA analyses: 1" in captured.out

    assert str(output_path) in captured.out
    assert str(output_path / "report.html") in captured.out
    assert str(
        output_path / "visualization" / "network.html"
    ) in captured.out

    # Verify that the complete analysis pipeline was called.
    assert calls["pipeline_kwargs"] == {
        "protein_file": input_file,
        "species": 9606,
        "network_type": "functional",
        "confidence_threshold": 700,
        "add_nodes": 0,
        "timeout": 30,
    }

    # Verify that the results were passed to the exporter.
    assert calls["export_results"] is pipeline_results
    assert calls["output_dir"] == tmp_path / "results"


def test_main_no_mapped_proteins(tmp_path, monkeypatch, capsys):
    """Test CLI execution when no input proteins are mapped."""

    input_file = tmp_path / "proteins.csv"
    input_file.write_text(
        "protein_id\nUNKNOWN1\nUNKNOWN2\n",
        encoding="utf-8",
    )

    pipeline_results = _make_pipeline_results(
        protein_ids=["UNKNOWN1", "UNKNOWN2"],
        mapping=pd.DataFrame(),
        unmapped=["UNKNOWN1", "UNKNOWN2"],
        raw_interactions=pd.DataFrame(),
        filtered_interactions=pd.DataFrame(),
        number_of_nodes=0,
        number_of_edges=0,
    )

    output_path = tmp_path / "results" / "analysis_test"

    _mock_cli_dependencies(
        monkeypatch,
        pipeline_results,
        output_path,
    )

    exit_code = cli.main(["--input", str(input_file)])
    captured = capsys.readouterr()

    assert exit_code == 0

    assert "completed successfully" in captured.out
    assert "Input proteins: 2" in captured.out
    assert "STRING mapped proteins: 0" in captured.out
    assert "Unmapped input proteins: 2" in captured.out
    assert "Retrieved interactions: 0" in captured.out
    assert "Filtered interactions: 0" in captured.out

    assert "Network nodes: 0" in captured.out
    assert "Network edges: 0" in captured.out


def test_main_no_interactions(tmp_path, monkeypatch, capsys):
    """Test CLI execution when proteins are mapped but no interactions exist."""

    input_file = tmp_path / "proteins.csv"
    input_file.write_text(
        "protein_id\nTP53\nMDM2\n",
        encoding="utf-8",
    )

    pipeline_results = _make_pipeline_results(
        protein_ids=["TP53", "MDM2"],
        mapping=pd.DataFrame(
            {"input_protein": ["TP53", "MDM2"]}
        ),
        unmapped=[],
        raw_interactions=pd.DataFrame(),
        filtered_interactions=pd.DataFrame(),
        number_of_nodes=2,
        number_of_edges=0,
    )

    output_path = tmp_path / "results" / "analysis_test"

    _mock_cli_dependencies(
        monkeypatch,
        pipeline_results,
        output_path,
    )

    exit_code = cli.main(["--input", str(input_file)])
    captured = capsys.readouterr()

    assert exit_code == 0

    assert "completed successfully" in captured.out
    assert "Input proteins: 2" in captured.out
    assert "STRING mapped proteins: 2" in captured.out
    assert "Unmapped input proteins: 0" in captured.out
    assert "Retrieved interactions: 0" in captured.out
    assert "Filtered interactions: 0" in captured.out

    assert "Network nodes: 2" in captured.out
    assert "Network edges: 0" in captured.out
    assert "Isolated proteins: 2" in captured.out
