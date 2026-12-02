
"""Tests for the command-line interface."""

import pandas as pd

from ppi_analysis import cli


def test_main_success(tmp_path, monkeypatch, capsys):
    """Test CLI execution when the pipeline completes successfully."""
    input_file = tmp_path / "proteins.csv"
    input_file.write_text("protein_id\nTP53\nMDM2\n", encoding="utf-8")

    pipeline_results = {
        "protein_ids": ["TP53", "MDM2"],
        "mapping": pd.DataFrame({"input_protein": ["TP53", "MDM2"]}),
        "unmapped": [],
        "raw_interactions": pd.DataFrame(
            {"protein_a": ["TP53", "TP53", "MDM2"]}
        ),
        "filtered_interactions": pd.DataFrame(
            {"protein_a": ["TP53", "MDM2"]}
        ),
    }

    def mock_pipeline(**kwargs):
        return pipeline_results

    monkeypatch.setattr(cli, "run_data_pipeline", mock_pipeline)

    exit_code = cli.main(["--input", str(input_file)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "completed successfully" in captured.out
    assert "Input proteins: 2" in captured.out
    assert "Mapped proteins: 2" in captured.out
    assert "Unmapped proteins: 0" in captured.out
    assert "Retrieved interactions: 3" in captured.out
    assert "Filtered interactions: 2" in captured.out


def test_main_no_mapped_proteins(tmp_path, monkeypatch, capsys):
    """Test CLI execution when no input proteins are mapped."""
    input_file = tmp_path / "proteins.csv"
    input_file.write_text("protein_id\nUNKNOWN1\nUNKNOWN2\n", encoding="utf-8")

    pipeline_results = {
        "protein_ids": ["UNKNOWN1", "UNKNOWN2"],
        "mapping": pd.DataFrame(),
        "unmapped": ["UNKNOWN1", "UNKNOWN2"],
        "raw_interactions": pd.DataFrame(),
        "filtered_interactions": pd.DataFrame(),
    }

    monkeypatch.setattr(
        cli,
        "run_data_pipeline",
        lambda **kwargs: pipeline_results,
    )

    exit_code = cli.main(["--input", str(input_file)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "completed successfully" in captured.out
    assert "Input proteins: 2" in captured.out
    assert "Mapped proteins: 0" in captured.out
    assert "Unmapped proteins: 2" in captured.out
    assert "Retrieved interactions: 0" in captured.out
    assert "Filtered interactions: 0" in captured.out


def test_main_no_interactions(tmp_path, monkeypatch, capsys):
    """Test CLI execution when proteins are mapped but no interactions exist."""
    input_file = tmp_path / "proteins.csv"
    input_file.write_text("protein_id\nTP53\nMDM2\n", encoding="utf-8")

    pipeline_results = {
        "protein_ids": ["TP53", "MDM2"],
        "mapping": pd.DataFrame({"input_protein": ["TP53", "MDM2"]}),
        "unmapped": [],
        "raw_interactions": pd.DataFrame(),
        "filtered_interactions": pd.DataFrame(),
    }

    monkeypatch.setattr(
        cli,
        "run_data_pipeline",
        lambda **kwargs: pipeline_results,
    )

    exit_code = cli.main(["--input", str(input_file)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "completed successfully" in captured.out
    assert "Input proteins: 2" in captured.out
    assert "Mapped proteins: 2" in captured.out
    assert "Unmapped proteins: 0" in captured.out
    assert "Retrieved interactions: 0" in captured.out
    assert "Filtered interactions: 0" in captured.out
