
"""Tests for the PPI data-processing pipeline."""

import pandas as pd

from ppi_analysis import pipeline


def test_run_data_pipeline_success(monkeypatch):
    """Test the complete pipeline with valid interactions."""

    protein_ids = ["TP53", "MDM2", "EGFR", "BRCA1"]

    mapping = pd.DataFrame(
        {
            "input_protein": ["TP53", "MDM2", "EGFR"],
            "string_id": [
                "9606.TP53",
                "9606.MDM2",
                "9606.EGFR",
            ],
            "taxon_id": ["9606", "9606", "9606"],
        }
    )

    raw_interactions = pd.DataFrame(
        {
            "protein_a": ["TP53", "MDM2", "TP53"],
            "protein_b": ["MDM2", "TP53", "EGFR"],
            "string_id_a": [
                "9606.TP53",
                "9606.MDM2",
                "9606.TP53",
            ],
            "string_id_b": [
                "9606.MDM2",
                "9606.TP53",
                "9606.EGFR",
            ],
            "combined_score": [900, 950, 650],
            "experimental": [800, 850, 300],
        }
    )

    monkeypatch.setattr(
        pipeline,
        "read_protein_list",
        lambda file_path: protein_ids,
    )

    monkeypatch.setattr(
        pipeline,
        "retrieve_ppi_network",
        lambda **kwargs: (
            mapping,
            raw_interactions,
            ["BRCA1"],
        ),
    )

    result = pipeline.run_data_pipeline(
        protein_file="dummy.csv",
        confidence_threshold=700,
    )

    assert result["protein_ids"] == protein_ids
    assert len(result["mapping"]) == 3
    assert result["unmapped"] == ["BRCA1"]

    assert len(result["raw_interactions"]) == 3
    assert len(result["cleaned_interactions"]) == 2
    assert len(result["evidence_table"]) == 3
    assert len(result["filtered_interactions"]) == 1

    assert (
        result["filtered_interactions"].iloc[0]["combined_score"]
        == 950
    )

    assert result["reports"]["mapping"]["mapped_proteins"] == 3
    assert result["reports"]["preprocessing"]["output_rows"] == 2
    assert result["reports"]["filtering"]["retained_rows"] == 1


def test_run_data_pipeline_no_mapped_proteins(monkeypatch):
    """Test pipeline behavior when no proteins are mapped."""

    protein_ids = ["UNKNOWN1", "UNKNOWN2"]

    mapping = pd.DataFrame(
        columns=[
            "input_protein",
            "string_id",
            "taxon_id",
            "preferred_name",
            "annotation",
        ]
    )

    raw_interactions = pd.DataFrame(
        columns=[
            "protein_a",
            "protein_b",
            "string_id_a",
            "string_id_b",
            "combined_score",
            "neighborhood",
            "fusion",
            "phylogenetic_profile",
            "coexpression",
            "experimental",
            "database",
            "textmining",
        ]
    )

    monkeypatch.setattr(
        pipeline,
        "read_protein_list",
        lambda file_path: protein_ids,
    )

    monkeypatch.setattr(
        pipeline,
        "retrieve_ppi_network",
        lambda **kwargs: (
            mapping,
            raw_interactions,
            protein_ids,
        ),
    )

    result = pipeline.run_data_pipeline(
        protein_file="dummy.csv",
    )

    assert result["protein_ids"] == protein_ids
    assert result["mapping"].empty
    assert result["unmapped"] == protein_ids
    assert result["raw_interactions"].empty
    assert result["cleaned_interactions"].empty
    assert result["evidence_table"].empty
    assert result["filtered_interactions"].empty

    assert result["reports"]["mapping"]["mapped_proteins"] == 0
    assert result["reports"]["filtering"]["retained_rows"] == 0


def test_run_data_pipeline_no_interactions(monkeypatch):
    """Test pipeline behavior when mapped proteins have no interactions."""

    protein_ids = ["TP53", "MDM2"]

    mapping = pd.DataFrame(
        {
            "input_protein": ["TP53", "MDM2"],
            "string_id": ["9606.TP53", "9606.MDM2"],
            "taxon_id": ["9606", "9606"],
        }
    )

    raw_interactions = pd.DataFrame(
        columns=[
            "protein_a",
            "protein_b",
            "string_id_a",
            "string_id_b",
            "combined_score",
            "neighborhood",
            "fusion",
            "phylogenetic_profile",
            "coexpression",
            "experimental",
            "database",
            "textmining",
        ]
    )

    monkeypatch.setattr(
        pipeline,
        "read_protein_list",
        lambda file_path: protein_ids,
    )

    monkeypatch.setattr(
        pipeline,
        "retrieve_ppi_network",
        lambda **kwargs: (
            mapping,
            raw_interactions,
            [],
        ),
    )

    result = pipeline.run_data_pipeline(
        protein_file="dummy.csv",
    )

    assert len(result["protein_ids"]) == 2
    assert len(result["mapping"]) == 2
    assert result["unmapped"] == []

    assert result["raw_interactions"].empty
    assert result["cleaned_interactions"].empty
    assert result["evidence_table"].empty
    assert result["filtered_interactions"].empty

    assert result["reports"]["mapping"]["mapped_proteins"] == 2
    assert result["reports"]["preprocessing"]["output_rows"] == 0
    assert result["reports"]["filtering"]["retained_rows"] == 0
