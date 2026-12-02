
import pytest
import pandas as pd

from ppi_analysis.preprocessing import (
    read_protein_list,
    preprocess_interactions,
    filter_interactions,
)

def test_read_valid_csv(tmp_path):
    """Test reading a valid CSV protein list."""
    file_path = tmp_path / "proteins.csv"
    file_path.write_text(
        "protein_id\nTP53\nMDM2\nEGFR\n",
        encoding="utf-8",
    )

    result = read_protein_list(file_path)

    assert result == ["TP53", "MDM2", "EGFR"]


def test_read_valid_tsv(tmp_path):
    """Test reading a valid TSV protein list."""
    file_path = tmp_path / "proteins.tsv"
    file_path.write_text(
        "protein_id\nTP53\nMDM2\n",
        encoding="utf-8",
    )

    result = read_protein_list(file_path)

    assert result == ["TP53", "MDM2"]


def test_remove_whitespace_and_duplicates(tmp_path):
    """Test whitespace removal and duplicate handling."""
    file_path = tmp_path / "proteins.csv"
    file_path.write_text(
        "protein_id\nTP53\n MDM2 \nTP53\nEGFR \n",
        encoding="utf-8",
    )

    result = read_protein_list(file_path)

    assert result == ["TP53", "MDM2", "EGFR"]


def test_missing_file():
    """Test that a missing file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        read_protein_list("nonexistent.csv")


def test_unsupported_file_format(tmp_path):
    """Test that unsupported file extensions raise ValueError."""
    file_path = tmp_path / "proteins.txt"
    file_path.write_text("protein_id\nTP53\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file format"):
        read_protein_list(file_path)


def test_missing_required_column(tmp_path):
    """Test that a missing protein_id column raises ValueError."""
    file_path = tmp_path / "proteins.csv"
    file_path.write_text(
        "gene\nTP53\nMDM2\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="protein_id"):
        read_protein_list(file_path)


def test_no_valid_identifiers(tmp_path):
    """Test that an input with no valid identifiers raises ValueError."""
    file_path = tmp_path / "proteins.csv"
    file_path.write_text(
        "protein_id\n\n   \n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="No valid protein identifiers"):
        read_protein_list(file_path)


def test_case_is_preserved(tmp_path):
    """Test that protein identifiers are not automatically uppercased."""
    file_path = tmp_path / "proteins.csv"
    file_path.write_text(
        "protein_id\nTp53\nMDM2\n",
        encoding="utf-8",
    )

    result = read_protein_list(file_path)

    assert result == ["Tp53", "MDM2"]




def create_interaction_data():
    """Create a small example PPI interaction DataFrame."""
    return pd.DataFrame(
        {
            "protein_a": ["TP53", "MDM2", "TP53"],
            "protein_b": ["MDM2", "TP53", "ATM"],
            "string_id_a": [
                "9606.TP53",
                "9606.MDM2",
                "9606.TP53",
            ],
            "string_id_b": [
                "9606.MDM2",
                "9606.TP53",
                "9606.ATM",
            ],
            "combined_score": [900, 950, 850],
            "experimental": [700, 800, 600],
        }
    )


def test_preprocess_interactions_basic():
    """Test basic preprocessing and duplicate aggregation."""
    raw_data = create_interaction_data()

    cleaned, evidence, report = preprocess_interactions(raw_data)
    assert isinstance(evidence, pd.DataFrame)
    assert len(evidence) == len(raw_data)
    assert len(cleaned) == 2
    assert report["input_rows"] == 3
    assert report["output_rows"] == 2
    assert report["duplicate_rows_removed"] == 1

    assert (
        cleaned.loc[
            (cleaned["protein_a"] == "MDM2")
            & (cleaned["protein_b"] == "TP53"),
            "combined_score",
        ].iloc[0]
        == 950
    )


def test_undirected_pair_standardization():
    """Test that reciprocal interactions become the same pair."""
    raw_data = create_interaction_data()

    cleaned, evidence, _ = preprocess_interactions(raw_data)
    assert len(evidence) == len(raw_data)
    assert (
        (cleaned["protein_a"] == "MDM2")
        & (cleaned["protein_b"] == "TP53")
    ).any()


def test_duplicate_count_and_evidence_scores():
    """Test maximum score and duplicate count aggregation."""
    raw_data = create_interaction_data()

    cleaned, evidence, _ = preprocess_interactions(raw_data)

    interaction = cleaned.loc[
        (cleaned["protein_a"] == "MDM2")
        & (cleaned["protein_b"] == "TP53")
    ].iloc[0]
    assert len(evidence) == len(raw_data)
    assert interaction["combined_score"] == 950
    assert interaction["experimental"] == 800
    assert interaction["duplicate_count"] == 2


def test_invalid_identifiers_are_removed():
    """Test removal of interactions with missing identifiers."""
    raw_data = create_interaction_data()
    raw_data.loc[0, "protein_a"] = ""

    cleaned, evidence, report = preprocess_interactions(raw_data)

    assert len(cleaned) == len(raw_data) - 1
    assert len(evidence) == len(raw_data) - 1
    assert report["invalid_identifiers"] == 1
    assert report["evidence_rows_preserved"] == len(raw_data) - 1

def test_invalid_scores_are_removed():
    """Test removal of invalid combined scores."""
    raw_data = create_interaction_data()
    raw_data.loc[0, "combined_score"] = 1200

    cleaned, evidence, report = preprocess_interactions(raw_data)
    assert len(evidence) == report["evidence_rows_preserved"]
    assert report["evidence_rows_preserved"] == len(raw_data) - 1
    assert report["invalid_scores"] == 1
    assert len(cleaned) == 2


def test_self_interactions_are_removed():
    """Test removal of self-interactions."""
    raw_data = create_interaction_data()

    self_interaction = pd.DataFrame(
        {
            "protein_a": ["EGFR"],
            "protein_b": ["EGFR"],
            "string_id_a": ["9606.EGFR"],
            "string_id_b": ["9606.EGFR"],
            "combined_score": [900],
        }
    )

    raw_data = pd.concat(
        [raw_data, self_interaction],
        ignore_index=True,
    )

    cleaned, evidence, report = preprocess_interactions(raw_data)
    assert len(evidence) == len(raw_data) - 1
    assert report["self_interactions"] == 1
    assert report["self_interactions"] == 1
    assert not (cleaned["protein_a"] == cleaned["protein_b"]).any()


def test_inconsistent_string_mapping_raises_error():
    """Test that conflicting STRING IDs for one symbol raise an error."""
    raw_data = create_interaction_data()

    raw_data.loc[2, "string_id_a"] = "9606.DIFFERENT"

    with pytest.raises(ValueError, match="Inconsistent STRING IDs"):
        preprocess_interactions(raw_data)


def test_original_dataframe_is_not_modified():
    """Test that preprocessing preserves the original DataFrame."""
    raw_data = create_interaction_data()
    original_data = raw_data.copy(deep=True)

    preprocess_interactions(raw_data)

    pd.testing.assert_frame_equal(raw_data, original_data)


def test_missing_required_column_raises_error():
    """Test that missing required columns raise ValueError."""
    raw_data = create_interaction_data().drop(columns=["string_id_a"])

    with pytest.raises(ValueError, match="Missing required columns"):
        preprocess_interactions(raw_data)


def test_no_valid_interactions_raises_error():
    """Test that an input containing only self-interactions is rejected."""
    raw_data = pd.DataFrame(
        {
            "protein_a": ["TP53"],
            "protein_b": ["TP53"],
            "string_id_a": ["9606.TP53"],
            "string_id_b": ["9606.TP53"],
            "combined_score": [900],
        }
    )

    with pytest.raises(ValueError, match="No valid interactions remain"):
        preprocess_interactions(raw_data)




def test_filter_interactions_default_threshold():
    data = create_interaction_data()
    data.loc[1, "combined_score"] = 650

    filtered, report = filter_interactions(data)

    assert len(filtered) == 2
    assert report["input_rows"] == 3
    assert report["retained_rows"] == 2
    assert report["removed_rows"] == 1
    assert report["threshold"] == 700


def test_filter_interactions_inclusive_threshold():
    data = pd.DataFrame(
        {"combined_score": [699, 700, 701]}
    )

    filtered, _ = filter_interactions(data, threshold=700)

    assert filtered["combined_score"].tolist() == [700, 701]


def test_filter_interactions_custom_threshold():
    data = pd.DataFrame(
        {"combined_score": [400, 600, 800]}
    )

    filtered, report = filter_interactions(data, threshold=500)

    assert filtered["combined_score"].tolist() == [600, 800]
    assert report["threshold"] == 500


def test_filter_interactions_no_rows_retained():
    data = pd.DataFrame(
        {"combined_score": [100, 200, 300]}
    )

    filtered, report = filter_interactions(data, threshold=700)

    assert filtered.empty
    assert report["retained_rows"] == 0
    assert report["removed_rows"] == 3


def test_filter_interactions_does_not_modify_original():
    data = pd.DataFrame(
        {"combined_score": [500, 800]}
    )
    original = data.copy(deep=True)

    filter_interactions(data, threshold=700)

    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("threshold", [-1, 1001, float("inf"), float("nan")])
def test_filter_interactions_invalid_threshold(threshold):
    data = pd.DataFrame(
        {"combined_score": [500, 800]}
    )

    with pytest.raises(ValueError):
        filter_interactions(data, threshold=threshold)


def test_filter_interactions_non_numeric_threshold():
    data = pd.DataFrame(
        {"combined_score": [500, 800]}
    )

    with pytest.raises(TypeError):
        filter_interactions(data, threshold="700")


def test_filter_interactions_invalid_scores():
    data = pd.DataFrame(
        {"combined_score": [500, "invalid", 800]}
    )

    with pytest.raises(ValueError):
        filter_interactions(data)


def test_filter_interactions_missing_score_column():
    data = pd.DataFrame(
        {"protein_a": ["TP53"], "protein_b": ["MDM2"]}
    )

    with pytest.raises(ValueError):
        filter_interactions(data)


def test_filter_interactions_empty_dataframe():
    data = pd.DataFrame(
        {"combined_score": pd.Series(dtype=float)}
    )

    filtered, report = filter_interactions(data)

    assert filtered.empty
    assert report["input_rows"] == 0
    assert report["retained_rows"] == 0
    assert report["removed_rows"] == 0



def test_duplicate_interactions_preserve_all_metadata():
    """Test that duplicate interactions retain all original metadata."""

    raw_data = pd.DataFrame(
        {
            "protein_a": ["TP53", "MDM2"],
            "protein_b": ["MDM2", "TP53"],
            "string_id_a": [
                "9606.ENSP00000269305",
                "9606.ENSP00000258149",
            ],
            "string_id_b": [
                "9606.ENSP00000258149",
                "9606.ENSP00000269305",
            ],
            "combined_score": [900, 950],
            "source": ["experimental", "database"],
            "evidence_id": ["evidence_1", "evidence_2"],
        }
    )

    cleaned, evidence, report = preprocess_interactions(raw_data)

    # The graph table must contain only one undirected interaction.
    assert len(cleaned) == 1
    assert cleaned.loc[0, "duplicate_count"] == 2
    assert cleaned.loc[0, "combined_score"] == 950

    # The evidence table must preserve both original records.
    assert len(evidence) == 2
    assert set(evidence["source"]) == {"experimental", "database"}
    assert set(evidence["evidence_id"]) == {
        "evidence_1",
        "evidence_2",
    }

    assert report["evidence_rows_preserved"] == 2
    assert report["duplicate_rows_removed"] == 1


def test_empty_interaction_dataframe():
    """Test that an empty interaction table is handled correctly."""

    raw_data = pd.DataFrame(
        columns=[
            "protein_a",
            "protein_b",
            "string_id_a",
            "string_id_b",
            "combined_score",
            "experimental",
        ]
    )

    cleaned, evidence, report = preprocess_interactions(raw_data)

    assert cleaned.empty
    assert evidence.empty

    assert "duplicate_count" in cleaned.columns
    assert "experimental" in cleaned.columns

    assert report["input_rows"] == 0
    assert report["evidence_rows_preserved"] == 0
    assert report["output_rows"] == 0
    assert report["duplicate_rows_removed"] == 0