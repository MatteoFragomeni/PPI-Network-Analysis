
import pytest

from ppi_analysis.preprocessing import read_protein_list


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
