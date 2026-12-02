
import pytest
import pandas as pd
import requests

from ppi_analysis.data_retrieval import map_proteins_to_string


class MockResponse:
    """Simulated HTTP response for STRING API tests."""

    def __init__(self, text="", status_code=200):
        self.text = text
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(
                f"HTTP error: {self.status_code}"
            )


def test_map_proteins_success(monkeypatch):
    response_text = (
        "queryItem\tstringId\tncbiTaxonId\t"
        "preferredName\tannotation\n"
        "TP53\t9606.ENSP00000269305\t9606\t"
        "TP53\tCellular tumor antigen p53\n"
        "MDM2\t9606.ENSP00000258149\t9606\t"
        "MDM2\tE3 ubiquitin-protein ligase Mdm2\n"
    )

    def mock_post(*args, **kwargs):
        return MockResponse(response_text)

    monkeypatch.setattr(requests, "post", mock_post)

    mapping, unmapped = map_proteins_to_string(
        ["TP53", "MDM2"]
    )

    assert len(mapping) == 2
    assert mapping["input_protein"].tolist() == ["TP53", "MDM2"]
    assert mapping["string_id"].iloc[0] == "9606.ENSP00000269305"
    assert unmapped == []


def test_map_proteins_with_unmapped_identifier(monkeypatch):
    response_text = (
        "queryItem\tstringId\tncbiTaxonId\t"
        "preferredName\tannotation\n"
        "TP53\t9606.ENSP00000269305\t9606\t"
        "TP53\tCellular tumor antigen p53\n"
    )

    def mock_post(*args, **kwargs):
        return MockResponse(response_text)

    monkeypatch.setattr(requests, "post", mock_post)

    mapping, unmapped = map_proteins_to_string(
        ["TP53", "UNKNOWN_PROTEIN"]
    )

    assert len(mapping) == 1
    assert unmapped == ["UNKNOWN_PROTEIN"]


def test_map_proteins_no_matches(monkeypatch):
    def mock_post(*args, **kwargs):
        return MockResponse(status_code=404)

    monkeypatch.setattr(requests, "post", mock_post)

    mapping, unmapped = map_proteins_to_string(
        ["UNKNOWN1", "UNKNOWN2"]
    )

    assert mapping.empty
    assert unmapped == ["UNKNOWN1", "UNKNOWN2"]


def test_map_proteins_removes_duplicates(monkeypatch):
    response_text = (
        "queryItem\tstringId\tncbiTaxonId\t"
        "preferredName\tannotation\n"
        "TP53\t9606.ENSP00000269305\t9606\t"
        "TP53\tCellular tumor antigen p53\n"
    )

    def mock_post(*args, **kwargs):
        return MockResponse(response_text)

    monkeypatch.setattr(requests, "post", mock_post)

    mapping, unmapped = map_proteins_to_string(
        ["TP53", "TP53"]
    )

    assert len(mapping) == 1
    assert unmapped == []


def test_map_proteins_invalid_input():
    with pytest.raises(TypeError):
        map_proteins_to_string("TP53")


def test_map_proteins_empty_input():
    with pytest.raises(ValueError):
        map_proteins_to_string([])


def test_map_proteins_invalid_species():
    with pytest.raises(ValueError):
        map_proteins_to_string(["TP53"], species=0)


def test_map_proteins_network_error(monkeypatch):
    def mock_post(*args, **kwargs):
        raise requests.exceptions.ConnectionError(
            "Connection failed"
        )

    monkeypatch.setattr(requests, "post", mock_post)

    with pytest.raises(RuntimeError):
        map_proteins_to_string(["TP53"])


def test_map_proteins_invalid_api_response(monkeypatch):
    def mock_post(*args, **kwargs):
        return MockResponse("unexpected_column\tanother_column\n")

    monkeypatch.setattr(requests, "post", mock_post)

    with pytest.raises(RuntimeError):
        map_proteins_to_string(["TP53"])


def test_map_proteins_ignores_wrong_taxon(monkeypatch):
    response_text = (
        "queryItem\tstringId\tncbiTaxonId\t"
        "preferredName\tannotation\n"
        "TP53\t10090.ENSMUSP00000012345\t10090\t"
        "Tp53\tTumor protein p53\n"
    )

    def mock_post(*args, **kwargs):
        return MockResponse(response_text)

    monkeypatch.setattr(requests, "post", mock_post)

    mapping, unmapped = map_proteins_to_string(
        ["TP53"], species=9606
    )

    assert mapping.empty
    assert unmapped == ["TP53"]
