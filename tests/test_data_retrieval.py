
import pytest
import pandas as pd
import requests

from ppi_analysis.data_retrieval import (
    map_proteins_to_string,
    fetch_string_network,
    retrieve_ppi_network,
    STRING_NETWORK_COLUMNS,
)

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


def create_mapping():
    return pd.DataFrame(
        {
            "input_protein": ["TP53", "MDM2"],
            "string_id": [
                "9606.ENSP00000269305",
                "9606.ENSP00000258149",
            ],
            "taxon_id": ["9606", "9606"],
        }
    )


def create_network_response():
    return (
        "stringId_A\tstringId_B\tpreferredName_A\t"
        "preferredName_B\tncbiTaxonId\tscore\t"
        "nscore\tfscore\tpscore\tascore\tescore\t"
        "dscore\ttscore\n"
        "9606.ENSP00000269305\t9606.ENSP00000258149\t"
        "TP53\tMDM2\t9606\t0.950\t"
        "0.100\t0\t0\t0.200\t0.900\t0.800\t0.700\n"
    )


def test_fetch_string_network_success(monkeypatch):
    def mock_post(*args, **kwargs):
        return MockResponse(create_network_response())

    monkeypatch.setattr(requests, "post", mock_post)

    network = fetch_string_network(create_mapping())

    assert len(network) == 1
    assert network.loc[0, "protein_a"] == "TP53"
    assert network.loc[0, "protein_b"] == "MDM2"
    assert network.loc[0, "combined_score"] == 950
    assert network.loc[0, "string_id_a"] == "9606.ENSP00000269305"
    assert network.loc[0, "experimental"] == 900
    assert network.loc[0, "phylogenetic_profile"] == 0


def test_fetch_string_network_additional_protein(monkeypatch):
    response_text = (
        "stringId_A\tstringId_B\tpreferredName_A\t"
        "preferredName_B\tncbiTaxonId\tscore\n"
        "9606.ENSP00000269305\t9606.ENSP00000999999\t"
        "TP53\tNEWPROTEIN\t9606\t0.850\n"
    )

    def mock_post(*args, **kwargs):
        return MockResponse(response_text)

    monkeypatch.setattr(requests, "post", mock_post)

    network = fetch_string_network(
        create_mapping(),
        add_nodes=5,
    )

    assert network.loc[0, "protein_a"] == "TP53"
    assert network.loc[0, "protein_b"] == "NEWPROTEIN"
    assert network.loc[0, "string_id_b"] == "9606.ENSP00000999999"
    assert network.loc[0, "combined_score"] == 850

def test_fetch_string_network_physical_type(monkeypatch):
    captured = {}

    def mock_post(*args, **kwargs):
        captured.update(kwargs["data"])
        return MockResponse(create_network_response())

    monkeypatch.setattr(requests, "post", mock_post)

    fetch_string_network(
        create_mapping(),
        network_type="physical",
    )

    assert captured["network_type"] == "physical"
    assert captured["required_score"] == 0
    assert captured["add_nodes"] == 0


def test_fetch_string_network_no_interactions(monkeypatch):
    def mock_post(*args, **kwargs):
        return MockResponse(status_code=404)

    monkeypatch.setattr(requests, "post", mock_post)

    network = fetch_string_network(create_mapping())

    assert network.empty
    assert "combined_score" in network.columns


def test_fetch_string_network_connection_error(monkeypatch):
    def mock_post(*args, **kwargs):
        raise requests.exceptions.ConnectionError(
            "Connection failed"
        )

    monkeypatch.setattr(requests, "post", mock_post)

    with pytest.raises(RuntimeError):
        fetch_string_network(create_mapping())


def test_fetch_string_network_empty_mapping():
    mapping = pd.DataFrame(
        columns=["input_protein", "string_id", "taxon_id"]
    )

    with pytest.raises(ValueError):
        fetch_string_network(mapping)


def test_fetch_string_network_missing_mapping_column():
    mapping = pd.DataFrame(
        {"input_protein": ["TP53"], "string_id": ["9606.TEST"]}
    )

    with pytest.raises(ValueError):
        fetch_string_network(mapping)


def test_fetch_string_network_wrong_species():
    mapping = create_mapping()
    mapping["taxon_id"] = "10090"

    with pytest.raises(ValueError):
        fetch_string_network(mapping, species=9606)


def test_fetch_string_network_invalid_network_type():
    with pytest.raises(ValueError):
        fetch_string_network(
            create_mapping(),
            network_type="regulatory",
        )


def test_fetch_string_network_invalid_add_nodes():
    with pytest.raises(ValueError):
        fetch_string_network(
            create_mapping(),
            add_nodes=-1,
        )


def test_fetch_string_network_invalid_api_response(monkeypatch):
    def mock_post(*args, **kwargs):
        return MockResponse(
            "unexpected_column\tanother_column\n"
        )

    monkeypatch.setattr(requests, "post", mock_post)

    with pytest.raises(RuntimeError):
        fetch_string_network(create_mapping())


def test_fetch_string_network_unexpected_taxon(monkeypatch):
    response_text = (
        "stringId_A\tstringId_B\tpreferredName_A\t"
        "preferredName_B\tncbiTaxonId\tscore\n"
        "10090.A\t10090.B\tTP53\tMDM2\t10090\t900\n"
    )

    def mock_post(*args, **kwargs):
        return MockResponse(response_text)

    monkeypatch.setattr(requests, "post", mock_post)

    with pytest.raises(RuntimeError):
        fetch_string_network(create_mapping())



def test_retrieve_ppi_network_success(monkeypatch):
    mapping = create_mapping()
    unmapped = ["UNKNOWN"]

    expected_network = pd.DataFrame(
        {
            "protein_a": ["TP53"],
            "protein_b": ["MDM2"],
            "combined_score": [950],
        }
    )

    def mock_map_proteins(
        protein_ids,
        species,
        timeout,
    ):
        assert protein_ids == ["TP53", "MDM2", "UNKNOWN"]
        assert species == 9606
        assert timeout == 30
        return mapping, unmapped

    def mock_fetch_network(
        mapping,
        species,
        network_type,
        add_nodes,
        timeout,
    ):
        assert species == 9606
        assert network_type == "physical"
        assert add_nodes == 5
        assert timeout == 30
        return expected_network

    monkeypatch.setattr(
        "ppi_analysis.data_retrieval.map_proteins_to_string",
        mock_map_proteins,
    )

    monkeypatch.setattr(
        "ppi_analysis.data_retrieval.fetch_string_network",
        mock_fetch_network,
    )

    result_mapping, network, result_unmapped = (
        retrieve_ppi_network(
            protein_ids=["TP53", "MDM2", "UNKNOWN"],
            network_type="physical",
            add_nodes=5,
        )
    )

    assert result_mapping.equals(mapping)
    assert network.equals(expected_network)
    assert result_unmapped == unmapped


def test_retrieve_ppi_network_no_mapped_proteins(monkeypatch):
    empty_mapping = pd.DataFrame(
        columns=[
            "input_protein",
            "string_id",
            "preferred_name",
            "taxon_id",
            "annotation",
        ]
    )

    unmapped = ["UNKNOWN1", "UNKNOWN2"]

    def mock_map_proteins(
        protein_ids,
        species,
        timeout,
    ):
        return empty_mapping, unmapped

    def mock_fetch_network(*args, **kwargs):
        raise AssertionError(
            "Network retrieval should not be called."
        )

    monkeypatch.setattr(
        "ppi_analysis.data_retrieval.map_proteins_to_string",
        mock_map_proteins,
    )

    monkeypatch.setattr(
        "ppi_analysis.data_retrieval.fetch_string_network",
        mock_fetch_network,
    )

    mapping, network, result_unmapped = retrieve_ppi_network(
        protein_ids=["UNKNOWN1", "UNKNOWN2"]
    )

    assert mapping.empty
    assert network.empty
    assert list(network.columns) == STRING_NETWORK_COLUMNS
    assert result_unmapped == unmapped   

def test_map_proteins_rejects_mismatched_names(monkeypatch):
    response_text = (
        "queryItem\tstringId\tpreferredName\t"
        "ncbiTaxonId\tannotation\n"
        "TP53\t9606.ENSP00000269305\tTP53\t9606\tProtein\n"
        "UNKNOWN_GENE\t9606.ENSP00000357113\tIFI16\t9606\tProtein\n"
    )

    def mock_post(*args, **kwargs):
        return MockResponse(response_text)

    monkeypatch.setattr(requests, "post", mock_post)

    mapping, unmapped = map_proteins_to_string(
        ["TP53", "UNKNOWN_GENE"]
    )

    assert mapping["input_protein"].tolist() == ["TP53"]
    assert unmapped == ["UNKNOWN_GENE"]
    assert "IFI16" not in mapping["preferred_name"].tolist()