
import pandas as pd

from ppi_analysis.network import build_ppi_graph
from ppi_analysis.mapping import map_network_proteins


class MockResponse:
    """Simulate a successful MyGene.info API response."""

    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


def test_network_construction_and_protein_mapping(monkeypatch):
    """Test graph construction followed by gene identifier mapping."""

    # Arrange: create the seed-to-STRING mapping.
    seed_mapping = pd.DataFrame(
        {
            "input_protein": ["TP53", "EGFR", "UNKNOWN"],
            "string_id": [
                "9606.ENSP00000269305",
                "9606.ENSP00000275493",
                "9606.ENSP00000999999",
            ],
            "preferred_name": ["TP53", "EGFR", "UNKNOWN"],
        }
    )

    # Arrange: create interactions, including an additional interactor.
    interactions = pd.DataFrame(
        {
            "protein_a": ["TP53", "EGFR"],
            "protein_b": ["EGFR", "MDM2"],
            "string_id_a": [
                "9606.ENSP00000269305",
                "9606.ENSP00000275493",
            ],
            "string_id_b": [
                "9606.ENSP00000275493",
                "9606.ENSP00000987654",
            ],
            "preferred_name_a": ["TP53", "EGFR"],
            "preferred_name_b": ["EGFR", "MDM2"],
            "combined_score": [950, 900],
        }
    )

    graph = build_ppi_graph(
        protein_ids=["TP53", "EGFR", "UNKNOWN"],
        mapping=seed_mapping,
        filtered_interactions=interactions,
    )

    # Arrange: simulate MyGene.info results.
    mygene_results = [
        {
            "query": ["TP53", "9606"],
            "symbol": "TP53",
            "taxid": 9606,
            "name": "tumor protein p53",
            "entrezgene": 7157,
            "ensembl": {"gene": "ENSG00000141510"},
            "_id": "7157",
        },
        {
            "query": ["EGFR", "9606"],
            "symbol": "EGFR",
            "taxid": 9606,
            "name": "epidermal growth factor receptor",
            "entrezgene": 1956,
            "ensembl": {"gene": "ENSG00000146648"},
            "_id": "1956",
        },
        {
            "query": ["MDM2", "9606"],
            "symbol": "MDM2",
            "taxid": 9606,
            "name": "MDM2 proto-oncogene",
            "entrezgene": 4193,
            "ensembl": {"gene": "ENSG00000135679"},
            "_id": "4193",
        },
        {
            "query": ["MDM2", "9606"],
            "symbol": "MDM2",
            "taxid": 9606,
            "name": "MDM2 alternative record",
            "entrezgene": 9999,
            "ensembl": {"gene": "ENSG00000999999"},
            "_id": "9999",
        },
    ]

    def mock_post(*args, **kwargs):
        return MockResponse(mygene_results)

    monkeypatch.setattr(
        "ppi_analysis.mapping.requests.post",
        mock_post,
    )

    # Act: map all proteins in the constructed network.
    mapping = map_network_proteins(graph)

    # Assert: every graph node has exactly one mapping row.
    assert len(mapping) == graph.number_of_nodes()
    assert set(mapping["protein_id"]) == set(graph.nodes)

    # Assert: mapping statuses.
    status_by_protein = mapping.set_index("protein_id")[
        "mapping_status"
    ]

    assert status_by_protein["TP53"] == "mapped"
    assert status_by_protein["EGFR"] == "mapped"
    assert status_by_protein["UNKNOWN"] == "unmapped"
    assert status_by_protein["MDM2"] == "ambiguous"

    # Assert: STRING identifiers and preferred names are preserved.
    mapping_by_protein = mapping.set_index("protein_id")

    tp53 = mapping_by_protein.loc["TP53"]
    mdm2 = mapping_by_protein.loc["MDM2"]

    assert tp53["string_id"] == "9606.ENSP00000269305"
    assert tp53["preferred_name"] == "TP53"

    assert mdm2["string_id"] == "9606.ENSP00000987654"
    assert mdm2["preferred_name"] == "MDM2"

    # Assert: gene identifiers are retained.
    assert tp53["ensembl_gene_id"] == "ENSG00000141510"
    assert tp53["entrez_gene_id"] == "7157"

    assert "ENSG00000135679" in mdm2["ensembl_gene_id"]
    assert "ENSG00000999999" in mdm2["ensembl_gene_id"]
    assert "4193" in mdm2["entrez_gene_id"]
    assert "9999" in mdm2["entrez_gene_id"]
