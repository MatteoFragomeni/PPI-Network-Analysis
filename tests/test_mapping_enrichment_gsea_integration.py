
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import pandas as pd

import ppi_analysis.enrichment as enrichment_module
import ppi_analysis.gsea as gsea_module

from ppi_analysis.mapping import map_network_proteins
from ppi_analysis.enrichment import prepare_enrichment_inputs
from ppi_analysis.gsea import prepare_gsea_rankings, run_gsea


class MockResponse:
    """Simulate a successful MyGene.info API response."""

    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


def test_mapping_enrichment_and_gsea_integration(monkeypatch, tmp_path):
    """Test mapping output as input for ORA and pre-ranked GSEA."""

    # ---------------------------------------------------------
    # 1. Create a synthetic network.
    # ---------------------------------------------------------

    graph = nx.Graph()

    proteins = [
        "TP53",
        "EGFR",
        "BRCA1",
        "MYC",
        "UNKNOWN",
        "AMBIG",
    ]

    for index, protein in enumerate(proteins):
        graph.add_node(
            protein,
            gene_symbol=protein,
            string_id=f"9606.ENSP{index:011d}",
            preferred_name=protein,
        )

    # ---------------------------------------------------------
    # 2. Mock MyGene.info and perform protein mapping.
    # ---------------------------------------------------------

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
            "query": ["BRCA1", "9606"],
            "symbol": "BRCA1",
            "taxid": 9606,
            "name": "BRCA1 DNA repair associated",
            "entrezgene": 672,
            "ensembl": {"gene": "ENSG00000012048"},
            "_id": "672",
        },
        {
            "query": ["MYC", "9606"],
            "symbol": "MYC",
            "taxid": 9606,
            "name": "MYC proto-oncogene",
            "entrezgene": 4609,
            "ensembl": {"gene": "ENSG00000136997"},
            "_id": "4609",
        },
        {
            "query": ["AMBIG", "9606"],
            "symbol": "AMBIG",
            "taxid": 9606,
            "name": "ambiguous candidate one",
            "entrezgene": 1001,
            "ensembl": {"gene": "ENSG00000900001"},
            "_id": "1001",
        },
        {
            "query": ["AMBIG", "9606"],
            "symbol": "AMBIG",
            "taxid": 9606,
            "name": "ambiguous candidate two",
            "entrezgene": 1002,
            "ensembl": {"gene": "ENSG00000900002"},
            "_id": "1002",
        },
    ]

    def mock_mygene_post(*args, **kwargs):
        return MockResponse(mygene_results)

    monkeypatch.setattr(
        "ppi_analysis.mapping.requests.post",
        mock_mygene_post,
    )

    mapping = map_network_proteins(graph)

    # Every network protein must have one mapping row.
    assert len(mapping) == len(proteins)
    assert set(mapping["protein_id"]) == set(proteins)

    mapping_status = mapping.set_index("protein_id")["mapping_status"]

    assert mapping_status["TP53"] == "mapped"
    assert mapping_status["EGFR"] == "mapped"
    assert mapping_status["BRCA1"] == "mapped"
    assert mapping_status["MYC"] == "mapped"
    assert mapping_status["UNKNOWN"] == "unmapped"
    assert mapping_status["AMBIG"] == "ambiguous"

    # ---------------------------------------------------------
    # 3. Prepare synthetic node metrics and hub selections.
    # ---------------------------------------------------------

    metrics = pd.DataFrame(
        {
            "protein": proteins,
            "degree": [5, 4, 3, 2, 1, 6],
            "betweenness_centrality": [
                0.40,
                0.30,
                0.50,
                0.20,
                0.10,
                0.60,
            ],
        }
    )

    hubs = {
        "degree_hubs": pd.DataFrame(
            {"protein": ["AMBIG", "TP53", "EGFR"]}
        ),
        "betweenness_hubs": pd.DataFrame(
            {"protein": ["BRCA1", "MYC", "UNKNOWN"]}
        ),
    }

    # ---------------------------------------------------------
    # 4. Prepare ORA input lists.
    # ---------------------------------------------------------

    ora_inputs = prepare_enrichment_inputs(mapping, hubs)

    expected_background = {
        "ENSG00000141510",
        "ENSG00000146648",
        "ENSG00000012048",
        "ENSG00000136997",
    }

    assert set(ora_inputs["background_genes"]) == expected_background

    assert set(ora_inputs["degree_genes"]) == {
        "ENSG00000141510",
        "ENSG00000146648",
    }

    assert set(ora_inputs["betweenness_genes"]) == {
        "ENSG00000012048",
        "ENSG00000136997",
    }

    assert "ambiguous" in ora_inputs["statistics"]["degree_hubs"]
    assert "unmapped" in ora_inputs["statistics"]["betweenness_hubs"]

    # ---------------------------------------------------------
    # 5. Mock g:Profiler and run the two ORA analyses.
    # ---------------------------------------------------------

    gprofiler_calls = []

    def mock_gprofiler_post(*args, **kwargs):
        parameters = kwargs["json"]
        gprofiler_calls.append(parameters)

        query_genes = parameters["query"]
        background_genes = parameters["background"]

        intersections = [
            ["IEA"] if index == 0 else []
            for index in range(len(query_genes))
        ]

        return MockResponse(
            {
                "meta": {
                    "genes_metadata": {
                        "query": {
                            "query_1": {
                                "ensgs": query_genes,
                            }
                        }
                    }
                },
                "result": [
                    {
                        "source": "GO:BP",
                        "native": "GO:0000001",
                        "name": "synthetic biological process",
                        "p_value": 0.01,
                        "significant": True,
                        "term_size": 3,
                        "query_size": len(query_genes),
                        "intersection_size": 1,
                        "effective_domain_size": len(background_genes),
                        "intersections": intersections,
                    }
                ],
            }
        )

    monkeypatch.setattr(
        "ppi_analysis.enrichment.requests.post",
        mock_gprofiler_post,
    )

    degree_ora = enrichment_module.run_gprofiler_enrichment(
        query_genes=ora_inputs["degree_genes"],
        background_genes=ora_inputs["background_genes"],
        sources=["GO:BP"],
    )

    betweenness_ora = enrichment_module.run_gprofiler_enrichment(
        query_genes=ora_inputs["betweenness_genes"],
        background_genes=ora_inputs["background_genes"],
        sources=["GO:BP"],
    )

    assert len(gprofiler_calls) == 2

    # Both ORA analyses must use exactly the same background.
    assert (
        gprofiler_calls[0]["background"]
        == gprofiler_calls[1]["background"]
    )

    assert len(degree_ora) == 1
    assert len(betweenness_ora) == 1

    assert degree_ora.iloc[0]["significant"]
    assert betweenness_ora.iloc[0]["significant"]

    assert degree_ora.iloc[0]["intersections"] == [
        ora_inputs["degree_genes"][0]
    ]

    # ---------------------------------------------------------
    # 6. Prepare GSEA rankings.
    # ---------------------------------------------------------

    gsea_inputs = prepare_gsea_rankings(metrics, mapping)

    degree_ranking = gsea_inputs["degree"]
    betweenness_ranking = gsea_inputs["betweenness"]

    expected_gsea_genes = {"TP53", "EGFR", "BRCA1", "MYC"}

    assert set(degree_ranking["gene_symbol"]) == expected_gsea_genes
    assert set(betweenness_ranking["gene_symbol"]) == expected_gsea_genes

    assert "UNKNOWN" not in set(degree_ranking["gene_symbol"])
    assert "AMBIG" not in set(degree_ranking["gene_symbol"])

    assert gsea_inputs["statistics"]["ambiguous_proteins"] == 1
    assert gsea_inputs["statistics"]["unmapped_proteins"] == 1

    # ---------------------------------------------------------
    # 7. Create temporary GMT files.
    # ---------------------------------------------------------

    gene_set_files = {}

    for collection in ("go_bp", "go_mf", "go_cc", "pathways"):
        gmt_path = tmp_path / f"{collection}.gmt"

        gmt_path.write_text(
            f"TERM_{collection}\tSynthetic gene set\t"
            "TP53\tEGFR\tBRCA1\tMYC\n",
            encoding="utf-8",
        )

        gene_set_files[collection] = gmt_path

    # ---------------------------------------------------------
    # 8. Mock GSEApy and run all eight GSEA analyses.
    # ---------------------------------------------------------

    gsea_calls = []

    def mock_prerank(**kwargs):
        gsea_calls.append(kwargs)

        gmt_path = Path(kwargs["gene_sets"])
        term = gmt_path.read_text(encoding="utf-8").split("\t")[0]

        return SimpleNamespace(
            res2d=pd.DataFrame(
                [
                    {
                        "Term": term,
                        "ES": 0.75,
                        "NES": 1.50,
                        "NOM p-val": 0.01,
                        "FDR q-val": 0.02,
                        "Lead_genes": "TP53;EGFR",
                    }
                ]
            )
        )

    monkeypatch.setattr(
        gsea_module.gp,
        "prerank",
        mock_prerank,
    )

    # run_gsea expects exactly two keys, without statistics.
    rankings_for_execution = {
        "degree": degree_ranking,
        "betweenness": betweenness_ranking,
    }

    gsea_results = run_gsea(
        rankings=rankings_for_execution,
        gene_set_files=gene_set_files,
        permutation_num=10,
        min_size=2,
        max_size=500,
        seed=42,
        threads=1,
    )

    # Two rankings x four collections = eight analyses.
    assert len(gsea_calls) == 8
    assert len(gsea_results) == 8

    for analysis_id, result in gsea_results.items():
        assert len(result) == 1
        assert result.iloc[0]["analysis_id"] == analysis_id
        assert result.iloc[0]["nes"] == 1.50
        assert result.iloc[0]["fdr_q_value"] == 0.02
        assert result.iloc[0]["significant"]
        assert result.iloc[0]["gene_set_size"] == 4
