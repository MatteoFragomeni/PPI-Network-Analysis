
"""Protein-to-gene identifier mapping using MyGene.info."""

import logging

import networkx as nx
import pandas as pd
import requests


logger = logging.getLogger(__name__)

MYGENE_QUERY_URL = "https://mygene.info/v3/query"

MAPPING_COLUMNS = [
    "protein_id",
    "string_id",
    "preferred_name",
    "gene_symbol",
    "gene_name",
    "ensembl_gene_id",
    "entrez_gene_id",
    "mapping_status",
]


def _extract_ensembl_ids(ensembl_data):
    """Extract Ensembl Gene IDs from a MyGene.info response."""
    if not ensembl_data:
        return []

    if isinstance(ensembl_data, dict):
        ensembl_data = [ensembl_data]

    if isinstance(ensembl_data, str):
        return [ensembl_data] if ensembl_data else []

    if not isinstance(ensembl_data, list):
        return []

    identifiers = []

    for entry in ensembl_data:
        if isinstance(entry, dict):
            gene_id = entry.get("gene")
        elif isinstance(entry, str):
            gene_id = entry
        else:
            gene_id = None

        if gene_id:
            identifiers.append(str(gene_id))

    return sorted(set(identifiers))


def _extract_candidate_ids(hits, field):
    """Extract unique identifiers from multiple MyGene.info hits."""
    identifiers = set()

    for hit in hits:
        value = hit.get(field)

        if value is not None:
            identifiers.add(str(value))

    return sorted(identifiers)


def map_network_proteins(
    graph: nx.Graph,
    species: int = 9606,
    timeout: int = 30,
    batch_size: int = 500,
) -> pd.DataFrame:
    """Map all network proteins to gene identifiers using MyGene.info.

    Parameters
    ----------
    graph : networkx.Graph
        PPI network whose nodes contain gene_symbol and string_id
        attributes.
    species : int, default=9606
        NCBI taxonomy identifier of the organism.
    timeout : int, default=30
        Maximum waiting time for each API request, in seconds.
    batch_size : int, default=500
        Number of gene symbols submitted in each API request.

    Returns
    -------
    pandas.DataFrame
        One row per network protein, including mapping status and
        available gene identifiers.

    Raises
    ------
    TypeError
        If input types are invalid.
    ValueError
        If input parameters or graph data are invalid.
    RuntimeError
        If the MyGene.info request fails or returns invalid data.
    """
    if not isinstance(graph, nx.Graph):
        raise TypeError("graph must be a NetworkX Graph.")

    if graph.is_directed():
        raise ValueError("graph must be undirected.")

    if isinstance(species, bool) or not isinstance(species, int):
        raise TypeError("species must be an integer.")

    if species <= 0:
        raise ValueError("species must be a positive integer.")

    if isinstance(timeout, bool) or not isinstance(timeout, int):
        raise TypeError("timeout must be an integer.")

    if timeout <= 0:
        raise ValueError("timeout must be positive.")

    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer.")

    if not 1 <= batch_size <= 5000:
        raise ValueError("batch_size must be between 1 and 5000.")

    # Collect network proteins and their existing annotations.
    proteins = []

    for protein_id, attributes in graph.nodes(data=True):
        gene_symbol = attributes.get("gene_symbol", protein_id)

        if not isinstance(gene_symbol, str) or not gene_symbol.strip():
            raise ValueError(
                f"Invalid gene symbol for network node {protein_id!r}."
            )

        proteins.append(
            {
                "protein_id": str(protein_id),
                "string_id": attributes.get("string_id"),
                "preferred_name": attributes.get(
                    "preferred_name", gene_symbol
                ),
                "gene_symbol": gene_symbol.strip(),
            }
        )

    if not proteins:
        return pd.DataFrame(columns=MAPPING_COLUMNS)

    # Query each distinct gene symbol only once.
    symbols = sorted(
        {protein["gene_symbol"] for protein in proteins}
    )

    hits_by_symbol = {symbol: [] for symbol in symbols}

    # Submit queries in batches.
    for start in range(0, len(symbols), batch_size):
        batch = symbols[start:start + batch_size]

        query_pairs = [
            [symbol, str(species)]
            for symbol in batch
        ]

        parameters = {
            "q": query_pairs,
            "scopes": ["symbol", "taxid"],
            "fields": (
                "symbol,name,taxid,entrezgene,ensembl.gene"
            ),
        }

        try:
            response = requests.post(
                MYGENE_QUERY_URL,
                json=parameters,
                timeout=timeout,
            )
            response.raise_for_status()
            results = response.json()

        except requests.exceptions.RequestException as error:
            raise RuntimeError(
                "Failed to retrieve gene annotations from MyGene.info."
            ) from error

        except ValueError as error:
            raise RuntimeError(
                "MyGene.info returned an invalid JSON response."
            ) from error

        if not isinstance(results, list):
            raise RuntimeError(
                "MyGene.info returned an unexpected response format."
            )

        for hit in results:
            if not isinstance(hit, dict):
                continue

            query = hit.get("query")

            if (
                isinstance(query, list)
                and len(query) == 2
                and str(query[1]) == str(species)
            ):
                query_symbol = str(query[0])
            else:
                continue

            if query_symbol not in hits_by_symbol:
                continue

            # Retain only exact symbol matches for the requested organism.
            returned_symbol = hit.get("symbol")
            returned_taxid = hit.get("taxid")

            if (
                isinstance(returned_symbol, str)
                and returned_symbol.casefold() == query_symbol.casefold()
                and str(returned_taxid) == str(species)
                and not hit.get("notfound", False)
            ):
                hits_by_symbol[query_symbol].append(hit)

    # Build one output row per network protein.
    rows = []

    for protein in proteins:
        symbol = protein["gene_symbol"]
        hits = hits_by_symbol[symbol]

        # Distinguish multiple records from duplicate API hits.
        unique_hits = {}

        for hit in hits:
            record_id = hit.get("_id")

            if record_id is None:
                record_id = (
                    hit.get("symbol"),
                    hit.get("entrezgene"),
                    tuple(_extract_ensembl_ids(hit.get("ensembl"))),
                )

            unique_hits[str(record_id)] = hit

        candidate_hits = list(unique_hits.values())

        ensembl_ids = sorted(
            {
                identifier
                for hit in candidate_hits
                for identifier in _extract_ensembl_ids(
                    hit.get("ensembl")
                )
            }
        )

        entrez_ids = _extract_candidate_ids(
            candidate_hits, "entrezgene"
        )

        gene_names = sorted(
            {
                str(hit["name"])
                for hit in candidate_hits
                if hit.get("name")
            }
        )

        if len(candidate_hits) == 0:
            mapping_status = "unmapped"
        elif len(candidate_hits) == 1:
            mapping_status = "mapped"
        else:
            mapping_status = "ambiguous"

        rows.append(
            {
                "protein_id": protein["protein_id"],
                "string_id": protein["string_id"],
                "preferred_name": protein["preferred_name"],
                "gene_symbol": symbol,
                "gene_name": (
                    ";".join(gene_names) if gene_names else None
                ),
                "ensembl_gene_id": (
                    ";".join(ensembl_ids) if ensembl_ids else None
                ),
                "entrez_gene_id": (
                    ";".join(entrez_ids) if entrez_ids else None
                ),
                "mapping_status": mapping_status,
            }
        )

    mapping = pd.DataFrame(rows, columns=MAPPING_COLUMNS)

    status_counts = mapping["mapping_status"].value_counts()

    logger.info(
        "Gene mapping completed: %d mapped, %d unmapped, %d ambiguous.",
        status_counts.get("mapped", 0),
        status_counts.get("unmapped", 0),
        status_counts.get("ambiguous", 0),
    )

    return mapping
