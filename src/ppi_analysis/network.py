
"""Network construction utilities for PPI analysis."""

import logging

import networkx as nx
import pandas as pd


logger = logging.getLogger(__name__)


MAPPING_COLUMNS = {
    "input_protein",
    "string_id",
    "preferred_name",
}

INTERACTION_COLUMNS = {
    "protein_a",
    "protein_b",
    "string_id_a",
    "string_id_b",
    "preferred_name_a",
    "preferred_name_b",
    "combined_score",
}


EDGE_ATTRIBUTES = [
    "combined_score",
    "neighborhood",
    "fusion",
    "phylogenetic_profile",
    "coexpression",
    "experimental",
    "database",
    "textmining",
    "duplicate_count",
]


def build_ppi_graph(
    protein_ids: list[str],
    mapping: pd.DataFrame,
    filtered_interactions: pd.DataFrame,
) -> nx.Graph:
    """Build an undirected PPI graph using Gene Symbols as node identifiers.

    All input proteins are retained, including unmapped proteins and
    proteins without interactions. Additional interactors retrieved
    from STRING are added automatically.

    Parameters
    ----------
    protein_ids : list[str]
        Original input protein Gene Symbols.
    mapping : pandas.DataFrame
        STRING mapping table containing input_protein and string_id.
    filtered_interactions : pandas.DataFrame
        Filtered interaction table containing protein identifiers,
        STRING identifiers and interaction scores.

    Returns
    -------
    networkx.Graph
        Undirected PPI graph with Gene Symbols as node identifiers.

    Raises
    ------
    TypeError
        If input objects have invalid types.
    ValueError
        If required columns or identifier relationships are invalid.
    """
    if not isinstance(protein_ids, list):
        raise TypeError("protein_ids must be a list.")

    if not isinstance(mapping, pd.DataFrame):
        raise TypeError("mapping must be a pandas DataFrame.")

    if not isinstance(filtered_interactions, pd.DataFrame):
        raise TypeError(
            "filtered_interactions must be a pandas DataFrame."
        )

    if any(
        not isinstance(protein, str) or not protein.strip()
        for protein in protein_ids
    ):
        raise ValueError(
            "protein_ids must contain non-empty strings."
        )

    missing_mapping = MAPPING_COLUMNS - set(mapping.columns)

    if not mapping.empty and missing_mapping:
        raise ValueError(
            "Mapping table is missing required columns: "
            f"{sorted(missing_mapping)}"
        )

    missing_interactions = (
        INTERACTION_COLUMNS - set(filtered_interactions.columns)
    )

    if not filtered_interactions.empty and missing_interactions:
        raise ValueError(
            "Interaction table is missing required columns: "
            f"{sorted(missing_interactions)}"
        )

    # Remove duplicate input identifiers while preserving their order.
    protein_ids = list(dict.fromkeys(protein.strip() for protein in protein_ids))

    # Build Gene Symbol -> STRING ID and preferred name lookups.
    string_ids = {}
    preferred_names = {}

    if not mapping.empty:
        for row in mapping.itertuples(index=False):
            gene_symbol = row.input_protein
            string_id = row.string_id
            preferred_name = row.preferred_name

            if (
                pd.isna(gene_symbol)
                or pd.isna(string_id)
                or pd.isna(preferred_name)
            ):
                raise ValueError(
                    "Mapping table contains missing protein identifiers "
                    "or preferred names."
                )

            gene_symbol = str(gene_symbol).strip()
            string_id = str(string_id).strip()
            preferred_name = str(preferred_name).strip()

            if not gene_symbol or not string_id or not preferred_name:
                raise ValueError(
                    "Mapping table contains empty protein identifiers "
                    "or preferred names."
                )

            if (
                gene_symbol in string_ids
                and string_ids[gene_symbol] != string_id
            ):
                raise ValueError(
                    f"Gene Symbol '{gene_symbol}' maps to multiple "
                    "STRING identifiers."
                )

            string_ids[gene_symbol] = string_id
            preferred_names[gene_symbol] = preferred_name

    # Initialize an undirected graph.
    graph = nx.Graph()

    # Add all original input proteins, including unmapped proteins.
    for protein in protein_ids:
        string_id = string_ids.get(protein)
        preferred_name = preferred_names.get(protein, protein)

        graph.add_node(
            protein,
            gene_symbol=protein,
            string_id=string_id,
            preferred_name=preferred_name,
            is_seed=True,
            is_mapped=string_id is not None,
        )

    # Add interaction endpoints and their metadata.
    if not filtered_interactions.empty:
        for row in filtered_interactions.to_dict("records"):
            protein_a = row["protein_a"]
            protein_b = row["protein_b"]
            string_id_a = row["string_id_a"]
            string_id_b = row["string_id_b"]

            identifiers = {
                protein_a: (string_id_a, row["preferred_name_a"]),
                protein_b: (string_id_b, row["preferred_name_b"]),
            }

            for protein, (string_id, preferred_name) in identifiers.items():
                if (
                    pd.isna(protein)
                    or pd.isna(string_id)
                    or pd.isna(preferred_name)
                ):
                    raise ValueError(
                        "Interaction table contains missing protein "
                        "identifiers or preferred names."
                    )

                protein = str(protein).strip()
                string_id = str(string_id).strip()
                preferred_name = str(preferred_name).strip()

                if not protein or not string_id or not preferred_name:
                    raise ValueError(
                        "Interaction table contains empty protein "
                        "identifiers or preferred names."
                    )

                if protein in graph:
                    existing_id = graph.nodes[protein]["string_id"]

                    if existing_id is not None and existing_id != string_id:
                        raise ValueError(
                            f"Gene Symbol '{protein}' is associated with "
                            "inconsistent STRING identifiers."
                        )

                    if existing_id is None:
                        graph.nodes[protein]["string_id"] = string_id
                        graph.nodes[protein]["is_mapped"] = True

                    existing_name = graph.nodes[protein]["preferred_name"]

                    if existing_name != preferred_name:
                        raise ValueError(
                            f"Gene Symbol '{protein}' is associated with "
                            "inconsistent STRING preferred names."
                        )

                else:
                    graph.add_node(
                        protein,
                        gene_symbol=protein,
                        string_id=string_id,
                        preferred_name=preferred_name,
                        is_seed=False,
                        is_mapped=True,
                    )            
            # Preserve interaction metadata as edge attributes.
            edge_attributes = {}

            for attribute in EDGE_ATTRIBUTES:
                if attribute in row:
                    value = row[attribute]

                    if pd.isna(value):
                        value = None
                    elif hasattr(value, "item"):
                        value = value.item()

                    edge_attributes[attribute] = value

            graph.add_edge(
                str(protein_a).strip(),
                str(protein_b).strip(),
                **edge_attributes,
            )

    logger.info(
        "PPI graph constructed: %d nodes, %d edges.",
        graph.number_of_nodes(),
        graph.number_of_edges(),
    )

    return graph
