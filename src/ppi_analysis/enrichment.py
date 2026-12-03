
"""Functional enrichment analysis using g:Profiler."""

import logging

import pandas as pd
import requests
from scipy.stats import hypergeom


GPROFILER_API_URL = (
    "https://biit.cs.ut.ee/gprofiler/api/gost/profile/"
)

SUPPORTED_SOURCES = {
    "GO:BP",
    "GO:MF",
    "GO:CC",
    "REAC",
    "KEGG",
    "WP",
}

ENRICHMENT_COLUMNS = [
    "source",
    "term_id",
    "term_name",
    "description",
    "p_value_raw",
    "p_value_adjusted",
    "significant",
    "term_size",
    "query_size",
    "intersection_size",
    "effective_domain_size",
    "intersections",
    "evidence_codes",
]


logger = logging.getLogger(__name__)


MAPPING_REQUIRED_COLUMNS = {
    "protein_id",
    "ensembl_gene_id",
    "mapping_status",
}

HUB_REQUIRED_COLUMNS = {"protein"}


def _is_missing(value: object) -> bool:
    """Check whether a value is missing."""
    return value is None or pd.isna(value)


def _validate_enrichment_inputs(
    mapping: pd.DataFrame,
    hubs: dict[str, pd.DataFrame],
) -> None:
    """Validate mapping and hub DataFrames."""

    if not isinstance(mapping, pd.DataFrame):
        raise TypeError("mapping must be a pandas DataFrame.")

    if not isinstance(hubs, dict):
        raise TypeError("hubs must be a dictionary.")

    missing_mapping_columns = (
        MAPPING_REQUIRED_COLUMNS - set(mapping.columns)
    )

    if missing_mapping_columns:
        raise ValueError(
            "Mapping DataFrame is missing required columns: "
            f"{sorted(missing_mapping_columns)}."
        )

    required_hub_keys = {
        "degree_hubs",
        "betweenness_hubs",
    }

    missing_hub_keys = required_hub_keys - set(hubs)

    if missing_hub_keys:
        raise ValueError(
            f"Missing hub DataFrames: {sorted(missing_hub_keys)}."
        )

    for key in required_hub_keys:
        if not isinstance(hubs[key], pd.DataFrame):
            raise TypeError(f"hubs['{key}'] must be a DataFrame.")

        missing_columns = HUB_REQUIRED_COLUMNS - set(hubs[key].columns)

        if missing_columns:
            raise ValueError(
                f"hubs['{key}'] is missing required columns: "
                f"{sorted(missing_columns)}."
            )


def _classify_mapping_row(row: pd.Series) -> tuple[str, str | None]:
    """Determine whether a protein has an eligible Ensembl Gene ID."""

    status = row["mapping_status"]

    if _is_missing(status) or status not in {
        "mapped",
        "unmapped",
        "ambiguous",
    }:
        raise ValueError(
            f"Invalid mapping status for protein "
            f"{row['protein_id']!r}."
        )

    if status == "unmapped":
        return "unmapped", None

    if status == "ambiguous":
        return "ambiguous", None

    ensembl_id = row["ensembl_gene_id"]

    if _is_missing(ensembl_id) or not str(ensembl_id).strip():
        return "missing_ensembl", None

    ensembl_id = str(ensembl_id).strip()

    if ";" in ensembl_id:
        return "multiple_ensembl", None

    return "eligible", ensembl_id


def _prepare_hub_genes(
    hub_df: pd.DataFrame,
    mapping_lookup: dict[str, tuple[str, str | None]],
) -> tuple[list[str], dict[str, int]]:
    """Convert a hub protein list into unique eligible Ensembl IDs."""

    genes = []
    seen_genes = set()

    exclusions = {
        "not_in_mapping": 0,
        "unmapped": 0,
        "ambiguous": 0,
        "missing_ensembl": 0,
        "multiple_ensembl": 0,
        "duplicate_ensembl_ids": 0,
    }

    for protein in hub_df["protein"]:
        if not isinstance(protein, str) or not protein.strip():
            raise ValueError(
                "Hub protein identifiers must be non-empty strings."
            )

        protein = protein.strip()

        if protein not in mapping_lookup:
            exclusions["not_in_mapping"] += 1
            continue

        status, ensembl_id = mapping_lookup[protein]

        if status != "eligible":
            exclusions[status] += 1
            continue

        if ensembl_id in seen_genes:
            exclusions["duplicate_ensembl_ids"] += 1
            continue

        genes.append(ensembl_id)
        seen_genes.add(ensembl_id)

    return genes, exclusions


def prepare_enrichment_inputs(
    mapping: pd.DataFrame,
    hubs: dict[str, pd.DataFrame],
) -> dict:
    """Prepare gene lists and background for functional enrichment.

    Only uniquely mapped proteins with one Ensembl Gene ID are eligible.
    Duplicate Ensembl Gene IDs are retained once in each gene list.

    Parameters
    ----------
    mapping : pandas.DataFrame
        Protein mapping table returned by map_network_proteins().
    hubs : dict[str, pandas.DataFrame]
        Dictionary returned by identify_hubs(), containing
        degree_hubs and betweenness_hubs.

    Returns
    -------
    dict
        Dictionary containing degree_genes, betweenness_genes,
        background_genes and exclusion statistics.

    Raises
    ------
    TypeError
        If inputs have invalid types.
    ValueError
        If required columns or mapping values are invalid.
    """
    _validate_enrichment_inputs(mapping, hubs)

    mapping = mapping.copy()

    if mapping["protein_id"].isna().any():
        raise ValueError("Mapping contains missing protein identifiers.")

    if not mapping["protein_id"].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    ).all():
        raise ValueError(
            "Mapping protein identifiers must be non-empty strings."
        )

    if mapping["protein_id"].duplicated().any():
        raise ValueError(
            "Mapping contains duplicated protein identifiers."
        )

    # Classify every network protein.
    mapping_lookup = {}
    background_genes = []

    mapping_statistics = {
        "total_proteins": len(mapping),
        "eligible_proteins": 0,
        "excluded_unmapped": 0,
        "excluded_ambiguous": 0,
        "excluded_missing_ensembl": 0,
        "excluded_multiple_ensembl": 0,
        "duplicate_ensembl_ids": 0,
    }

    seen_background_genes = set()

    for _, row in mapping.iterrows():
        protein = row["protein_id"]
        status, ensembl_id = _classify_mapping_row(row)

        mapping_lookup[protein] = (status, ensembl_id)

        if status != "eligible":
            mapping_statistics[f"excluded_{status}"] += 1
            continue

        mapping_statistics["eligible_proteins"] += 1

        if ensembl_id in seen_background_genes:
            mapping_statistics["duplicate_ensembl_ids"] += 1
            continue

        background_genes.append(ensembl_id)
        seen_background_genes.add(ensembl_id)

    # Prepare the two independent hub gene lists.
    degree_genes, degree_exclusions = _prepare_hub_genes(
        hubs["degree_hubs"],
        mapping_lookup,
    )

    betweenness_genes, betweenness_exclusions = _prepare_hub_genes(
        hubs["betweenness_hubs"],
        mapping_lookup,
    )

    statistics = {
        "mapping": mapping_statistics,
        "degree_hubs": {
            "input_count": len(hubs["degree_hubs"]),
            "eligible_count": len(degree_genes),
            **degree_exclusions,
        },
        "betweenness_hubs": {
            "input_count": len(hubs["betweenness_hubs"]),
            "eligible_count": len(betweenness_genes),
            **betweenness_exclusions,
        },
    }

    logger.info(
        "Enrichment inputs prepared: %d background genes, "
        "%d degree genes, %d betweenness genes.",
        len(background_genes),
        len(degree_genes),
        len(betweenness_genes),
    )

    return {
        "degree_genes": degree_genes,
        "betweenness_genes": betweenness_genes,
        "background_genes": background_genes,
        "statistics": statistics,
    }


def run_gprofiler_enrichment(
    query_genes: list[str],
    background_genes: list[str],
    sources: list[str],
    organism: str = "hsapiens",
    significance_threshold: float = 0.05,
    correction_method: str = "fdr",
    timeout: int = 60,
) -> pd.DataFrame:
    """Perform over-representation analysis using g:Profiler.

    Parameters
    ----------
    query_genes : list[str]
        Unique Ensembl Gene IDs to test.
    background_genes : list[str]
        Unique Ensembl Gene IDs defining the statistical background.
    sources : list[str]
        Functional databases to analyse, such as GO:BP, REAC or KEGG.
    organism : str, default="hsapiens"
        g:Profiler organism identifier.
    significance_threshold : float, default=0.05
        Adjusted p-value threshold.
    correction_method : str, default="fdr"
        Multiple testing correction method.
    timeout : int, default=60
        Maximum request duration in seconds.

    Returns
    -------
    pandas.DataFrame
        Enrichment results with raw and adjusted p-values, intersecting
        genes and their corresponding evidence codes.

    Raises
    ------
    TypeError
        If input types are invalid.
    ValueError
        If input parameters are invalid.
    RuntimeError
        If the API request or response is invalid.
    """
    if not isinstance(query_genes, list):
        raise TypeError("query_genes must be a list.")

    if not isinstance(background_genes, list):
        raise TypeError("background_genes must be a list.")

    if not isinstance(sources, list):
        raise TypeError("sources must be a list.")

    if not isinstance(organism, str) or not organism.strip():
        raise ValueError("organism must be a non-empty string.")

    if (
        isinstance(significance_threshold, bool)
        or not isinstance(significance_threshold, (int, float))
    ):
        raise TypeError("significance_threshold must be numeric.")

    if not 0 < significance_threshold <= 1:
        raise ValueError(
            "significance_threshold must be between 0 and 1."
        )

    if correction_method != "fdr":
        raise ValueError(
            "Only the 'fdr' correction method is supported."
        )

    if isinstance(timeout, bool) or not isinstance(timeout, int):
        raise TypeError("timeout must be an integer.")

    if timeout <= 0:
        raise ValueError("timeout must be positive.")

    for name, genes in (
        ("query_genes", query_genes),
        ("background_genes", background_genes),
    ):
        if any(
            not isinstance(gene, str) or not gene.strip()
            for gene in genes
        ):
            raise ValueError(
                f"{name} must contain non-empty strings."
            )

        if len(genes) != len(set(genes)):
            raise ValueError(f"{name} must contain unique gene IDs.")

    if not background_genes:
        raise ValueError("background_genes cannot be empty.")

    if not sources:
        raise ValueError("sources cannot be empty.")

    invalid_sources = set(sources) - SUPPORTED_SOURCES

    if invalid_sources:
        raise ValueError(
            f"Unsupported sources: {sorted(invalid_sources)}."
        )

    if len(sources) != len(set(sources)):
        raise ValueError("sources must not contain duplicates.")

    if not set(query_genes).issubset(background_genes):
        raise ValueError(
            "All query genes must be included in background_genes."
        )

    # An empty query cannot produce an enrichment result.
    if not query_genes:
        logger.warning(
            "Enrichment skipped because the query gene list is empty."
        )
        return pd.DataFrame(columns=ENRICHMENT_COLUMNS)

    parameters = {
        "organism": organism,
        "query": query_genes,
        "background": background_genes,
        "domain_scope": "custom_annotated",
        "sources": sources,
        "user_threshold": significance_threshold,
        "significance_threshold_method": correction_method,
        "all_results": True,
        "no_evidences": False,
    }

    try:
        response = requests.post(
            GPROFILER_API_URL,
            json=parameters,
            timeout=timeout,
        )
        response.raise_for_status()
        response_data = response.json()

    except requests.exceptions.RequestException as error:
        raise RuntimeError(
            "Failed to retrieve enrichment results from g:Profiler."
        ) from error

    except ValueError as error:
        raise RuntimeError(
            "g:Profiler returned an invalid JSON response."
        ) from error

    if not isinstance(response_data, dict):
        raise RuntimeError(
            "g:Profiler returned an unexpected response format."
        )

    results = response_data.get("result")

    if not isinstance(results, list):
        raise RuntimeError(
            "g:Profiler response does not contain a valid result list."
        )

    if not results:
        logger.info("g:Profiler returned no enrichment terms.")
        return pd.DataFrame(columns=ENRICHMENT_COLUMNS)

    # The order of these IDs corresponds to the inner lists in
    # result["intersections"].
    try:
        query_ensgs = (
            response_data["meta"]["genes_metadata"]["query"]["query_1"]["ensgs"]
        )
    except (KeyError, TypeError) as error:
        raise RuntimeError(
            "g:Profiler response does not contain query gene metadata."
        ) from error

    if (
        not isinstance(query_ensgs, list)
        or any(
            not isinstance(gene, str) or not gene.strip()
            for gene in query_ensgs
        )
        or len(query_ensgs) != len(set(query_ensgs))
    ):
        raise RuntimeError(
            "g:Profiler returned invalid query gene identifiers."
        )

    rows = []

    required_fields = {
        "source",
        "native",
        "name",
        "p_value",
        "significant",
        "term_size",
        "query_size",
        "intersection_size",
        "effective_domain_size",
        "intersections",
    }

    for result in results:
        if not isinstance(result, dict):
            raise RuntimeError(
                "g:Profiler returned an invalid result entry."
            )

        missing_fields = required_fields - set(result)

        if missing_fields:
            raise RuntimeError(
                "g:Profiler result is missing required fields: "
                f"{sorted(missing_fields)}."
            )

        try:
            term_size = int(result["term_size"])
            query_size = int(result["query_size"])
            intersection_size = int(result["intersection_size"])
            domain_size = int(result["effective_domain_size"])
            adjusted_p_value = float(result["p_value"])

        except (TypeError, ValueError) as error:
            raise RuntimeError(
                "g:Profiler returned invalid statistical values."
            ) from error

        if (
            domain_size <= 0
            or term_size < 0
            or query_size <= 0
            or intersection_size <= 0
            or intersection_size > min(term_size, query_size)
            or term_size > domain_size
            or query_size > domain_size
            or not 0 <= adjusted_p_value <= 1
        ):
            raise RuntimeError(
                "g:Profiler returned inconsistent statistical values."
            )

        raw_p_value = float(
            hypergeom.sf(
                intersection_size - 1,
                domain_size,
                term_size,
                query_size,
            )
        )

        # Each inner list contains the evidence codes for the gene at
        # the same position in query_ensgs.
        raw_intersections = result["intersections"]

        if (
            not isinstance(raw_intersections, list)
            or len(raw_intersections) != len(query_ensgs)
        ):
            raise RuntimeError(
                "g:Profiler returned inconsistent intersection data."
            )

        intersections = []
        evidence_codes = {}

        for gene, evidence in zip(query_ensgs, raw_intersections):
            if (
                not isinstance(evidence, list)
                or any(not isinstance(code, str) for code in evidence)
            ):
                raise RuntimeError(
                    "g:Profiler returned invalid evidence-code data."
                )

            if evidence:
                intersections.append(gene)
                evidence_codes[gene] = evidence

        if len(intersections) != intersection_size:
            raise RuntimeError(
                "Intersection size does not match the returned genes."
            )

        rows.append(
            {
                "source": result["source"],
                "term_id": result["native"],
                "term_name": result["name"],
                "description": result.get("description"),
                "p_value_raw": raw_p_value,
                "p_value_adjusted": adjusted_p_value,
                "significant": bool(result["significant"]),
                "term_size": term_size,
                "query_size": query_size,
                "intersection_size": intersection_size,
                "effective_domain_size": domain_size,
                "intersections": intersections,
                "evidence_codes": evidence_codes,
            }
        )

    enrichment = pd.DataFrame(
        rows,
        columns=ENRICHMENT_COLUMNS,
    )

    logger.info(
        "g:Profiler analysis completed: %d terms, %d significant.",
        len(enrichment),
        enrichment["significant"].sum(),
    )

    return enrichment
