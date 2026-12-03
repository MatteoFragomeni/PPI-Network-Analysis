"""Preparation of pre-ranked gene lists for GSEA."""

import logging
import math
from pathlib import Path

import gseapy as gp
import pandas as pd


logger = logging.getLogger(__name__)

RANKING_COLUMNS = ["gene_symbol", "ranking_score"]

METRIC_COLUMNS = {
    "degree": "degree",
    "betweenness": "betweenness_centrality",
}

MAPPING_STATUSES = {"mapped", "unmapped", "ambiguous"}


def _validate_gsea_inputs(
    metrics: pd.DataFrame,
    mapping: pd.DataFrame,
) -> None:
    """Validate input DataFrames, required columns and identifiers."""
    if not isinstance(metrics, pd.DataFrame):
        raise TypeError("metrics must be a pandas DataFrame.")

    if not isinstance(mapping, pd.DataFrame):
        raise TypeError("mapping must be a pandas DataFrame.")

    required_metrics = {"protein", *METRIC_COLUMNS.values()}
    required_mapping = {
        "protein_id",
        "gene_symbol",
        "mapping_status",
    }

    missing_metrics = required_metrics.difference(metrics.columns)
    if missing_metrics:
        raise ValueError(
            "metrics is missing required columns: "
            f"{sorted(missing_metrics)}."
        )

    missing_mapping = required_mapping.difference(mapping.columns)
    if missing_mapping:
        raise ValueError(
            "mapping is missing required columns: "
            f"{sorted(missing_mapping)}."
        )

    for dataframe, column, label in (
        (metrics, "protein", "metrics"),
        (mapping, "protein_id", "mapping"),
    ):
        if dataframe[column].isna().any():
            raise ValueError(
                f"{label} contains missing protein identifiers."
            )

        valid_identifiers = dataframe[column].map(
            lambda value: isinstance(value, str) and bool(value.strip())
        )
        if not valid_identifiers.all():
            raise ValueError(
                f"{label} protein identifiers must be non-empty strings."
            )

        if dataframe[column].duplicated().any():
            raise ValueError(
                f"{label} contains duplicated protein identifiers."
            )

    valid_statuses = mapping["mapping_status"].isin(MAPPING_STATUSES)
    if not valid_statuses.all():
        invalid_statuses = sorted(
            {
                str(value)
                for value in mapping.loc[
                    ~valid_statuses, "mapping_status"
                ].tolist()
            }
        )
        raise ValueError(
            f"Invalid mapping status values: {invalid_statuses}."
        )


def _valid_ranking_score(value, metric: str) -> float | None:
    """Return a finite, non-negative ranking score or None if invalid."""
    if isinstance(value, bool) or pd.isna(value):
        return None

    try:
        score = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    if not math.isfinite(score) or score < 0:
        return None

    if metric == "degree" and not score.is_integer():
        return None

    return score


def prepare_gsea_rankings(
    metrics: pd.DataFrame,
    mapping: pd.DataFrame,
) -> dict:
    """Prepare unique, sorted gene rankings for degree and betweenness GSEA.

    Only proteins with mapping_status == "mapped" and a non-empty
    gene_symbol are eligible. For duplicated gene symbols, the highest
    score is retained independently for each ranking.

    Rankings are sorted by descending score and then alphabetically by
    gene symbol. Missing, non-finite, negative and otherwise invalid
    ranking values are excluded and counted.

    Parameters
    ----------
    metrics : pandas.DataFrame
        Node-level metrics returned by calculate_node_metrics().
        Required columns: protein, degree, betweenness_centrality.
    mapping : pandas.DataFrame
        Mapping table returned by map_network_proteins().
        Required columns: protein_id, gene_symbol, mapping_status.

    Returns
    -------
    dict
        Dictionary containing:
        - degree: DataFrame with gene_symbol and ranking_score.
        - betweenness: DataFrame with gene_symbol and ranking_score.
        - statistics: mapping and metric-specific exclusion statistics.

    Raises
    ------
    TypeError
        If either input is not a pandas DataFrame.
    ValueError
        If required columns, identifiers or mapping statuses are invalid.
    """
    _validate_gsea_inputs(metrics, mapping)

    metrics = metrics.copy()
    mapping = mapping.copy()

    # Remove surrounding whitespace without changing identifier casing.
    metrics["protein"] = metrics["protein"].str.strip()
    mapping["protein_id"] = mapping["protein_id"].str.strip()

    # Build a one-to-one mapping lookup for the proteins in the metrics.
    mapping_subset = mapping[
        ["protein_id", "gene_symbol", "mapping_status"]
    ].copy()

    combined = metrics.merge(
        mapping_subset,
        left_on="protein",
        right_on="protein_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    not_in_mapping = combined["_merge"] == "left_only"
    unmapped = combined["mapping_status"] == "unmapped"
    ambiguous = combined["mapping_status"] == "ambiguous"
    mapped = combined["mapping_status"] == "mapped"

    valid_symbols = combined["gene_symbol"].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    )
    missing_symbols = mapped & ~valid_symbols

    eligible_mapping = mapped & valid_symbols
    combined.loc[eligible_mapping, "gene_symbol"] = (
        combined.loc[eligible_mapping, "gene_symbol"].str.strip()
    )

    statistics = {
        "total_proteins": len(metrics),
        "not_in_mapping": int(not_in_mapping.sum()),
        "unmapped_proteins": int(unmapped.sum()),
        "ambiguous_proteins": int(ambiguous.sum()),
        "missing_gene_symbols": int(missing_symbols.sum()),
        "eligible_mapped_proteins": int(eligible_mapping.sum()),
    }

    rankings = {}

    for ranking_name, metric_column in METRIC_COLUMNS.items():
        candidate_rows = combined.loc[
            eligible_mapping,
            ["gene_symbol", metric_column],
        ].copy()

        candidate_rows["ranking_score"] = candidate_rows[
            metric_column
        ].map(
            lambda value: _valid_ranking_score(value, ranking_name)
        )

        invalid_scores = candidate_rows["ranking_score"].isna()
        valid_rows = candidate_rows.loc[
            ~invalid_scores,
            ["gene_symbol", "ranking_score"],
        ].copy()

        # Keep the highest score when multiple proteins map to one symbol.
        before_deduplication = len(valid_rows)
        valid_rows = (
            valid_rows
            .sort_values(
                ["ranking_score", "gene_symbol"],
                ascending=[False, True],
                kind="mergesort",
            )
            .drop_duplicates(subset="gene_symbol", keep="first")
            .sort_values(
                ["ranking_score", "gene_symbol"],
                ascending=[False, True],
                kind="mergesort",
            )
            .reset_index(drop=True)
        )

        rankings[ranking_name] = valid_rows[RANKING_COLUMNS]

        statistics[ranking_name] = {
            "eligible_mapping_count": int(eligible_mapping.sum()),
            "missing_or_invalid_ranking_values": int(invalid_scores.sum()),
            "valid_protein_count": before_deduplication,
            "duplicate_gene_symbols_collapsed": (
                before_deduplication - len(valid_rows)
            ),
            "final_gene_count": len(valid_rows),
        }

        logger.info(
            "Prepared %s GSEA ranking: %d genes (%d duplicate symbols "
            "collapsed, %d invalid scores excluded).",
            ranking_name,
            len(valid_rows),
            before_deduplication - len(valid_rows),
            int(invalid_scores.sum()),
        )

    return {
        "degree": rankings["degree"],
        "betweenness": rankings["betweenness"],
        "statistics": statistics,
    }


GSEA_COLLECTIONS = {
    "go_bp": "GO Biological Process",
    "go_mf": "GO Molecular Function",
    "go_cc": "GO Cellular Component",
    "pathways": "Canonical Pathways",
}

GSEA_RESULT_COLUMNS = [
    "analysis_id",
    "ranking_metric",
    "gene_set_collection",
    "term",
    "description",
    "es",
    "nes",
    "nominal_p_value",
    "fdr_q_value",
    "fwer_p_value",
    "gene_set_size",
    "leading_edge_genes",
    "significant",
]


def _validate_gsea_execution_inputs(
    rankings: dict,
    gene_set_files: dict,
    min_size: int,
    max_size: int,
    permutation_num: int,
    seed: int,
    threads: int,
) -> None:
    """Validate rankings, GMT file paths and GSEA execution parameters."""
    if not isinstance(rankings, dict):
        raise TypeError("rankings must be a dictionary.")

    required_rankings = {"degree", "betweenness"}
    if set(rankings) != required_rankings:
        raise ValueError(
            "rankings must contain exactly 'degree' and 'betweenness'."
        )

    for ranking_name, ranking in rankings.items():
        if not isinstance(ranking, pd.DataFrame):
            raise TypeError(
                f"rankings['{ranking_name}'] must be a pandas DataFrame."
            )

        missing_columns = set(RANKING_COLUMNS).difference(ranking.columns)
        if missing_columns:
            raise ValueError(
                f"Ranking '{ranking_name}' is missing columns: "
                f"{sorted(missing_columns)}."
            )

        if ranking.empty:
            raise ValueError(
                f"Ranking '{ranking_name}' is empty; GSEA cannot be run."
            )

        if ranking["gene_symbol"].isna().any():
            raise ValueError(
                f"Ranking '{ranking_name}' contains missing gene symbols."
            )

        valid_symbols = ranking["gene_symbol"].map(
            lambda value: isinstance(value, str) and bool(value.strip())
        )
        if not valid_symbols.all():
            raise ValueError(
                f"Ranking '{ranking_name}' contains invalid gene symbols."
            )

        if ranking["gene_symbol"].duplicated().any():
            raise ValueError(
                f"Ranking '{ranking_name}' contains duplicated gene symbols."
            )

        scores = pd.to_numeric(ranking["ranking_score"], errors="coerce")
        if scores.isna().any() or not scores.map(math.isfinite).all():
            raise ValueError(
                f"Ranking '{ranking_name}' contains invalid ranking scores."
            )

        expected_order = ranking.assign(
            _score=scores,
            _symbol=ranking["gene_symbol"],
        ).sort_values(
            ["_score", "_symbol"],
            ascending=[False, True],
            kind="mergesort",
        )["gene_symbol"].tolist()

        if ranking["gene_symbol"].tolist() != expected_order:
            raise ValueError(
                f"Ranking '{ranking_name}' must be sorted by descending "
                "score and then alphabetically by gene symbol."
            )

    if not isinstance(gene_set_files, dict):
        raise TypeError("gene_set_files must be a dictionary.")

    if set(gene_set_files) != set(GSEA_COLLECTIONS):
        raise ValueError(
            "gene_set_files must contain exactly: "
            f"{sorted(GSEA_COLLECTIONS)}."
        )

    for collection, file_path in gene_set_files.items():
        if not isinstance(file_path, (str, Path)):
            raise TypeError(
                f"GMT path for '{collection}' must be a string or Path."
            )

        gmt_path = Path(file_path)
        if not gmt_path.is_file():
            raise FileNotFoundError(
                f"GMT file for '{collection}' was not found: {gmt_path}"
            )

        if gmt_path.suffix.lower() != ".gmt":
            raise ValueError(
                f"Gene set file for '{collection}' must have .gmt extension."
            )

    for parameter_name, value in (
        ("min_size", min_size),
        ("max_size", max_size),
        ("permutation_num", permutation_num),
        ("seed", seed),
        ("threads", threads),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{parameter_name} must be an integer.")

    if min_size < 1:
        raise ValueError("min_size must be positive.")

    if max_size < min_size:
        raise ValueError("max_size must be greater than or equal to min_size.")

    if permutation_num < 1:
        raise ValueError("permutation_num must be positive.")

    if seed < 0:
        raise ValueError("seed must be non-negative.")

    if threads < 1:
        raise ValueError("threads must be positive.")


def _read_gmt_metadata(gmt_path: str | Path) -> dict:
    """Read GMT descriptions and gene members for result annotation."""
    metadata = {}

    with Path(gmt_path).open("r", encoding="utf-8") as gmt_file:
        for line_number, line in enumerate(gmt_file, start=1):
            line = line.rstrip("\r\n")
            if not line:
                continue

            fields = line.split("\t")
            if len(fields) < 3:
                raise ValueError(
                    f"Malformed GMT record at {gmt_path}:{line_number}; "
                    "each record must contain a term, description and genes."
                )

            term = fields[0].strip()
            if not term:
                raise ValueError(
                    f"Empty gene set name at {gmt_path}:{line_number}."
                )

            if term in metadata:
                raise ValueError(
                    f"Duplicated gene set name '{term}' in {gmt_path}."
                )

            genes = {gene.strip() for gene in fields[2:] if gene.strip()}
            metadata[term] = {
                "description": fields[1].strip() or None,
                "genes": genes,
            }

    if not metadata:
        raise ValueError(f"GMT file contains no gene sets: {gmt_path}")

    return metadata


def _normalise_gsea_results(
    raw_results: pd.DataFrame,
    ranking: pd.DataFrame,
    gmt_metadata: dict,
    analysis_id: str,
    ranking_metric: str,
    collection_label: str,
    fdr_threshold: float,
) -> pd.DataFrame:
    """Convert GSEApy results into stable project-level columns."""
    if not isinstance(raw_results, pd.DataFrame):
        raise RuntimeError("GSEApy did not return a results DataFrame.")

    if raw_results.empty:
        return pd.DataFrame(columns=GSEA_RESULT_COLUMNS)

    required_result_columns = {
        "Term",
        "ES",
        "NES",
        "NOM p-val",
        "FDR q-val",
        "Lead_genes",
    }
    missing_columns = required_result_columns.difference(raw_results.columns)
    if missing_columns:
        raise RuntimeError(
            "GSEApy results are missing expected columns: "
            f"{sorted(missing_columns)}."
        )

    ranked_genes = set(ranking["gene_symbol"])
    rows = []

    for _, result in raw_results.iterrows():
        term = str(result["Term"])
        if term not in gmt_metadata:
            raise RuntimeError(
                f"GSEApy returned term '{term}' absent from the GMT file."
            )

        gene_set_size = len(
            gmt_metadata[term]["genes"].intersection(ranked_genes)
        )

        fdr_value = pd.to_numeric(
            pd.Series([result["FDR q-val"]]), errors="coerce"
        ).iloc[0]

        if pd.isna(fdr_value):
            significant = False
        else:
            significant = bool(float(fdr_value) < fdr_threshold)

        def _numeric_result(column):
            value = pd.to_numeric(
                pd.Series([result[column]]), errors="coerce"
            ).iloc[0]
            return None if pd.isna(value) else float(value)

        leading_edge = result["Lead_genes"]
        if pd.isna(leading_edge):
            leading_edge = None
        else:
            leading_edge = str(leading_edge)

        rows.append(
            {
                "analysis_id": analysis_id,
                "ranking_metric": ranking_metric,
                "gene_set_collection": collection_label,
                "term": term,
                "description": gmt_metadata[term]["description"],
                "es": _numeric_result("ES"),
                "nes": _numeric_result("NES"),
                "nominal_p_value": _numeric_result("NOM p-val"),
                "fdr_q_value": (
                    None if pd.isna(fdr_value) else float(fdr_value)
                ),
                "fwer_p_value": (
                    _numeric_result("FWER p-val")
                    if "FWER p-val" in raw_results.columns
                    else None
                ),
                "gene_set_size": gene_set_size,
                "leading_edge_genes": leading_edge,
                "significant": significant,
            }
        )

    return pd.DataFrame(rows, columns=GSEA_RESULT_COLUMNS)


def run_gsea(
    rankings: dict,
    gene_set_files: dict,
    min_size: int = 15,
    max_size: int = 500,
    permutation_num: int = 1000,
    seed: int = 42,
    threads: int = 1,
    fdr_threshold: float = 0.05,
) -> dict:
    """Run pre-ranked GSEA for degree and betweenness rankings.

    Four local GMT collections are analysed independently:
    GO Biological Process, GO Molecular Function, GO Cellular Component
    and Canonical Pathways. Each collection is tested against both
    rankings, resulting in eight independent GSEA runs.

    Parameters
    ----------
    rankings : dict
        Output of prepare_gsea_rankings(), containing DataFrames under
        the keys 'degree' and 'betweenness'.
    gene_set_files : dict
        Paths to four local GMT files, with keys 'go_bp', 'go_mf',
        'go_cc' and 'pathways'.
    min_size : int, default=15
        Minimum number of ranked genes in a gene set.
    max_size : int, default=500
        Maximum number of ranked genes in a gene set.
    permutation_num : int, default=1000
        Number of gene-set permutations.
    seed : int, default=42
        Random seed for reproducibility.
    threads : int, default=1
        Number of worker threads. One thread is the reproducible default.
    fdr_threshold : float, default=0.05
        FDR threshold used to label significant gene sets.

    Returns
    -------
    dict
        Eight DataFrames, one for each ranking/collection combination.
        Each table contains NES, nominal p-value, FDR, gene set size,
        leading-edge genes and supporting metadata.

    Raises
    ------
    TypeError, ValueError, FileNotFoundError
        If inputs or parameters are invalid.
    RuntimeError
        If a GSEApy analysis fails or returns an unexpected result.
    """
    _validate_gsea_execution_inputs(
        rankings=rankings,
        gene_set_files=gene_set_files,
        min_size=min_size,
        max_size=max_size,
        permutation_num=permutation_num,
        seed=seed,
        threads=threads,
    )

    if (
        isinstance(fdr_threshold, bool)
        or not isinstance(fdr_threshold, (int, float))
    ):
        raise TypeError("fdr_threshold must be numeric.")

    if not 0 < fdr_threshold <= 1:
        raise ValueError("fdr_threshold must be greater than 0 and <= 1.")

    gmt_metadata = {
        collection: _read_gmt_metadata(file_path)
        for collection, file_path in gene_set_files.items()
    }

    all_results = {}

    for ranking_metric in ("degree", "betweenness"):
        ranking = rankings[ranking_metric].copy()

        for collection in ("go_bp", "go_mf", "go_cc", "pathways"):
            analysis_id = f"{ranking_metric}_{collection}"
            gmt_path = gene_set_files[collection]

            logger.info(
                "Running GSEA: ranking=%s, collection=%s.",
                ranking_metric,
                collection,
            )

            try:
                gsea_result = gp.prerank(
                    rnk=ranking,
                    gene_sets=str(gmt_path),
                    min_size=min_size,
                    max_size=max_size,
                    permutation_num=permutation_num,
                    method="permutation",
                    seed=seed,
                    threads=threads,
                    outdir=None,
                    verbose=False,
                )
            except Exception as error:
                raise RuntimeError(
                    f"GSEA failed for analysis '{analysis_id}'."
                ) from error

            if not hasattr(gsea_result, "res2d"):
                raise RuntimeError(
                    f"GSEApy returned no res2d results for '{analysis_id}'."
                )

            all_results[analysis_id] = _normalise_gsea_results(
                raw_results=gsea_result.res2d,
                ranking=ranking,
                gmt_metadata=gmt_metadata[collection],
                analysis_id=analysis_id,
                ranking_metric=ranking_metric,
                collection_label=GSEA_COLLECTIONS[collection],
                fdr_threshold=float(fdr_threshold),
            )

            logger.info(
                "GSEA completed for %s: %d gene sets returned, %d significant.",
                analysis_id,
                len(all_results[analysis_id]),
                int(all_results[analysis_id]["significant"].sum()),
            )

    return all_results
