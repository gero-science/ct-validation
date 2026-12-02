"""Match genetic evidence with clinical trials using semantic similarity."""

from pathlib import Path

import duckdb
import pandas as pd


def _setup_source(
    conn: duckdb.DuckDBPyConnection,
    name: str,
    data: pd.DataFrame | str | Path,
) -> None:
    """Register DataFrame or create view for parquet path."""
    if isinstance(data, pd.DataFrame):
        conn.register(name, data)
    else:
        # A frame registered earlier under this name would hide the view.
        conn.unregister(name)
        # Avoid interpolating file paths into SQL string literals.
        conn.read_parquet(str(data)).create_view(name, replace=True)


def _has_empty_frame(*inputs: pd.DataFrame | str | Path) -> bool:
    """
    True when any input is a zero-row DataFrame, which can match nothing.

    duckdb types the columns of such a frame from pandas (object as NULL, an empty list as
    DOUBLE), and comparing them with string ids can fail, depending on the plan.
    """
    return any(isinstance(data, pd.DataFrame) and len(data) == 0 for data in inputs)


def _empty_matches(
    genetic_evidence: pd.DataFrame | str | Path,
    clinical_trials: pd.DataFrame | str | Path,
) -> pd.DataFrame:
    """Zero-row matches typed like the inputs, so callers can merge them back on the trials."""

    def dtype(data: pd.DataFrame | str | Path, column: str):
        # duckdb returns string columns as object, but float64 and category as they came.
        if not isinstance(data, pd.DataFrame) or column not in data.columns:
            return object
        column_dtype = data[column].dtype
        return object if pd.api.types.is_string_dtype(column_dtype) else column_dtype

    return pd.DataFrame(
        {
            "gene": pd.Series(dtype=dtype(clinical_trials, "gene")),
            "ct_efo_id": pd.Series(dtype=dtype(clinical_trials, "efo_id")),
            "ge_efo_id": pd.Series(dtype=dtype(genetic_evidence, "efo_id")),
            "similarity": pd.Series(dtype="float64"),
            "match_type": pd.Series(dtype=object),
        },
    )


def get_expanded_disease_set(
    efo_ids: set[str] | list[str],
    similarity_pairs: pd.DataFrame | str | Path,
    similarity_threshold: float,
) -> set[str]:
    """
    Expand disease IDs via semantic similarity.

    Returns set of efo_ids: input diseases + similar diseases (similarity >= threshold).
    If threshold >= 1.0, returns only input diseases (no expansion).

    The lookup is expected to be symmetric (see check_similarity_lookup); expansion
    probes a single orientation. Useful for filtering clinical trials to a disease
    neighborhood before validation.
    """
    direct_set = set(efo_ids)

    if similarity_threshold >= 1.0:
        return direct_set

    conn = duckdb.connect()
    _setup_source(conn, "sim", similarity_pairs)
    conn.register("input_diseases", pd.DataFrame({"efo_id": list(direct_set)}))

    # sql — single-direction probe. Correct because the lookup is required to be
    # symmetric (see README data contract); validate once with check_similarity_lookup.
    query = """
        SELECT DISTINCT sim.efo_id_2 AS efo_id
        FROM input_diseases d
        INNER JOIN sim ON d.efo_id = sim.efo_id_1 AND sim.similarity >= $threshold
        WHERE sim.efo_id_2 IS NOT NULL
    """
    expanded = conn.execute(query, {"threshold": similarity_threshold}).fetchall()
    conn.close()

    return direct_set | {row[0] for row in expanded}


def create_matched_pairs_set(
    genetic_evidence: pd.DataFrame | str | Path,
    clinical_trials: pd.DataFrame | str | Path,
    similarity_pairs: pd.DataFrame | str | Path | None,
    similarity_threshold: float,
    gene_universe: set[str] | None = None,
    *,
    con: duckdb.DuckDBPyConnection | None = None,
) -> set[tuple[str, str]]:
    """
    Find (gene, efo_id) pairs in clinical_trials that have matching genetic_evidence.

    Returns CT pairs where at least one GE match exists with similarity >= threshold.
    If similarity_pairs is None, performs exact matching on (gene, efo_id).
    If con is provided, it is reused (caller owns lifecycle).
    """
    if similarity_pairs is not None and _has_empty_frame(
        genetic_evidence, clinical_trials, similarity_pairs
    ):
        return set()

    owned = con is None
    conn = con or duckdb.connect()

    _setup_source(conn, "ge", genetic_evidence)
    _setup_source(conn, "ct", clinical_trials)

    if gene_universe:
        conn.register("gu", pd.DataFrame({"gene": list(gene_universe)}))
        gu_join = "INNER JOIN gu ON ct.gene = gu.gene"
    else:
        gu_join = ""

    if similarity_pairs is not None:
        _setup_source(conn, "sim", similarity_pairs)
        # Evidence goes through the lookup inside the DISTINCT, which duckdb does not
        # currently reorder joins across. In one flat join, a large lookup makes it start from
        # the trial table and fan out every trial row before the other inputs prune it. The
        # semi-join drops evidence genes no trial in the universe has before the fan-out.
        # sql — single-direction probe; correct on the required symmetric lookup
        # (validate once with check_similarity_lookup).
        query = f"""
            SELECT DISTINCT ct.gene, ct.efo_id
            FROM ct
            {gu_join}
            INNER JOIN (
                SELECT DISTINCT ge.gene, sim.efo_id_2 AS efo_id
                FROM ge
                SEMI JOIN (SELECT ct.gene FROM ct {gu_join}) AS trial_genes
                    ON trial_genes.gene = ge.gene
                INNER JOIN sim ON sim.efo_id_1 = ge.efo_id AND sim.similarity >= $threshold
                WHERE ge.gene IS NOT NULL AND ge.efo_id IS NOT NULL
            ) AS reach ON ct.gene = reach.gene AND ct.efo_id = reach.efo_id
            WHERE ct.gene IS NOT NULL AND ct.efo_id IS NOT NULL
        """
        result = conn.execute(query, {"threshold": similarity_threshold}).fetchall()
    else:
        # sql
        query = f"""
            SELECT DISTINCT ct.gene, ct.efo_id
            FROM ct
            {gu_join}
            INNER JOIN ge ON ct.gene = ge.gene AND ct.efo_id = ge.efo_id
            WHERE ct.gene IS NOT NULL AND ct.efo_id IS NOT NULL
              AND ge.gene IS NOT NULL AND ge.efo_id IS NOT NULL
        """
        result = conn.execute(query).fetchall()

    if owned:
        conn.close()

    return set(result)


def create_matched_pairs_df(
    genetic_evidence: pd.DataFrame | str | Path,
    clinical_trials: pd.DataFrame | str | Path,
    similarity_pairs: pd.DataFrame | str | Path | None,
    similarity_threshold: float,
    gene_universe: set[str] | None = None,
    *,
    con: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """
    Return detailed target matches for audit and debugging.

    Columns: gene, ct_efo_id, ge_efo_id, similarity, match_type
    (match_type is ``exact`` when ct_efo_id equals ge_efo_id, else ``similarity``).
    """
    if similarity_pairs is not None and _has_empty_frame(
        genetic_evidence, clinical_trials, similarity_pairs
    ):
        return _empty_matches(genetic_evidence, clinical_trials)

    owned = con is None
    conn = con or duckdb.connect()

    _setup_source(conn, "ge", genetic_evidence)
    _setup_source(conn, "ct", clinical_trials)

    if gene_universe:
        conn.register("gu", pd.DataFrame({"gene": list(gene_universe)}))
        gu_join = "INNER JOIN gu ON ct.gene = gu.gene"
    else:
        gu_join = ""

    if similarity_pairs is not None:
        _setup_source(conn, "sim", similarity_pairs)
        # Evidence first, as in create_matched_pairs_set.
        # sql — single-direction probe; correct on the required symmetric lookup.
        query = f"""
            SELECT DISTINCT
                ct.gene,
                ct.efo_id AS ct_efo_id,
                reach.ge_efo_id,
                reach.similarity,
                CASE WHEN ct.efo_id = reach.ge_efo_id THEN 'exact' ELSE 'similarity' END
                    AS match_type
            FROM ct
            {gu_join}
            INNER JOIN (
                SELECT DISTINCT
                    ge.gene,
                    ge.efo_id AS ge_efo_id,
                    sim.efo_id_2 AS ct_efo_id,
                    sim.similarity
                FROM ge
                SEMI JOIN (SELECT ct.gene FROM ct {gu_join}) AS trial_genes
                    ON trial_genes.gene = ge.gene
                INNER JOIN sim ON sim.efo_id_1 = ge.efo_id AND sim.similarity >= $threshold
                WHERE ge.gene IS NOT NULL AND ge.efo_id IS NOT NULL
            ) AS reach ON ct.gene = reach.gene AND ct.efo_id = reach.ct_efo_id
            WHERE ct.gene IS NOT NULL AND ct.efo_id IS NOT NULL
        """
        df = conn.execute(query, {"threshold": similarity_threshold}).df()
    else:
        query = f"""
            SELECT DISTINCT
                ct.gene,
                ct.efo_id AS ct_efo_id,
                ge.efo_id AS ge_efo_id,
                1.0 AS similarity,
                'exact' AS match_type
            FROM ct
            {gu_join}
            INNER JOIN ge ON ct.gene = ge.gene AND ct.efo_id = ge.efo_id
            WHERE ct.gene IS NOT NULL AND ct.efo_id IS NOT NULL
              AND ge.gene IS NOT NULL AND ge.efo_id IS NOT NULL
        """
        df = conn.execute(query).df()

    if owned:
        conn.close()

    return df.sort_values(["gene", "ct_efo_id", "ge_efo_id"]).reset_index(drop=True)


def check_similarity_lookup(
    similarity_pairs: pd.DataFrame | str | Path,
    *,
    require_diagonal: bool = True,
) -> None:
    """
    Assert a similarity lookup meets the symmetric-matrix contract; raise if not.

    Matching probes a single orientation of each pair (for speed), which is correct
    only when the table is symmetric: every off-diagonal pair ``(a, b)`` must also be
    stored as ``(b, a)``. Only key presence is checked in both orientations, not
    similarity-value equality — the generating cosine metric is symmetric by
    construction. When ``require_diagonal`` is set, every term must additionally have a
    self-similarity row ``(a, a)`` with similarity 1.0, which exact matching relies on.
    Run this once per lookup — after loading it, before a validation loop — so a
    malformed table fails loudly instead of letting matching silently drop half the
    disease neighbourhood.

    Raises:
        ValueError: if the table is not symmetric, or (when ``require_diagonal``) any
            term lacks a self-similarity=1.0 row. The message lists a few offending entries.
    """
    conn = duckdb.connect()
    try:
        _setup_source(conn, "sim", similarity_pairs)

        # sql — off-diagonal pairs whose mirror (b, a) is absent
        asymmetric = conn.execute(
            """
            SELECT a.efo_id_1, a.efo_id_2
            FROM sim a
            ANTI JOIN sim b ON a.efo_id_1 = b.efo_id_2 AND a.efo_id_2 = b.efo_id_1
            WHERE a.efo_id_1 <> a.efo_id_2
            LIMIT 5
            """,
        ).fetchall()
        if asymmetric:
            examples = ", ".join(f"({a}, {b})" for a, b in asymmetric)
            raise ValueError(
                "similarity_lookup is not symmetric: some off-diagonal pairs are missing "
                f"their mirror (b, a), e.g. {examples}. Matching assumes a symmetric table; "
                "store both orientations (or regenerate via scripts/r/create_efo_similarity_matrix.R).",
            )

        if require_diagonal:
            # Exact matching relies on a full self-similarity (a, a, 1.0) row, so a
            # sub-1.0 or absent diagonal is malformed. Checked as two cheap passes — a
            # value predicate inside the anti-join below would drop it off the hash path.
            # sql — terms with no (a, a) row at all
            missing_diagonal = conn.execute(
                """
                SELECT t.efo_id
                FROM (SELECT efo_id_1 AS efo_id FROM sim UNION SELECT efo_id_2 FROM sim) t
                ANTI JOIN sim s ON s.efo_id_1 = t.efo_id AND s.efo_id_2 = t.efo_id
                LIMIT 5
                """,
            ).fetchall()
            # sql — diagonal rows present but below the required self-similarity of 1.0
            weak_diagonal = conn.execute(
                "SELECT efo_id_1 FROM sim WHERE efo_id_1 = efo_id_2 AND similarity < 1.0 LIMIT 5",
            ).fetchall()
            bad_diagonal = missing_diagonal + weak_diagonal
            if bad_diagonal:
                examples = ", ".join(str(row[0]) for row in bad_diagonal)
                raise ValueError(
                    "similarity_lookup is missing diagonal self-similarity=1.0 rows for some "
                    f"terms, which exact matching relies on, e.g. {examples}.",
                )
    finally:
        conn.close()
