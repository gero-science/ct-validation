"""Tests for the optional clinical_trials `indication` column of validate()."""

import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from ct_validation import MissingOngoingWarning, UnmatchableDiseaseWarning, validate

_TRANSITIONS = [(1, 2), (2, 3)]
_BOOT_COLS = ["rr_boot_ci_lower", "rr_boot_ci_upper", "or_boot_ci_lower", "or_boot_ci_upper"]


def _ct(rows, columns=("gene", "indication", "efo_id", "max_phase", "is_ongoing")):
    return pd.DataFrame(rows, columns=list(columns))


def _targets(*pairs):
    return pd.DataFrame(pairs, columns=["gene", "efo_id"])


def _lookup(*ids, extra=()):
    """Lookup with the diagonal for every id, plus symmetric off-diagonal (a, b, sim) rows."""
    rows = [(i, i, 1.0) for i in ids]
    rows += [r for a, b, s in extra for r in ((a, b, s), (b, a, s))]
    return pd.DataFrame(rows, columns=["efo_id_1", "efo_id_2", "similarity"])


def _run(ct, targets, **kwargs):
    kwargs.setdefault("phase_transitions", _TRANSITIONS)
    kwargs.setdefault("similarity_threshold", 0.8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return validate(clinical_trials=ct, targets=targets, **kwargs)


def _run_recording(ct, targets, **kwargs):
    kwargs.setdefault("phase_transitions", _TRANSITIONS)
    kwargs.setdefault("similarity_threshold", 0.8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = validate(clinical_trials=ct, targets=targets, **kwargs)
    return result, [w for w in caught if issubclass(w.category, UnmatchableDiseaseWarning)]


def _counts(enrichment):
    """(n_yes, n_no, x_yes, x_no) per transition."""
    return list(enrichment[["n_yes", "n_no", "x_yes", "x_no"]].itertuples(index=False, name=None))


_BREAST = [
    ("G1", "breast", "M1", 3, False),
    ("G1", "breast", "H1", 3, False),
    ("G2", "lung", "M2", 1, False),
]


def test_rows_sharing_gene_and_indication_count_once_in_yes_group():
    enrichment = _run(_ct(_BREAST), _targets(("G1", "M1")))

    assert _counts(enrichment) == [(1, 1, 1, 0), (1, 0, 1, 0)]


def test_rows_sharing_gene_and_indication_count_once_in_no_group():
    ct = _ct(
        [
            ("G1", "breast", "M1", 2, False),
            ("G1", "breast", "H1", 2, False),
            ("G2", "lung", "M2", 2, False),
            ("G3", "colon", "M3", 2, False),
        ],
    )

    enrichment = _run(ct, _targets(("G3", "M3")))

    assert _counts(enrichment)[0] == (1, 2, 1, 2)


def test_pair_is_yes_when_only_one_of_its_ids_matches_exactly():
    _, trials = _run(_ct(_BREAST), _targets(("G1", "M1")), return_trials=True)

    assert trials.set_index("gene")["has_genetic_evidence"].to_dict() == {"G1": True, "G2": False}


def test_pair_is_yes_when_one_id_matches_via_similarity_and_other_matches_nothing():
    ct = _ct(
        [
            ("G1", "x", "B1", 2, False),
            ("G1", "x", "C1", 2, False),
            ("G2", "y", "D1", 2, False),
        ],
    )
    lookup = _lookup("A1", "B1", "C1", "D1", extra=[("A1", "B1", 0.9), ("A1", "D1", 0.5)])

    enrichment = _run(ct, _targets(("G1", "A1"), ("G2", "A1")), similarity_lookup=lookup)

    assert _counts(enrichment)[0] == (1, 1, 1, 1)


def _one_pair(*phase_ongoing):
    return _ct(
        [("G1", "ind", f"M{i}", p, o) for i, (p, o) in enumerate(phase_ongoing)]
        + [("G2", "other", "M9", 1, False)],
    )


_ONGOING_CASES = [
    pytest.param([(2, True), (1, False)], True, id="top-ongoing-lower-concluded"),
    pytest.param([(2, False), (1, True)], False, id="top-concluded-lower-ongoing"),
    pytest.param([(2, False), (2, True)], False, id="two-top-one-concluded"),
    pytest.param([(2, True), (2, True)], True, id="two-top-both-ongoing"),
]


@pytest.mark.parametrize(("rows", "ongoing"), _ONGOING_CASES)
def test_pair_is_ongoing_unless_a_row_at_its_top_phase_concluded(rows, ongoing):
    _, trials = _run(_one_pair(*rows), _targets(("G9", "M9")), return_trials=True)

    assert trials.set_index("gene").loc["G1", "is_ongoing"] == ongoing


@pytest.mark.parametrize(("rows", "ongoing"), _ONGOING_CASES)
def test_ongoing_pair_is_censored_from_transitions_it_has_not_completed(rows, ongoing):
    enrichment = _run(_one_pair(*rows), _targets(("G9", "M9")))

    n_no = enrichment["n_no"].tolist()
    assert n_no == [2, 0 if ongoing else 1]


@pytest.mark.parametrize(("rows", "ongoing"), _ONGOING_CASES)
def test_pair_that_reached_phase_to_is_never_censored(rows, ongoing):
    enrichment = _run(_one_pair(*rows), _targets(("G9", "M9")), phase_transitions=[(1, 2)])

    assert _counts(enrichment) == [(0, 2, 0, 1)]


def test_pair_max_phase_is_highest_over_its_rows():
    ct = _ct([("G1", "ind", "M1", 1, False), ("G1", "ind", "H1", 3, False)])

    enrichment, trials = _run(ct, _targets(("G9", "M9")), return_trials=True)

    assert trials["max_phase"].tolist() == [3]
    assert _counts(enrichment)[1] == (0, 1, 0, 1)


def test_dropping_the_column_counts_rows_again():
    targets = _targets(("G1", "M1"), ("G1", "H1"))

    without = _run(_ct(_BREAST).drop(columns="indication"), targets)
    with_column = _run(_ct(_BREAST), targets)

    assert (_counts(without)[0], _counts(with_column)[0]) == ((2, 1, 2, 0), (1, 1, 1, 0))


def _fixture_trials(clinical_trials_df):
    return clinical_trials_df.assign(
        is_ongoing=[True, False, False, True, False, False, True, False, False, True],
    )


def test_unique_indication_per_row_matches_no_column(
    clinical_trials_df,
    genetic_evidence_df,
    similarity_lookup_df,
):
    plain = _fixture_trials(clinical_trials_df)
    # Labels fall as efo_id rises, so sorting on the indication would reorder the matches.
    labelled = plain.assign(indication=[f"ind{9 - i}" for i in range(len(plain))])
    kwargs = {
        "similarity_lookup": similarity_lookup_df,
        "return_trials": True,
        "return_matched_pairs": True,
    }

    e_plain, _, m_plain = _run(plain, genetic_evidence_df, **kwargs)
    e_labelled, _, m_labelled = _run(labelled, genetic_evidence_df, **kwargs)

    pd.testing.assert_frame_equal(e_plain, e_labelled, check_exact=True)
    # Unsorted: the indication is added without reordering the matches.
    pd.testing.assert_frame_equal(m_plain, m_labelled[m_plain.columns], check_exact=True)


def test_unique_indication_per_row_keeps_trials_rows(clinical_trials_df, genetic_evidence_df):
    plain = _fixture_trials(clinical_trials_df)
    labelled = plain.assign(indication=[f"ind{i}" for i in range(len(plain))])

    _, t_plain = _run(plain, genetic_evidence_df, return_trials=True)
    _, t_labelled = _run(labelled, genetic_evidence_df, return_trials=True)

    assert t_labelled["has_genetic_evidence"].tolist() == t_plain["has_genetic_evidence"].tolist()


_NULL_ROWS = [
    ("G1", "breast", "M1", 2, False),
    ("G1", "breast", "H1", 2, False),
    ("G1", None, "M5", 2, False),
    ("G1", None, "H5", 2, False),
]


def test_null_indication_rows_are_pairs_of_their_own():
    enrichment = _run(_ct(_NULL_ROWS), _targets(("G9", "M9")))

    assert _counts(enrichment)[0] == (0, 3, 0, 3)


@pytest.mark.parametrize("null", [None, np.nan], ids=["None", "NaN"])
def test_all_null_indication_column_matches_no_column(
    null,
    clinical_trials_df,
    genetic_evidence_df,
    similarity_lookup_df,
):
    plain = _fixture_trials(clinical_trials_df)
    nulls = plain.assign(indication=pd.Series([null] * len(plain), dtype=object))

    # efo_id clusters too: a row that is its own pair keeps its id.
    kwargs = {
        "similarity_lookup": similarity_lookup_df,
        "cluster_col": "efo_id",
        "bootstrap_replicates": 200,
    }

    pd.testing.assert_frame_equal(
        _run(nulls, genetic_evidence_df, **kwargs),
        _run(plain, genetic_evidence_df, **kwargs),
        check_exact=True,
    )


def test_null_indication_row_with_unmatchable_id_is_dropped_alone():
    ct = _ct(
        [
            ("G1", None, "M1", 2, False),
            ("G1", None, "H1", 2, False),
            ("G2", "lung", "M2", 2, False),
        ],
    )

    enrichment, caught = _run_recording(
        ct,
        _targets(("G2", "M2")),
        similarity_lookup=_lookup("M1", "M2"),
    )

    assert _counts(enrichment)[0] == (1, 1, 1, 1)
    assert "1 of 3 pairs" in str(caught[0].message)


def test_repeated_gene_indication_efo_id_raises():
    ct = _ct([("G1", "breast", "M1", 2, False), ("G1", "breast", "M1", 3, False)])

    with pytest.raises(ValueError, match="duplicate"):
        _run(ct, _targets(("G1", "M1")))


def test_same_gene_and_efo_id_under_two_indications_counts_as_two_pairs():
    ct = _ct([("G1", "breast", "M1", 2, False), ("G1", "carcinoma", "M1", 2, False)])

    enrichment = _run(ct, _targets(("G1", "M1")))

    assert _counts(enrichment)[0] == (2, 0, 2, 0)


_PRIORITIZED_ROWS = [
    ("G1", "breast", "M1", 2, False),
    ("G1", "breast", "H1", 2, False),
    ("G3", "colon", "M3", 2, False),
    ("G3", "colon", "H3", 2, False),
    ("G4", "lung", "M4", 2, False),
]


def test_pair_with_baseline_support_on_any_id_leaves_no_group():
    enrichment = _run(
        _ct(_PRIORITIZED_ROWS),
        _targets(("G9", "M9")),
        baseline_evidence=_targets(("G1", "H1")),
    )

    assert _counts(enrichment)[0] == (0, 2, 0, 2)


def test_pair_with_target_and_baseline_stays_yes():
    enrichment = _run(
        _ct(_PRIORITIZED_ROWS),
        _targets(("G3", "M3")),
        baseline_evidence=_targets(("G1", "H1"), ("G3", "H3")),
    )

    assert _counts(enrichment)[0] == (1, 1, 1, 1)


_UNMATCHABLE_ROWS = [
    ("G1", "x", "M1", 1, False),
    ("G1", "x", "H1", 3, False),
    ("G3", "z", "M3", 2, False),
]


def test_pair_with_one_matchable_id_is_kept_with_phase_over_all_rows_and_no_warning():
    enrichment, caught = _run_recording(
        _ct(_UNMATCHABLE_ROWS),
        _targets(("G3", "M3")),
        similarity_lookup=_lookup("M1", "M3"),
    )

    assert _counts(enrichment) == [(1, 1, 1, 1), (1, 1, 0, 1)]
    assert caught == []


def test_pair_with_no_matchable_id_is_left_out_with_a_pair_count_warning():
    ct = _ct(
        _UNMATCHABLE_ROWS + [("G2", "y", "H2", 2, False), ("G2", "y", "H3", 2, False)],
    )

    enrichment, caught = _run_recording(
        ct,
        _targets(("G3", "M3")),
        similarity_lookup=_lookup("M1", "M3"),
    )

    assert _counts(enrichment) == [(1, 1, 1, 1), (1, 1, 0, 1)]
    assert len(caught) == 1
    assert "1 of 3 pairs" in str(caught[0].message)


_CLUSTER_ROWS = [
    ("G1", "breast", "M1", 3, False),
    ("G1", "breast", "H1", 3, False),
    ("G2", "lung", "M2", 1, False),
    ("G3", "colon", "M3", 3, False),
    ("G4", "skin", "M4", 1, False),
    ("G5", "eye", "M5", 3, False),
    ("G6", "ear", "M6", 2, False),
]


def test_cluster_col_varying_within_a_pair_raises():
    ct = _ct(_CLUSTER_ROWS).assign(cluster=["a", "b", "a", "a", "b", "b", "a"])

    with pytest.raises(ValueError, match="cluster_col"):
        _run(ct, _targets(("G1", "M1")), cluster_col="cluster", bootstrap_replicates=200)


def test_gene_cluster_col_adds_bootstrap_columns_and_keeps_point_estimates():
    targets = _targets(("G1", "M1"), ("G3", "M3"))
    kwargs = {"bootstrap_replicates": 200, "phase_transitions": [(1, 2)]}

    plain = _run(_ct(_CLUSTER_ROWS), targets, **kwargs)
    clustered = _run(_ct(_CLUSTER_ROWS), targets, cluster_col="gene", **kwargs)

    assert set(_BOOT_COLS) <= set(clustered.columns)
    pd.testing.assert_frame_equal(plain, clustered[plain.columns])


_TRIAL_ROWS = [
    ("G1", "breast", "M1", 3, False),
    ("G1", "breast", "H1", 3, False),
    ("G2", None, "M2", 2, False),
    ("G3", "colon", "M3", 1, False),
]


def test_trials_has_one_row_per_counted_pair_with_documented_columns():
    _, trials = _run(_ct(_TRIAL_ROWS), _targets(("G1", "M1")), return_trials=True)

    assert len(trials) == 3
    assert set(trials.columns) == {
        "gene",
        "indication",
        "efo_id",
        "max_phase",
        "is_ongoing",
        "has_genetic_evidence",
    }


def test_trials_efo_id_is_empty_only_for_pairs_of_several_rows():
    _, trials = _run(_ct(_TRIAL_ROWS), _targets(("G1", "M1")), return_trials=True)

    by_gene = trials.set_index("gene")["efo_id"]
    assert by_gene.isna().to_dict() == {"G1": True, "G2": False, "G3": False}
    assert by_gene[["G2", "G3"]].tolist() == ["M2", "M3"]


def test_trials_flags_genetic_evidence_per_pair():
    _, trials = _run(_ct(_TRIAL_ROWS), _targets(("G1", "M1")), return_trials=True)

    assert trials["has_genetic_evidence"].tolist() == [True, False, False]


def test_matched_pairs_names_the_indication_of_each_match():
    ct = _ct([("G1", "breast", "M1", 2, False), ("G1", "carcinoma", "M1", 2, False)])

    _, matched = _run(ct, _targets(("G1", "M1")), return_matched_pairs=True)

    assert sorted(matched["indication"]) == ["breast", "carcinoma"]


def test_matched_pairs_has_indication_column_only_with_the_column():
    kwargs = {"return_matched_pairs": True}

    _, with_column = _run(_ct(_BREAST), _targets(("G1", "M1")), **kwargs)
    _, without = _run(_ct(_BREAST).drop(columns="indication"), _targets(("G1", "M1")), **kwargs)

    assert ("indication" in with_column.columns, "indication" in without.columns) == (True, False)


def test_batch_results_equal_single_calls():
    ct = _ct(_BREAST + [("G3", "colon", "M3", 2, False)])
    t1, t2 = _targets(("G1", "M1")), _targets(("G3", "M3"), ("G1", "H1"))
    kwargs = {"return_trials": True, "return_matched_pairs": True}

    batch = _run(ct, [t1, t2], **kwargs)

    for got, target in zip(batch, [t1, t2]):
        expected = _run(ct, target, **kwargs)
        for g, e in zip(got, expected):
            pd.testing.assert_frame_equal(g, e, check_exact=True)


_DTYPE_ROWS = [
    ("G1", "breast", "M1", 3, False),
    ("G1", "breast", "H1", 3, False),
    ("G2", "lung", "M2", 1, False),
    ("G3", None, "M3", 2, False),
    ("G4", "colon", "M4", 2, False),
    ("G4", "colon", "H4", 2, False),
]
_DTYPE_IDS = ("M1", "H1", "M2", "M3", "M4", "H4")
_CT_COLS = ["gene", "efo_id", "indication"]

_STRING_DTYPES = [
    pytest.param("string[pyarrow]", id="string[pyarrow]"),
    pytest.param(pd.ArrowDtype(pa.string()), id="ArrowDtype-string"),
    pytest.param(
        "str",
        id="pandas3-str",
        marks=pytest.mark.skipif(
            int(pd.__version__.split(".")[0]) < 3,
            reason="default str dtype needs pandas >= 3",
        ),
    ),
]
_CATEGORICAL_DTYPES = [
    pytest.param("category", id="categorical"),
    pytest.param(pd.ArrowDtype(pa.dictionary(pa.int8(), pa.string())), id="arrow-dictionary"),
]


def _dtype_reference():
    ct = _ct(_DTYPE_ROWS).astype(dict.fromkeys(_CT_COLS, object))
    targets = _targets(("G1", "M1"), ("G3", "M3")).astype(object)
    lookup = _lookup(*_DTYPE_IDS).astype({"efo_id_1": object, "efo_id_2": object})
    return ct, targets, lookup


def _as_objects(matched):
    """Matched pairs with every id column as object and nulls as None."""
    return matched.astype(object).where(matched.notna(), None)


@pytest.mark.parametrize("dtype", _STRING_DTYPES)
def test_string_dtypes_give_same_enrichment_and_matches_as_object(dtype):
    ct, targets, lookup = _dtype_reference()
    expected, expected_matched = _run(
        ct, targets, similarity_lookup=lookup, return_matched_pairs=True
    )

    got, matched = _run(
        ct.astype(dict.fromkeys(_CT_COLS, dtype)),
        targets.astype(dtype),
        similarity_lookup=lookup.astype({"efo_id_1": dtype, "efo_id_2": dtype}),
        return_matched_pairs=True,
    )

    pd.testing.assert_frame_equal(got, expected, check_exact=True)
    pd.testing.assert_frame_equal(_as_objects(matched), _as_objects(expected_matched))


@pytest.mark.parametrize("dtype", _CATEGORICAL_DTYPES)
def test_categorical_dtypes_give_same_enrichment_and_matches_as_object(dtype):
    ct, targets, lookup = _dtype_reference()
    expected, expected_matched = _run(
        ct, targets, similarity_lookup=lookup, return_matched_pairs=True
    )

    got, matched = _run(
        ct.astype(dict.fromkeys(_CT_COLS, dtype)),
        targets,
        similarity_lookup=lookup,
        return_matched_pairs=True,
    )

    pd.testing.assert_frame_equal(got, expected, check_exact=True)
    pd.testing.assert_frame_equal(_as_objects(matched), _as_objects(expected_matched))


@pytest.mark.parametrize("dtype", _CATEGORICAL_DTYPES)
def test_matched_pairs_keep_the_key_dtypes_of_the_run_without_the_column(dtype):
    ct, targets, lookup = _dtype_reference()
    ct = ct.astype(dict.fromkeys(_CT_COLS, dtype))
    kwargs = {"similarity_lookup": lookup, "return_matched_pairs": True}

    _, named = _run(ct, targets, **kwargs)
    _, plain = _run(ct.drop(columns="indication"), targets, **kwargs)

    keys = ["gene", "ct_efo_id"]
    assert named[keys].dtypes.tolist() == plain[keys].dtypes.tolist()


def test_matched_pairs_with_arrow_dictionary_indication_null_on_a_matching_row():
    dtype = pd.ArrowDtype(pa.dictionary(pa.int8(), pa.string()))
    ct = _ct([("G1", None, "M1", 2, False), ("G2", "lung", "M2", 2, False)])

    _, matched = _run(
        ct.astype({"indication": dtype}), _targets(("G1", "M1")), return_matched_pairs=True
    )

    assert matched[["gene", "ct_efo_id"]].values.tolist() == [["G1", "M1"]]
    assert matched["indication"].isna().tolist() == [True]


def test_cluster_col_efo_id_resamples_single_id_pairs_as_without_the_column():
    ct = _ct([(f"G{i}", f"ind{i}", f"M{i % 4}", 1 + i % 3, False) for i in range(12)])
    targets = _targets(*[(f"G{i}", f"M{i % 4}") for i in range(0, 12, 2)])
    kwargs = {"cluster_col": "efo_id", "bootstrap_replicates": 200, "phase_transitions": [(1, 2)]}

    labelled = _run(ct, targets, **kwargs)
    plain = _run(ct.drop(columns="indication"), targets, **kwargs)

    assert labelled[_BOOT_COLS].notna().all(axis=None)
    pd.testing.assert_frame_equal(labelled, plain, check_exact=True)


def test_cluster_col_efo_id_raises_for_a_pair_of_several_ids():
    with pytest.raises(ValueError, match="cluster_col"):
        _run(_ct(_BREAST), _targets(("G1", "M1")), cluster_col="efo_id", bootstrap_replicates=200)


def test_matched_pairs_keep_matches_of_rows_dropped_at_load_as_without_the_column():
    ct = _ct(
        [
            ("G1", "breast", "M1", 2, False),
            ("G2", "lung", "M2", None, False),
            ("G3", "colon", "M3", 1, False),
        ],
    )
    targets = _targets(("G1", "M1"), ("G2", "M2"))
    kwargs = {"return_matched_pairs": True}

    _, plain = _run(ct.drop(columns="indication"), targets, **kwargs)
    _, named = _run(ct, targets, **kwargs)

    keys = ["gene", "ct_efo_id", "ge_efo_id"]
    assert set(map(tuple, named[keys].values)) == set(map(tuple, plain[keys].values))
    assert named.set_index("gene")["indication"].isna().to_dict() == {"G1": False, "G2": True}


def test_pairs_of_genes_outside_gene_universe_disappear_entirely():
    ct = _ct(
        [
            ("G1", "breast", "M1", 3, False),
            ("G1", "breast", "H1", 3, False),
            ("G2", "lung", "M2", 3, False),
            ("G2", "lung", "H2", 3, False),
            ("G3", "colon", "M3", 1, False),
        ],
    )

    enrichment, trials = _run(
        ct,
        _targets(("G1", "M1"), ("G2", "M2")),
        gene_universe={"G1", "G3"},
        return_trials=True,
    )

    assert trials["gene"].tolist() == ["G1", "G3"]
    assert _counts(enrichment) == [(1, 1, 1, 0), (1, 0, 1, 0)]


def test_without_is_ongoing_pairs_count_once_nothing_is_censored_and_warning_is_issued():
    ct = _ct(_BREAST).drop(columns="is_ongoing")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        enrichment = validate(
            clinical_trials=ct,
            targets=_targets(("G1", "M1")),
            phase_transitions=_TRANSITIONS,
        )

    assert _counts(enrichment) == [(1, 1, 1, 0), (1, 0, 1, 0)]
    assert any(w.category is MissingOngoingWarning for w in caught)


def test_without_is_ongoing_a_pair_below_phase_to_counts_as_failure():
    ct = _ct([("G1", "breast", "M1", 2, False), ("G2", "lung", "M2", 1, False)])

    enrichment = _run(ct.drop(columns="is_ongoing"), _targets(("G9", "M9")))

    assert _counts(enrichment)[1] == (0, 1, 0, 0)
