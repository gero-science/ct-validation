"""Tests for EFO loading and obsolete-id remapping."""

import pandas as pd
import pytest

from ct_validation.efo import efo_for_remap, load_efo, remap_efo_ids, to_curie

OBO = """\
format-version: 1.2
data-version: http://www.ebi.ac.uk/efo/releases/v3.90.0/efo.owl

[Term]
id: efo:EFO_0000001
name: live efo

[Term]
id: MONDO:0000001
name: live mondo

[Term]
id: Orphanet:1
name: live orphanet

[Term]
id: efo:EFO_0000010
name: obsolete to mondo by purl
is_obsolete: true
replaced_by: http://purl.obolibrary.org/obo/MONDO_0000001

[Term]
id: efo:EFO_0000011
name: obsolete to efo by iri
is_obsolete: true
replaced_by: http://www.ebi.ac.uk/efo/EFO_0000001

[Term]
id: efo:EFO_0000012
name: obsolete to orphanet by iri
is_obsolete: true
replaced_by: http://www.orpha.net/ORDO/Orphanet_1

[Term]
id: efo:EFO_0000013
name: start of a chain
is_obsolete: true
replaced_by: efo:EFO_0000010

[Term]
id: efo:EFO_0000020
name: consider only
is_obsolete: true
consider: MONDO:0000001

[Term]
id: efo:EFO_0000021
name: no replacement
is_obsolete: true

[Term]
id: efo:EFO_0000022
name: split
is_obsolete: true
replaced_by: MONDO:0000001
replaced_by: Orphanet:1

[Term]
id: efo:EFO_0000023
name: cycle a
is_obsolete: true
replaced_by: efo:EFO_0000024

[Term]
id: efo:EFO_0000024
name: cycle b
is_obsolete: true
replaced_by: efo:EFO_0000023

[Term]
id: efo:EFO_0000025
name: chain to a dead end
is_obsolete: true
replaced_by: efo:EFO_0000021

[Term]
id: efo:EFO_0000026
name: split with one live successor
is_obsolete: true
replaced_by: MONDO:0000001
replaced_by: MONDO:9999999

[Term]
id: efo:EFO_0000027
name: one successor spelled twice
is_obsolete: true
replaced_by: http://purl.obolibrary.org/obo/MONDO_0000001
replaced_by: MONDO:0000001

[Term]
id: efo:EFO_0000028
name: chain through a split with one live successor
is_obsolete: true
replaced_by: efo:EFO_0000026

[Typedef]
id: efo:EFO_9999999
name: a relation, not a term
"""


@pytest.fixture
def efo(tmp_path):
    path = tmp_path / "efo.obo"
    path.write_text(OBO)
    return load_efo(path)


@pytest.mark.parametrize(
    ("term", "expected"),
    [
        ("efo:EFO_0000094", "EFO:0000094"),
        ("http://www.ebi.ac.uk/efo/EFO_0000094", "EFO:0000094"),
        ("http://purl.obolibrary.org/obo/MONDO_0000001", "MONDO:0000001"),
        ("http://www.orpha.net/ORDO/Orphanet_1", "Orphanet:1"),
        ("MONDO:0000001", "MONDO:0000001"),
    ],
)
def test_to_curie(term, expected):
    assert to_curie(term) == expected


def test_live_terms_and_version(efo):
    assert efo.version == "3.90.0"
    assert efo.live == {"EFO:0000001", "MONDO:0000001", "Orphanet:1"}
    assert efo.labels["EFO:0000001"] == "live efo"


def test_replacements_follow_chains(efo):
    assert efo.replacements == {
        "EFO:0000010": "MONDO:0000001",
        "EFO:0000011": "EFO:0000001",
        "EFO:0000012": "Orphanet:1",
        "EFO:0000013": "MONDO:0000001",
        "EFO:0000026": "MONDO:0000001",
        "EFO:0000027": "MONDO:0000001",
        "EFO:0000028": "MONDO:0000001",
    }


def test_unresolved(efo):
    """`consider` only, no replacement, a split into live terms, a cycle and a dead end."""
    assert efo.unresolved == {
        "EFO:0000020",
        "EFO:0000021",
        "EFO:0000022",
        "EFO:0000023",
        "EFO:0000024",
        "EFO:0000025",
    }


def test_remap_efo_ids(efo):
    df = pd.DataFrame(
        {
            "gene": ["A", "B", "C", "D", "E"],
            "efo_id": ["EFO:0000001", "EFO:0000013", "EFO:0000020", "HP:0000001", None],
            "efo_term": ["live efo", "old name", "old name", "outside efo", None],
        },
    )
    out = remap_efo_ids(df, efo, label_column="efo_term")
    assert out["gene"].tolist() == ["A", "B", "D", "E"]
    assert out["efo_id"].tolist()[:3] == ["EFO:0000001", "MONDO:0000001", "HP:0000001"]
    assert out["efo_term"].tolist()[:3] == ["live efo", "live mondo", "outside efo"]
    # A missing id stays missing: None in pandas 2, NaN in pandas 3
    assert out[["efo_id", "efo_term"]].iloc[3].isna().all()
    # The input is not modified
    assert df["efo_id"].iloc[1] == "EFO:0000013"


OBO_EQUIVALENTS = """\
format-version: 1.2

[Term]
id: MONDO:0000002
name: rare disease
xref: Orphanet:2 {source="MONDO:equivalentTo"}
xref: HP:0000002 {source="MONDO:otherHierarchy"}
xref: DOID:1
xref: Orphanet:5 {source="MONDO:equivalentObsolete"}
xref: Orphanet:6 {source="MONDO:equivalentTo", source="MONDO:relatedTo"}

[Term]
id: MONDO:0000003
name: one of two naming the same id
xref: Orphanet:3 {source="MONDO:equivalentTo", source="Orphanet:3/e"}

[Term]
id: MONDO:0000004
name: other of two naming the same id
xref: Orphanet:3 {source="MONDO:equivalentTo"}

[Term]
id: MONDO:0000005
name: names a live and an obsolete term as its equivalents
xref: MONDO:0000002 {source="MONDO:equivalentTo"}
xref: EFO:0000030 {source="MONDO:equivalentTo"}

[Term]
id: efo:EFO_0000030
name: obsolete term naming an equivalent
is_obsolete: true
replaced_by: MONDO:0000002
xref: Orphanet:4 {source="MONDO:equivalentTo"}
"""


@pytest.fixture
def efo_equivalents(tmp_path):
    path = tmp_path / "efo.obo"
    path.write_text(OBO_EQUIVALENTS)
    return load_efo(path)


def test_aliases_need_one_live_term_and_an_equivalence(efo_equivalents):
    """Not another or a mixed annotation, an id named by two terms, a live or obsolete term
    itself, or an id named only by an obsolete term."""
    assert efo_equivalents.aliases == {"Orphanet:2": "MONDO:0000002"}


def test_remap_efo_ids_maps_equivalent_ids(efo_equivalents):
    df = pd.DataFrame(
        {
            "gene": ["A", "B", "C", "D", "E"],
            "efo_id": ["Orphanet:2", "Orphanet:3", "HP:0000002", "EFO:0000030", "MONDO:0000002"],
            "efo_term": ["orpha name", "orpha name", "hp name", "old name", "rare disease"],
        },
    )
    out = remap_efo_ids(df, efo_equivalents, label_column="efo_term")
    assert out["efo_id"].tolist() == [
        "MONDO:0000002",
        "Orphanet:3",
        "HP:0000002",
        "MONDO:0000002",
        "MONDO:0000002",
    ]
    assert out["efo_term"].tolist() == [
        "rare disease",
        "orpha name",
        "hp name",
        "rare disease",
        "rare disease",
    ]


def test_efo_for_remap(tmp_path):
    path = tmp_path / "efo.obo"
    path.write_text(OBO)
    assert efo_for_remap({"efo_ontology": str(path)}) is None
    assert efo_for_remap({"efo_ontology": str(path), "efo_remap_obsolete": False}) is None
    assert (
        efo_for_remap({"efo_ontology": str(path), "efo_remap_obsolete": True}).version == "3.90.0"
    )


OBO_PARENTS = """\
format-version: 1.2

[Term]
id: MONDO:0000010
name: root

[Term]
id: MONDO:0000011
name: several parents
is_a: MONDO:0000010
is_a: Orphanet:10
relationship: part_of MONDO:0000012

[Term]
id: MONDO:0000012
name: qualified and IRI parents
is_a: MONDO:0000010 {source="DOID:1"} ! root
is_a: http://www.orpha.net/ORDO/Orphanet_10

[Term]
id: MONDO:0000013
name: obsolete with a parent
is_obsolete: true
is_a: MONDO:0000010

[Term]
id: Orphanet:10
name: only a relationship
relationship: part_of MONDO:0000010
"""


@pytest.fixture
def efo_parents(tmp_path):
    path = tmp_path / "efo.obo"
    path.write_text(OBO_PARENTS)
    return load_efo(path).parents


def test_parents_are_the_is_a_terms_as_curies(efo_parents):
    assert efo_parents["MONDO:0000011"] == {"MONDO:0000010", "Orphanet:10"}


def test_parents_ignore_qualifiers_and_labels_and_normalise_iris(efo_parents):
    assert efo_parents["MONDO:0000012"] == {"MONDO:0000010", "Orphanet:10"}


def test_obsolete_terms_and_terms_without_is_a_have_no_parents(efo_parents):
    assert set(efo_parents) == {"MONDO:0000011", "MONDO:0000012"}
