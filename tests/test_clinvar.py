"""Tests for the ClinVar gene-disease parser."""

import pandas as pd

from ct_validation.efo import load_efo

OBO = """\
format-version: 1.2
data-version: http://www.ebi.ac.uk/efo/releases/v3.90.0/efo.owl

[Term]
id: MONDO:0000001
name: live one

[Term]
id: MONDO:0000002
name: live two

[Term]
id: MONDO:0000003
name: live three
xref: Orphanet:99 {source="MONDO:equivalentTo"}
"""

VCF_HEADER = """\
##fileformat=VCFv4.1
##contig=<ID=1>
##INFO=<ID=CLNSIG,Number=.,Type=String,Description="sig">
##INFO=<ID=CLNREVSTAT,Number=.,Type=String,Description="review">
##INFO=<ID=CLNDN,Number=.,Type=String,Description="conditions">
##INFO=<ID=CLNDISDB,Number=.,Type=String,Description="ids">
##INFO=<ID=GENEINFO,Number=.,Type=String,Description="gene">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO
"""


def _parse(clinvar, tmp_path, records) -> pd.DataFrame:
    """Parse VCF records given as (gene, CLNDN, CLNDISDB) with EFO tier 1 and no OLS.

    `gene` is a symbol (id 1) or a full GENEINFO value such as "GENEA:1|GENEB:2".
    """
    lines = [
        f"1\t{pos}\t{pos}\tA\tT\t.\t.\t"
        f"CLNSIG=Pathogenic;CLNREVSTAT=criteria_provided,_multiple_submitters,_no_conflicts;"
        f"CLNDN={dn};CLNDISDB={disdb};GENEINFO={gene if ':' in gene else f'{gene}:1'}"
        for pos, (gene, dn, disdb) in enumerate(records, start=1)
    ]
    vcf = tmp_path / "clinvar.vcf"
    vcf.write_text(VCF_HEADER + "\n".join(lines) + "\n")
    obo = tmp_path / "efo.obo"
    obo.write_text(OBO)
    mapping = tmp_path / "mapping.tsv"
    mapping.write_text("curie_id\tmapped_curie\n")
    return clinvar.parse_clinvar(
        vcf,
        obo,
        mapping,
        mapping,
        tmp_path / "out.parquet",
        skip_ols=True,
        efo=load_efo(obo),
    )


def _pairs(df) -> set[tuple[str, str]]:
    return set(zip(df["gene"], df["efo_id"], strict=True))


def test_each_condition_maps_to_its_own_ids(clinvar, tmp_path):
    result = _parse(
        clinvar,
        tmp_path,
        [
            (
                "GENEA",
                "Disease_one|Disease_two",
                "MONDO:MONDO:0000001,MedGen:C1|MONDO:MONDO:0000002,MedGen:C2",
            ),
            ("GENEB", "Disease_two", "MONDO:MONDO:0000002,MedGen:C2"),
        ],
    )

    assert _pairs(result) == {
        ("GENEA", "MONDO:0000001"),
        ("GENEA", "MONDO:0000002"),
        ("GENEB", "MONDO:0000002"),
    }


def test_condition_without_usable_id_gets_nothing_from_a_neighbour(clinvar, tmp_path):
    result = _parse(
        clinvar,
        tmp_path,
        [
            ("GENEA", "Disease_a|Disease_b", "MONDO:MONDO:0000001,MedGen:C1|MedGen:C2"),
            ("GENEB", "Disease_b", "MedGen:C2"),
        ],
    )

    assert _pairs(result) == {("GENEA", "MONDO:0000001")}


def test_equivalent_id_is_rewritten_to_the_live_term(clinvar, tmp_path):
    result = _parse(clinvar, tmp_path, [("GENEA", "Disease_o", "Orphanet:99")])

    assert _pairs(result) == {("GENEA", "MONDO:0000003")}


def test_segment_count_mismatch_gives_no_pairs_and_does_not_fail(clinvar, tmp_path):
    result = _parse(
        clinvar,
        tmp_path,
        [
            ("GENEA", "Disease_a|Disease_b", "MONDO:MONDO:0000001"),
            ("GENEB", "Disease_two", "MONDO:MONDO:0000002"),
        ],
    )

    assert _pairs(result) == {("GENEB", "MONDO:0000002")}


def test_a_variant_counts_once_per_pair(clinvar, tmp_path):
    """Two conditions of one variant mapping to the same term give one variant, not two."""
    result = _parse(
        clinvar,
        tmp_path,
        [
            ("GENEA", "Disease_one|Disease_one_again", "MONDO:MONDO:0000001|MONDO:MONDO:0000001"),
            ("GENEA", "Disease_one", "MONDO:MONDO:0000001"),
        ],
    )

    assert result.set_index("gene")["n_variants"].to_dict() == {"GENEA": 2}


def test_each_gene_of_a_variant_keeps_its_own_id(clinvar, tmp_path):
    result = _parse(
        clinvar,
        tmp_path,
        [("GENEA:11|GENEB:22", "Disease_one", "MONDO:MONDO:0000001")],
    )

    assert set(zip(result["gene"], result["gene_id"], result["n_variants"], strict=True)) == {
        ("GENEA", "11", 1),
        ("GENEB", "22", 1),
    }
