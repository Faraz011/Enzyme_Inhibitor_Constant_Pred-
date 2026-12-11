"""Smoke + correctness tests for the Phase 0 audit.

The real audit runs against a 567 MB archive, so a schema or column-resolution
bug there costs a long read before it surfaces. These tests pin the behaviour
against a small fixture that reproduces BindingDB's awkward bits:

  - the target-chain sequence header contains TWO spaces
  - affinities carry censoring operators (">100")
  - temperature and pH are missing on some rows
  - repeat measurements of one pair at one condition (replicate depth)
"""

import json

import pandas as pd
import pytest

from audit import audit, norm, numeric, resolve_columns

SEQ_HEADER = "BindingDB Target Chain  Sequence"  # two spaces, as in the export

HEADERS = [
    "BindingDB Reactant_set_id",
    "Ligand SMILES",
    SEQ_HEADER,
    "Ki (nM)",
    "IC50 (nM)",
    "Kd (nM)",
    "pH",
    "Temp (C)",
    "Curation/DataSource",
    "Article DOI",
]

# pair, smiles, sequence, Ki, IC50, pH, Temp
ROWS = [
    # pair A: three distinct temperatures -> multi-T, and >=3 distinct T
    ("CCO", "MKVAAAAA", "1.0", "", "7.4", "20"),
    ("CCO", "MKVAAAAA", "2.0", "", "7.4", "25"),
    ("CCO", "MKVAAAAA", "4.0", "", "7.4", "30"),
    # pair B: two records at the SAME condition -> replicate cell of depth 2
    ("CCN", "MAABBBBB", "10.0", "", "7.0", "25"),
    ("CCN", "MAABBBBB", "12.0", "", "7.0", "25"),
    # pair C: censored value
    ("CCC", "MBBCCCCC", ">100", "", "7.4", "25"),
    # pair D: no temperature, no pH
    ("CCF", "MCCDDDDD", "5.0", "", "", ""),
]


@pytest.fixture
def tsv(tmp_path):
    recs = []
    for i, (smi, seq, ki, ic50, ph, temp) in enumerate(ROWS):
        recs.append({
            "BindingDB Reactant_set_id": str(i),
            "Ligand SMILES": smi,
            SEQ_HEADER: seq,
            "Ki (nM)": ki,
            "IC50 (nM)": ic50,
            "Kd (nM)": "",
            "pH": ph,
            "Temp (C)": temp,
            "Curation/DataSource": "ChEMBL",
            "Article DOI": f"10.1000/{i}",
        })
    # one IC50-only row, which must not be counted as Ki
    recs.append({
        "BindingDB Reactant_set_id": "99",
        "Ligand SMILES": "CCBr",
        SEQ_HEADER: "MDDEEEEE",
        "Ki (nM)": "",
        "IC50 (nM)": "50.0",
        "Kd (nM)": "",
        "pH": "7.4",
        "Temp (C)": "25",
        "Curation/DataSource": "ChEMBL",
        "Article DOI": "10.1000/99",
    })
    p = tmp_path / "fixture.tsv"
    pd.DataFrame(recs, columns=HEADERS).to_csv(p, sep="\t", index=False)
    return p


def test_norm_collapses_irregular_whitespace():
    assert norm("BindingDB Target Chain  Sequence") == \
        norm("BindingDB Target Chain Sequence")


def test_resolve_columns_finds_double_spaced_sequence_header():
    cols = resolve_columns(HEADERS)
    assert cols["sequence"] == SEQ_HEADER
    assert cols["ki"] == "Ki (nM)"
    assert cols["ph"] == "pH"
    assert cols["temp"] == "Temp (C)"


def test_numeric_strips_censoring_operators():
    s = pd.Series([">100", "<0.5", "~3", "12", "1,000"])
    got = numeric(s).tolist()
    assert got == [100.0, 0.5, 3.0, 12.0, 1000.0]


def test_numeric_strips_unit_suffixes():
    """BindingDB writes temperatures as "25.00 C". A plain pd.to_numeric()
    returns NaN for all of them, which made the audit report 0% temperature
    coverage instead of 5.3% and would have retired the thermodynamic layer
    for the wrong reason."""
    s = pd.Series(["25.00 C", "37.00 C", "4.00 C", "22 C", "  30.5 C  "])
    got = numeric(s).tolist()
    assert got == [25.0, 37.0, 4.0, 22.0, 30.5]


def test_numeric_handles_scientific_notation_and_blanks():
    s = pd.Series(["1.5e-3", "2E5", "", "not reported", None])
    got = numeric(s).tolist()
    assert got[0] == pytest.approx(1.5e-3)
    assert got[1] == pytest.approx(2e5)
    assert all(pd.isna(v) for v in got[2:])


def test_audit_counts(tsv, tmp_path):
    out = tmp_path / "audit.json"
    r = audit(tsv, out, keep_parquet=tmp_path / "ki.parquet")

    assert out.exists()
    assert json.loads(out.read_text(encoding="utf-8"))["unique_pairs"] == 4

    # 7 Ki rows, the IC50-only row excluded
    assert r["ki_rows_usable"] == 7
    assert r["unique_pairs"] == 4
    assert r["censored_frac"] == pytest.approx(1 / 7)

    # pair A (3 records) and pair B (2 records)
    assert r["pairs_ge2_records"] == 2
    # only pair A has >= 2 and >= 3 distinct temperatures
    assert r["pairs_ge2_distinct_T"] == 1
    assert r["pairs_ge3_distinct_T"] == 1
    # pair D lacks both
    assert r["has_T"] == pytest.approx(6 / 7)
    assert r["has_pH"] == pytest.approx(6 / 7)


def test_audit_replicate_depth(tsv, tmp_path):
    r = audit(tsv, tmp_path / "a.json", keep_parquet=tmp_path / "k.parquet")
    rd = r["replicate_depth"]
    # rows with both T and pH: 3 (A) + 2 (B) + 1 (C) = 6
    assert rd["rows_with_T_and_pH"] == 6
    # cells: A@20, A@25, A@30, B@25 (depth 2), C@25  -> 5 cells
    assert rd["n_condition_cells"] == 5
    assert rd["cells_ge2"] == 1
    assert rd["cells_ge3"] == 0
    assert rd["max_cell_depth"] == 2


def test_audit_decision_gate_never_returns_branch_A(tsv, tmp_path):
    """Branch A was retired by PHASE0B_FINDINGS §3 - dCp is unidentifiable
    at the real noise floor, so the gate must never select it even when
    multi-T coverage is high. Here coverage is 1/4 = 25%, i.e. > 15%."""
    r = audit(tsv, tmp_path / "a.json", keep_parquet=tmp_path / "k.parquet")
    dg = r["decision_gate"]
    assert dg["frac_pairs_ge2_distinct_T"] == pytest.approx(0.25)
    assert dg["branch"] == "B"
    assert "retired" in dg["build"]


def test_audit_disables_pH_layer_on_narrow_pH_range(tsv, tmp_path):
    """All fixture pH values are 7.0-7.4, a span well under 3 units, so the
    Dixon-Webb layer must be switched off (PHASE0B_FINDINGS §5)."""
    r = audit(tsv, tmp_path / "a.json", keep_parquet=tmp_path / "k.parquet")
    dg = r["decision_gate"]
    assert dg["pH_p1_to_p99_span"] < 3.0
    assert dg["enable_pH_layer"] is False


def test_audit_pKi_conversion(tsv, tmp_path):
    """BindingDB reports nM, so pKi = 9 - log10(Ki_nM)."""
    r = audit(tsv, tmp_path / "a.json", keep_parquet=tmp_path / "k.parquet")
    # Ki = 1.0 nM -> pKi 9.0 is the strongest in the fixture
    assert r["pKi"]["max"] == pytest.approx(9.0)
    # Ki = 100 nM -> pKi 7.0 is the weakest
    assert r["pKi"]["min"] == pytest.approx(7.0)
