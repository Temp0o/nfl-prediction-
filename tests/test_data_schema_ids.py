import gzip

import pandas as pd
import pytest

from nflpred.data.ids import UnmappedValueError, canonical_team, map_teams, require_known
from nflpred.data.schema import Col, SchemaError, TableSchema, read_table, write_table

S = TableSchema("t", (
    Col("id", "string", nullable=False), Col("n", "Int64"), Col("x", "Float64"), Col("flag", "boolean"),
    Col("at", "datetime"), Col("label", "string")), key=("id",))


def frame(**over):
    base = {"id": ["b", "a"], "n": [1, None], "x": [0.0, None], "flag": [True, None],
            "at": ["2026-09-10T20:15:00Z", None], "label": ["NA", None]}
    base.update(over)
    return pd.DataFrame(base)


def test_roundtrip_preserves_nulls_zeros_and_literal_na_strings(tmp_path):
    p = tmp_path / "t.csv.gz"
    out = write_table(frame(), S, p)
    back = read_table(p, S)
    pd.testing.assert_frame_equal(out, back)
    row_b = back[back.id == "b"].iloc[0]
    assert row_b.x == 0.0 and row_b.n == 1 and row_b.label == "NA"       # zero and the string 'NA' survive
    row_a = back[back.id == "a"].iloc[0]
    assert pd.isna(row_a.x) and pd.isna(row_a.n) and pd.isna(row_a.flag) and pd.isna(row_a.label)  # nulls stay null
    assert str(back["at"].dtype) == "datetime64[ns, UTC]"


def test_writes_are_byte_identical_regardless_of_input_order(tmp_path):
    a, b = tmp_path / "a.csv.gz", tmp_path / "sub" / "b.csv.gz"
    write_table(frame(), S, a)
    write_table(frame().iloc[::-1].reset_index(drop=True), S, b)
    assert a.read_bytes() == b.read_bytes()
    assert a.read_bytes()[4:8] == b"\x00\x00\x00\x00"  # gzip mtime is fixed
    assert b"a.csv" not in a.read_bytes()[:20]          # no file name embedded


def test_schema_rejects_missing_extra_null_and_duplicate_keys():
    with pytest.raises(SchemaError, match="missing columns"):
        S.enforce(frame().drop(columns=["x"]))
    with pytest.raises(SchemaError, match="unexpected columns"):
        S.enforce(frame().assign(extra=1))
    with pytest.raises(SchemaError, match="non-nullable"):
        S.enforce(frame(id=["a", None]))
    with pytest.raises(SchemaError, match="share a key"):
        S.enforce(frame(id=["a", "a"]))
    with pytest.raises(SchemaError, match="non-integer"):
        S.enforce(frame(n=[1.5, 2.0]))


def test_empty_strings_become_null_not_empty_string():
    out = S.enforce(frame(label=["", "  "]))
    assert out["label"].isna().all()


def test_canonical_team_respects_alias_eras():
    assert canonical_team("OAK", 2019) == "LV" and canonical_team("LV", 2020) == "LV"
    assert canonical_team("SD", 2016) == "LAC" and canonical_team("STL", 2015) == "LA"
    for code, season in [("OAK", 2020), ("SD", 2017), ("STL", 2016), ("XYZ", 2020)]:
        with pytest.raises(UnmappedValueError):
            canonical_team(code, season)


def test_map_teams_vectorised_matches_scalar_and_fails_loudly():
    codes = pd.Series(["OAK", "LV", "SD", "KC", None])
    seasons = pd.Series([2010, 2022, 2012, 2020, 2020])
    out = map_teams(codes, seasons)
    assert list(out.dropna()) == ["LV", "LV", "LAC", "KC"] and pd.isna(out.iloc[4])
    with pytest.raises(UnmappedValueError, match="OAK"):
        map_teams(pd.Series(["OAK"]), pd.Series([2021]))
    with pytest.raises(UnmappedValueError, match="ZZZ"):
        map_teams(pd.Series(["ZZZ"]), pd.Series([2021]))


def test_require_known():
    require_known(pd.Series(["a", None]), {"a"}, what="x")
    with pytest.raises(UnmappedValueError, match="b"):
        require_known(pd.Series(["a", "b"]), {"a"}, what="x")
