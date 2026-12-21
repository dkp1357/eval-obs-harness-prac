from __future__ import annotations

import pytest

from eval_obs_harness.contracts import DatasetValidationError
from eval_obs_harness.dataset import (
    dump_jsonl,
    load_dataset_file,
    parse_csv,
    parse_dataset,
    parse_jsonl,
)


def test_parse_jsonl() -> None:
    cases = parse_jsonl(
        '{"id":"a","input":"q1"}\n\n{"id":"b","input":"q2","expect_refusal":true}\n'
    )
    assert [c.id for c in cases] == ["a", "b"]
    assert cases[1].expect_refusal is True


def test_parse_jsonl_reports_line_numbers_and_duplicates() -> None:
    with pytest.raises(DatasetValidationError) as excinfo:
        parse_jsonl('{"id":"a","input":"q"}\nnot json\n')
    assert "line 2" in excinfo.value.errors[0]

    with pytest.raises(DatasetValidationError) as excinfo:
        parse_jsonl('{"id":"a","input":"q"}\n{"id":"a","input":"q2"}\n')
    assert any("duplicate case id" in err for err in excinfo.value.errors)

    with pytest.raises(DatasetValidationError):
        parse_jsonl("")


def test_parse_csv_with_json_cells() -> None:
    csv_text = (
        "id,input,domain,expected_tool,expected_args,expect_refusal,metadata\n"
        'c1,hello,sre,fetch_service_logs,"{""service"": ""payment-service""}",false,'
        '"{""match_mode"": ""contains""}"\n'
        "c2,bye,sre,,,true,\n"
    )
    cases = parse_csv(csv_text)
    assert len(cases) == 2
    assert cases[0].expected_args == {"service": "payment-service"}
    assert cases[0].metadata == {"match_mode": "contains"}
    assert cases[1].expect_refusal is True
    assert cases[1].expected_args is None


def test_parse_dataset_dispatch_and_errors() -> None:
    raw = b'{"id":"a","input":"q"}\n'
    assert parse_dataset("x.jsonl", raw)[0].id == "a"
    with pytest.raises(DatasetValidationError):
        parse_dataset("x.txt", raw)
    with pytest.raises(DatasetValidationError):
        parse_dataset("x.csv", b"input\nq\n")
    with pytest.raises(DatasetValidationError):
        parse_dataset("x.jsonl", b"\xff\xfe")


def test_dump_and_load_roundtrip(tmp_path) -> None:
    cases = parse_jsonl('{"id":"a","input":"q","metadata":{"k":"v"}}\n')
    path = tmp_path / "golden.jsonl"
    dump_jsonl(cases, path)
    assert load_dataset_file(path) == cases
