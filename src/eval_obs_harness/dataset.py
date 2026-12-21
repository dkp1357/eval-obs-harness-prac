"""Dataset loading/validation for the ``.jsonl`` and ``.csv`` contracts."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .contracts import DatasetCase, DatasetValidationError

CSV_JSON_FIELDS = {"expected_args", "metadata"}
CSV_BOOL_FIELDS = {"expect_refusal"}


def _coerce_cell(key: str, value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return None
        if key in CSV_JSON_FIELDS:
            try:
                return json.loads(value)
            except json.JSONDecodeError as exc:
                raise ValueError(f"column {key!r} is not valid JSON: {exc}") from exc
        if key in CSV_BOOL_FIELDS:
            return value.lower() in {"1", "true", "yes", "y"}
    return value


def _build_case(payload: dict[str, Any], where: str) -> DatasetCase:
    cleaned = {key: _coerce_cell(key, value) for key, value in payload.items()}
    cleaned = {key: value for key, value in cleaned.items() if value is not None}
    try:
        return DatasetCase.model_validate(cleaned)
    except ValidationError as exc:
        messages = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        raise DatasetValidationError([f"{where}: {messages}"]) from exc


def parse_jsonl(data: str) -> list[DatasetCase]:
    cases: list[DatasetCase] = []
    errors: list[str] = []
    for lineno, line in enumerate(data.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"line {lineno}: invalid JSON: {exc}")
            continue
        if not isinstance(payload, dict):
            errors.append(f"line {lineno}: expected a JSON object")
            continue
        try:
            cases.append(_build_case(payload, f"line {lineno}"))
        except DatasetValidationError as exc:
            errors.extend(exc.errors)
    return _finish(cases, errors)


def parse_csv(data: str) -> list[DatasetCase]:
    cases: list[DatasetCase] = []
    errors: list[str] = []
    reader = csv.DictReader(io.StringIO(data))
    if reader.fieldnames is None:
        raise DatasetValidationError(["csv: missing header row"])
    if "id" not in reader.fieldnames or "input" not in reader.fieldnames:
        raise DatasetValidationError(["csv: header must include 'id' and 'input'"])
    for lineno, row in enumerate(reader, start=2):
        try:
            cases.append(_build_case(dict(row), f"row {lineno}"))
        except DatasetValidationError as exc:
            errors.extend(exc.errors)
    return _finish(cases, errors)


def _finish(cases: list[DatasetCase], errors: list[str]) -> list[DatasetCase]:
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            errors.append(f"duplicate case id: {case.id!r}")
        seen.add(case.id)
    if not cases and not errors:
        errors.append("dataset is empty")
    if errors:
        raise DatasetValidationError(errors)
    return cases


def parse_dataset(filename: str, raw: bytes) -> list[DatasetCase]:
    suffix = Path(filename).suffix.lower()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetValidationError([f"file is not UTF-8: {exc}"]) from exc
    if suffix in {".jsonl", ".ndjson", ".json"}:
        return parse_jsonl(text)
    if suffix == ".csv":
        return parse_csv(text)
    raise DatasetValidationError([f"unsupported dataset extension {suffix!r} (use .jsonl or .csv)"])


def load_dataset_file(path: str | Path) -> list[DatasetCase]:
    p = Path(path)
    return parse_dataset(p.name, p.read_bytes())


def dump_jsonl(cases: list[DatasetCase], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as handle:
        for case in cases:
            handle.write(json.dumps(case.model_dump(mode="json"), sort_keys=True) + "\n")


def read_jsonl(path: str | Path) -> list[DatasetCase]:
    return parse_jsonl(Path(path).read_text(encoding="utf-8"))
