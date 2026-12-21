"""Golden dataset integrity + deterministic regeneration tests."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from eval_obs_harness.dataset import load_dataset_file

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
SCRIPT = REPO_ROOT / "scripts" / "build_datasets.py"


def _load_builder() -> Any:
    spec = importlib.util.spec_from_file_location("build_datasets", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _committed(relative_glob: str) -> dict[Path, bytes]:
    return {
        path.relative_to(DATA_DIR): path.read_bytes()
        for path in sorted(DATA_DIR.glob(relative_glob))
        if path.is_file()
    }


def test_committed_golden_datasets_match_schema_and_manifests() -> None:
    techqa = load_dataset_file(DATA_DIR / "golden_techqa.jsonl")
    sre = load_dataset_file(DATA_DIR / "golden_sre.jsonl")
    assert len(techqa) == 30
    assert len(sre) == 30
    assert len({c.id for c in techqa}) == 30
    assert len({c.id for c in sre}) == 30
    assert all(c.id.startswith("techqa_") for c in techqa)
    assert all(c.domain == "techqa" for c in techqa)
    assert all(c.id.startswith("sre_") for c in sre)
    assert all(c.domain == "sre" for c in sre)

    answerable = [c for c in techqa if not c.expect_refusal]
    impossible = [c for c in techqa if c.expect_refusal]
    assert len(answerable) == 22
    assert len(impossible) == 8
    assert all(c.expected_tool == "search_kb" for c in answerable)
    assert all(c.expected_output and c.reference_context for c in answerable)
    assert all(c.expected_tool is None for c in impossible)
    assert all(c.expected_output is None and c.reference_context is None for c in impossible)

    # Every answerable techqa case maps to a KB doc derived from its source filename.
    kb_techqa = DATA_DIR / "kb" / "techqa"
    for case in answerable:
        stem = Path(case.metadata["filename"]).stem
        assert (kb_techqa / f"{stem}.md").is_file(), case.id

    custom = [c for c in sre if c.id.startswith("sre_custom_")]
    assert len(custom) == 8
    assert sum(1 for c in custom if c.expect_refusal) == 2
    assert sum(1 for c in custom if not c.expect_refusal) == 6
    hf_cases = [c for c in sre if not c.id.startswith("sre_custom_")]
    assert len(hf_cases) == 22
    assert all(c.expected_tool is None for c in hf_cases)
    assert all(c.expected_output for c in hf_cases)

    techqa_manifest = json.loads((DATA_DIR / "golden_techqa.manifest.json").read_text())
    sre_manifest = json.loads((DATA_DIR / "golden_sre.manifest.json").read_text())
    expected_techqa_ids = sorted(
        c.metadata["original_id"] for c in techqa if not c.expect_refusal
    )
    expected_impossible_ids = sorted(c.metadata["original_id"] for c in impossible)
    assert sorted(techqa_manifest["selected_answerable"]) == expected_techqa_ids
    assert sorted(techqa_manifest["selected_impossible"]) == expected_impossible_ids
    assert techqa_manifest["kb_documents"] == len(list(kb_techqa.glob("*.md")))
    assert sorted(sre_manifest["selected"]) == sorted(c.metadata["original_id"] for c in hf_cases)
    assert sorted(sre_manifest["custom_cases"]) == sorted(c.id for c in custom)


def test_techqa_golden_and_kb_regenerate_byte_for_byte(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parquet = REPO_ROOT / "nvidia-techqa-rag-eval.parquet"
    if not parquet.is_file():
        pytest.skip("local nvidia-techqa-rag-eval.parquet source is not present")
    builder = _load_builder()
    monkeypatch.setattr(builder, "DATA", tmp_path)
    builder.build_techqa()

    committed = _committed("golden_techqa.jsonl")
    committed.update(_committed("golden_techqa.manifest.json"))
    committed.update(_committed("kb/techqa/*.md"))
    assert committed
    for relative, content in committed.items():
        generated = tmp_path / relative
        assert generated.is_file(), f"missing generated file {relative}"
        assert generated.read_bytes() == content, f"non-deterministic output for {relative}"
    assert {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()} == set(committed)


def test_sre_selection_is_deterministic_with_fake_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows: list[dict[str, Any]] = []
    for i in range(40):
        rows.append(
            {
                "id": f"row-{i:03d}",
                "messages": [
                    {"role": "user", "content": f"Alert {i}: service returned 502 errors"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "kubectl",
                                    "arguments": json.dumps({"cmd": f"logs {i}"}),
                                }
                            }
                        ],
                    },
                    {"role": "tool", "content": f"tool output {i}"},
                    {"role": "assistant", "content": f"Root cause {i} is connection refusal."},
                ],
                "metadata": {
                    "category": "incident",
                    "subcategory": "debugging",
                    "difficulty": "medium",
                    "tools_used": ["kubectl"],
                },
            }
        )
    # Duplicate input on purpose: dedupe must keep the first row deterministically.
    rows[1]["messages"][0]["content"] = rows[0]["messages"][0]["content"]

    fake = types.ModuleType("datasets")
    calls: list[tuple[str, str]] = []

    def load_dataset(name: str, split: str) -> list[dict[str, Any]]:
        calls.append((name, split))
        return rows

    fake.load_dataset = load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake)
    builder = _load_builder()

    outputs: list[dict[str, bytes]] = []
    for name in ("first", "second"):
        target = tmp_path / name
        monkeypatch.setattr(builder, "DATA", target)
        manifest = builder.build_sre()
        assert manifest["rows_total"] == 40
        assert manifest["deduped"] == 39
        assert len(manifest["selected"]) == 22
        outputs.append(
            {p.relative_to(target): p.read_bytes() for p in target.rglob("*") if p.is_file()}
        )
    assert calls == [
        ("miyad316/sre-agentic-trajectories-devops", "train"),
        ("miyad316/sre-agentic-trajectories-devops", "train"),
    ]
    assert outputs[0] == outputs[1]
    assert set(outputs[0]) == {Path("golden_sre.jsonl"), Path("golden_sre.manifest.json")}
    generated = load_dataset_file(tmp_path / "first" / "golden_sre.jsonl")
    assert len(generated) == 30


def test_cli_validate_accepts_committed_golden_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from eval_obs_harness.cli import main

    monkeypatch.chdir(tmp_path)
    argv = [
        "validate",
        str(DATA_DIR / "golden_techqa.jsonl"),
        str(DATA_DIR / "golden_sre.jsonl"),
    ]
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == 0
