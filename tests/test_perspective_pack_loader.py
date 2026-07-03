import json
from pathlib import Path

import pytest

from agentic_co_emergence.inputs import load_perspective_pack


def test_loads_valid_perspective_pack(tmp_path: Path):
    pack = {
        "question_id": "Q000001",
        "question": "What is philosophy?",
        "perspectives": [
            {
                "persona": "Harry",
                "initial_perspective": "Philosophy should expose bad reasoning.",
            },
            {
                "persona": "Joan",
                "initial_perspective": "Philosophy should clarify consequences.",
            },
        ],
    }

    path = tmp_path / "perspective_pack.json"
    path.write_text(json.dumps(pack), encoding="utf-8")

    result = load_perspective_pack(path)

    assert result.question_id == "Q000001"
    assert result.question == "What is philosophy?"
    assert len(result.seeds) == 2

    assert result.seeds[0].speaker == "Harry"
    assert result.seeds[0].opening_position == "Philosophy should expose bad reasoning."
    assert result.seeds[0].source == "perspective_pack"


def test_missing_perspective_pack_fails(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_perspective_pack(tmp_path / "missing.json")


def test_missing_required_fields_fails(tmp_path: Path):
    path = tmp_path / "bad_pack.json"
    path.write_text(json.dumps({"question": "Incomplete"}), encoding="utf-8")

    with pytest.raises(ValueError, match="missing required fields"):
        load_perspective_pack(path)


def test_missing_persona_fields_fail(tmp_path: Path):
    pack = {
        "question_id": "Q000001",
        "question": "What is philosophy?",
        "perspectives": [
            {
                "persona": "Harry",
            }
        ],
    }

    path = tmp_path / "bad_perspective.json"
    path.write_text(json.dumps(pack), encoding="utf-8")

    with pytest.raises(ValueError, match="persona"):
        load_perspective_pack(path)