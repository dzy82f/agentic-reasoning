from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PerspectiveSeed:
    speaker: str
    opening_position: str
    source: str = "perspective_pack"


@dataclass(frozen=True)
class PerspectivePackInput:
    question_id: str
    question: str
    seeds: list[PerspectiveSeed]


def load_perspective_pack(path: str | Path) -> PerspectivePackInput:
    pack_path = Path(path)

    if not pack_path.exists():
        raise FileNotFoundError(f"Perspective Pack not found: {pack_path}")

    data = json.loads(pack_path.read_text(encoding="utf-8"))

    required = ["question_id", "question", "perspectives"]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Perspective Pack missing required fields: {missing}")

    seeds: list[PerspectiveSeed] = []

    for item in data["perspectives"]:
        persona = item.get("persona")
        initial_perspective = item.get("initial_perspective")

        if not persona or not initial_perspective:
            raise ValueError(
                "Each perspective must contain 'persona' and 'initial_perspective'"
            )

        seeds.append(
            PerspectiveSeed(
                speaker=persona,
                opening_position=initial_perspective,
            )
        )

    return PerspectivePackInput(
        question_id=data["question_id"],
        question=data["question"],
        seeds=seeds,
    )