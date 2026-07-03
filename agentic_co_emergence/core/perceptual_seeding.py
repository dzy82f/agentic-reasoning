from pathlib import Path
import re


DEFAULT_PERSONAS = [
    "Synaia",
    "Sael",
    "Tenzing",
    "Harry",
    "Alison",
    "Aletheia",
    "Ada",
    "Lyla",
    "Joan",
]


def normalise_issue(issue) -> str:
    if isinstance(issue, dict):
        return (
            issue.get("framed_question")
            or issue.get("raw_user_question")
            or issue.get("issue")
            or issue.get("question")
            or issue.get("content")
            or issue.get("text")
            or str(issue)
        )
    return str(issue)


def load_persona(personas_dir: Path, name: str) -> str:
    path = personas_dir / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"Persona file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def clean_perception(text: str) -> str:
    text = str(text).strip()

    # Remove runtime move labels if the model adds them.
    text = re.sub(r"^(CLAIM|QUESTION|CHALLENGE|AGREEMENT):\s*", "", text, flags=re.I)

    # Remove any accidental handoff lines.
    text = re.sub(r"\n?\s*HANDOFF:.*$", "", text, flags=re.I | re.S)

    # Collapse whitespace.
    text = re.sub(r"\s+", " ", text).strip()

    return text


def build_seed_prompt(issue, persona_name: str, persona_text: str) -> str:
    issue_text = normalise_issue(issue)

    return f"""
You are {persona_name}.

Using only this persona definition:

{persona_text}

Give one brief perception of the question:

"{issue_text}"

Rules:
- Write one plain paragraph only.
- Do not include the persona name.
- Do not use CLAIM, QUESTION, CHALLENGE, AGREEMENT, or HANDOFF.
- Do not answer exhaustively.
- Do not synthesise the issue.
- Do not frame the whole discussion.
- Maximum length: 60 words.
""".strip()


def build_issue_framing_markdown(issue, perceptions: dict[str, str]) -> str:
    lines = [
        "Ethical governance may be considered from a number of different perspectives including, but not limited to:",
        "",
    ]

    for perception in perceptions.values():
        lines.append(f"- {clean_perception(perception)}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def generate_issue_framing(
    issue,
    model_adapter,
    personas_dir: str | Path = "agentic_co_emergence/personas",
    output_path: str | Path = "agentic_co_emergence/protocols/issue_framing.md",
    persona_names: list[str] | None = None,
) -> Path:
    personas_dir = Path(personas_dir)
    output_path = Path(output_path)
    persona_names = persona_names or DEFAULT_PERSONAS

    perceptions: dict[str, str] = {}

    for name in persona_names:
        persona_text = load_persona(personas_dir, name)
        prompt = build_seed_prompt(issue, name, persona_text)
        perception = model_adapter.generate(prompt)
        perceptions[name] = clean_perception(perception)

    markdown = build_issue_framing_markdown(issue, perceptions)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown, encoding="utf-8")

    return output_path