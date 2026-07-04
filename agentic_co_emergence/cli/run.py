"""
python -m agentic_co_emergence.cli.run

Practical command-line runner for Agentic Co-Emergence v0.1.
"""

from __future__ import annotations

import argparse
import os
import re
import traceback
from datetime import datetime
from pathlib import Path

from agentic_co_emergence.core.runtime_controller import RuntimeController
from agentic_co_emergence.inputs import load_perspective_pack


def safe_session_id(question: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", question.lower()).strip("-")
    slug = slug[:60] or "tychevia-session"
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{slug}-{timestamp}"


def display_speaker(result, projection) -> str | None:
    for event in getattr(result, "governance_events", []) or []:
        if event.get("event_type") == "AGENT_TURN_ACCEPTED":
            speaker = event.get("payload", {}).get("speaker")
            if speaker:
                return speaker

    return projection.get("current_speaker")


def clean_output(output: str | None) -> str:
    if not output:
        return ""

    text = output.strip()

    text = re.sub(
        r"^\s*[A-Za-z][A-Za-z0-9_-]*\s*:\s*(Round\s+\d+\s+is\s+complete\.?)\s*$",
        r"\1",
        text,
        flags=re.IGNORECASE,
    )

    return text


def write_report(session_id: str, final_result, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{session_id}_report.md"

    p = final_result.projection
    memory = final_result.memory_projection
    semantic = final_result.semantic_projection

    lines = [
        "# Agentic Co-Emergence Runtime Report",
        "",
        f"**Session:** `{session_id}`",
        f"**Final state:** `{p['state']}`",
        f"**Completed rounds:** {p['completed_rounds']}",
        "",
        "## Issue",
        "",
    ]

    issue = p.get("issue", {})
    lines.append(issue.get("framed_question") or issue.get("raw_user_question") or "")
    lines.append("")

    lines.extend([
        "## Organisational Memory",
        "",
        f"- Memory objects: {len(memory.get('objects', {}))}",
        f"- Indexed sessions: {len(memory.get('indexed_sessions', []))}",
        "",
        "## Top Memory Objects",
        "",
    ])

    objects = list(memory.get("objects", {}).values())
    objects.sort(key=lambda obj: obj.get("confidence", 0), reverse=True)

    for obj in objects[:12]:
        lines.append(
            f"- **{obj.get('kind')}** "
            f"`{obj.get('id')}` "
            f"(confidence={obj.get('confidence')}, mentions={obj.get('mentions')})"
        )
        lines.append(f"  - {obj.get('text')}")
        lines.append("")

    lines.extend([
        "## Semantic Graph",
        "",
        f"- Nodes: {len(semantic.get('nodes', {}))}",
        f"- Edges: {len(semantic.get('edges', {}))}",
        f"- Clusters: {len(semantic.get('clusters', {}))}",
        "",
    ])

    if semantic.get("clusters"):
        lines.append("### Clusters")
        lines.append("")
        clusters = list(semantic["clusters"].values())
        clusters.sort(key=lambda c: c.get("size", 0), reverse=True)

        for cluster in clusters:
            lines.append(f"- **{cluster.get('concept')}** — size {cluster.get('size')}")

        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def build_issue_from_perspective_pack(pack_input) -> str:
    lines = [
        pack_input.question,
        "",
        "The following independent initial perspectives have already been captured.",
        "Treat these as the starting positions for discussion.",
        "Do not ask the personas for their initial views again.",
        "",
        "## Initial Perspectives",
        "",
    ]

    for seed in pack_input.seeds:
        lines.append(f"### {seed.speaker}")
        lines.append("")
        lines.append(seed.opening_position.strip())
        lines.append("")

    return "\n".join(lines).strip()


def main() -> int:
    print("Starting Agentic Co-Emergence CLI...")

    parser = argparse.ArgumentParser(
        description="Run an Agentic Co-Emergence v0.1 session from a question or Perspective Pack."
    )

    parser.add_argument("question", nargs="?")
    parser.add_argument("--perspective-pack", default=None)
    parser.add_argument("--session", default=None)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--reset-memory", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--no-report", action="store_true")

    args = parser.parse_args()

    pack_input = None

    if args.perspective_pack:
        pack_input = load_perspective_pack(args.perspective_pack)
        issue_text = build_issue_from_perspective_pack(pack_input)
        display_question = pack_input.question
        session_basis = pack_input.question_id
    else:
        if not args.question:
            parser.error("question is required unless --perspective-pack is provided")

        issue_text = args.question
        display_question = args.question
        session_basis = args.question

    session_id = args.session or safe_session_id(session_basis)

    if not os.getenv("OPENAI_API_KEY"):
        print()
        print("OPENAI_API_KEY is not set.")
        print("Set it first, for example:")
        print('  $env:OPENAI_API_KEY="sk-..."')
        print()
        print("You can also create a .env file containing:")
        print("  OPENAI_API_KEY=sk-...")
        return 1

    controller = RuntimeController(session_id)
    controller.reset_session()

    if args.reset_memory:
        controller.reset_memory()

    if pack_input is not None:
        controller.start_from_perspective_pack(pack_input)

    print()
    print("Agentic Co-Emergence v0.1")
    print("=" * 72)
    print(f"Session: {session_id}")
    print(f"Issue: {display_question}")

    if pack_input is not None:
        print(f"Perspective Pack: {args.perspective_pack}")
        print(f"Initial positions: {len(pack_input.seeds)}")

    print("=" * 72)

    final_result = None

    for step in range(1, args.max_steps + 1):
        if step == 1 and pack_input is None:
            result = controller.run_next_step(issue_text)
        else:
            result = controller.run_next_step()

        final_result = result
        p = result.projection
        kp = result.knowledge_projection
        mp = result.memory_projection
        sp = result.semantic_projection

        if not args.quiet:
            print()
            print("-" * 72)
            print(f"STEP {step}: {result.status}")
            print(f"STATE: {p['state']}")
            print(f"ROUND: {p['current_round']} | COMPLETED: {p['completed_rounds']}")
            print(f"SPEAKER: {display_speaker(result, p)}")
            print(
                f"KNOWLEDGE: {len(kp['objects'])} objects | "
                f"MEMORY: {len(mp['objects'])} objects | "
                f"SEMANTIC: {len(sp['nodes'])} nodes, {len(sp['edges'])} edges"
            )

            output = clean_output(result.output)

            if output:
                print()
                print(output)

        if result.status == "rejected":
            print()
            print("Runtime rejected model output.")
            print(f"Reason: {result.reason}")
            return 1

        if p["state"] == "ARCHIVE":
            print()
            print("=" * 72)
            print("SESSION COMPLETE")
            print("=" * 72)
            print(f"Completed rounds: {p['completed_rounds']}")
            print(f"Knowledge objects: {len(kp['objects'])}")
            print(f"Memory objects: {len(mp['objects'])}")
            print(f"Semantic nodes: {len(sp['nodes'])}")
            print(f"Semantic edges: {len(sp['edges'])}")
            print(f"Semantic clusters: {len(sp['clusters'])}")
            break

    if final_result is None:
        print("No runtime steps executed.")
        return 1

    if final_result.projection["state"] != "ARCHIVE":
        print()
        print("Stopped before ARCHIVE.")
        print(f"Final state: {final_result.projection['state']}")

    if not args.no_report:
        report_path = write_report(
            session_id=session_id,
            final_result=final_result,
            output_dir=Path("runtime_reports"),
        )
        print()
        print(f"Report written to: {report_path}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        print()
        print("FATAL ERROR in agentic_co_emergence.cli.run")
        print("=" * 72)
        traceback.print_exc()
        raise SystemExit(1)