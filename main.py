"""
main.py — CLI entry point for the Mock Interview Agentic AI System.

Usage examples
──────────────
# Use the built-in sample JD (demonstration mode):
    python main.py

# Pass a JD from a .txt file:
    python main.py --jd path/to/job_description.txt

# Pass JD text directly on the command line:
    python main.py --jd-text "We are hiring a Senior Python Engineer..."

# Save output to a custom file:
    python main.py --output results/my_interview.json

# Stream workflow progress to the console:
    python main.py --stream
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# ── Configure logging before importing any project modules ─────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("mock_interview.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

from graph.workflow import MockInterviewSystem  # noqa: E402
from utils.formatter import OutputFormatter    # noqa: E402


# ============================================================
# Sample JD (used when no JD is provided via CLI)
# ============================================================

SAMPLE_JD = """
Job Title: Senior Python Backend Engineer

About the Role:
We are looking for a skilled Senior Python Backend Engineer to join our growing
team. You will be responsible for designing, developing, and maintaining scalable
backend services and APIs that power our core product.

Key Responsibilities:
- Design and implement RESTful APIs using FastAPI or Django REST Framework
- Build and maintain a microservices architecture with Docker and Kubernetes
- Work with relational and NoSQL databases (PostgreSQL, Redis, MongoDB)
- Implement CI/CD pipelines using GitHub Actions and ArgoCD
- Collaborate with frontend teams to define API contracts (OpenAPI / Swagger)
- Optimise application performance and ensure high availability (99.9% SLA)
- Lead code reviews and enforce engineering best practices
- Mentor junior engineers and contribute to technical roadmap planning

Required Skills:
- 5+ years of Python development experience
- Strong knowledge of FastAPI, Django, or Flask
- Proficiency in async programming (asyncio, Celery, Kafka consumers)
- Solid understanding of SQL and NoSQL databases
- Hands-on experience with Docker, Kubernetes, and AWS / GCP
- Deep knowledge of design patterns (SOLID, DRY, CQRS, Event Sourcing)
- Experience with unit and integration testing (pytest, coverage)
- Familiarity with message queues: RabbitMQ, Apache Kafka
- Proficiency in Git workflows and trunk-based development

Nice to Have:
- Experience integrating ML/AI models via REST or gRPC
- Contributions to open-source Python projects
- Knowledge of GraphQL and Apollo Federation

What We Offer:
- Competitive base salary + equity
- Fully remote, async-first culture
- $2 000 annual learning & development stipend
"""


# ============================================================
# CLI argument parser
# ============================================================


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mock_interview",
        description="Mock Interview Generator powered by LangChain + LangGraph",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--jd",
        metavar="FILE",
        help="Path to a plain-text file containing the Job Description.",
    )
    group.add_argument(
        "--jd-text",
        metavar="TEXT",
        help="Job Description text supplied directly as a CLI argument.",
    )
    parser.add_argument(
        "--output",
        metavar="FILE",
        default="interview_output.json",
        help="Destination file for the JSON output (default: interview_output.json).",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Print live node-completion events as the workflow runs.",
    )
    return parser


# ============================================================
# Core execution logic
# ============================================================


def _load_jd(args: argparse.Namespace) -> str:
    """Return the JD string from file, inline text, or the built-in sample."""
    if args.jd:
        path = Path(args.jd)
        if not path.exists():
            logger.error("JD file not found: %s", args.jd)
            sys.exit(1)
        return path.read_text(encoding="utf-8")

    if args.jd_text:
        return args.jd_text

    logger.info("No JD provided — using the built-in sample JD for demonstration.")
    return SAMPLE_JD


def _run_standard(system: MockInterviewSystem, jd: str) -> dict:
    """Run the workflow in blocking mode and return the final output."""
    return system.run(jd)


def _run_streaming(system: MockInterviewSystem, jd: str) -> dict:
    """
    Run the workflow in streaming mode, printing progress to stdout.
    Returns the final_output extracted from the last stream event.
    """
    final_output: dict = {}
    step_icons = {
        "process_jd":          "1️⃣  Process JD",
        "generate_questions":  "2️⃣  Generate Questions",
        "validate_questions":  "3️⃣  Validate Questions",
        "format_output":       "4️⃣  Format Output",
    }

    print("\n🚀  Starting workflow (streaming mode)…\n")
    for event in system.stream(jd):
        for node_name, node_state in event.items():
            label = step_icons.get(node_name, node_name)
            step = node_state.get("current_step", "")
            print(f"  ✅  {label}  →  {step}")
            if node_state.get("final_output"):
                final_output = node_state["final_output"]

    return final_output


def _save_output(final_output: dict, output_path: str) -> Path:
    """Serialise and write the output JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(final_output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


# ============================================================
# Main
# ============================================================


def main() -> dict:
    """
    Orchestrate the Mock Interview System end-to-end.

    Returns:
        The final formatted output dict (useful when calling main() programmatically).
    """
    parser = _build_parser()
    args = parser.parse_args()

    jd = _load_jd(args)

    logger.info("Initialising MockInterviewSystem…")
    system = MockInterviewSystem()
    formatter = OutputFormatter()

    try:
        if args.stream:
            final_output = _run_streaming(system, jd)
        else:
            final_output = _run_standard(system, jd)

        if not final_output or not final_output.get("questions"):
            logger.error("No output was generated. Check logs for details.")
            sys.exit(1)

        # Console summary
        formatter.print_summary(final_output)

        # Persist full JSON
        saved_path = _save_output(final_output, args.output)
        print(f"\n✅  Full Q&A saved → {saved_path.resolve()}\n")

        # Preview first two questions
        print("=" * 62)
        print("  JSON PREVIEW (first 2 questions):")
        print("=" * 62)
        preview = {
            "job_role": final_output["job_role"],
            "total_questions": len(final_output["questions"]),
            "questions": final_output["questions"][:2],
        }
        print(json.dumps(preview, indent=2, ensure_ascii=False))
        print("\n  … (see full output in the saved file above)")

        return final_output

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        sys.exit(0)
    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected error: %s", exc, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
