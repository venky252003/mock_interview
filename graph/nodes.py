"""
graph/nodes.py — The four node functions that power the LangGraph workflow.

Node execution order:
  process_jd  →  generate_questions  →  validate_questions  →  format_output

Each node receives the full ``InterviewWorkflowState`` and returns a *partial*
dict that LangGraph merges back into the shared state automatically.

Agents are instantiated as module-level singletons (lazy, thread-safe via
accessor functions) so the expensive LLM client setup happens only once.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from agents.question_generator import QuestionGeneratorAgent
from agents.validator import ValidationAgent
from graph.state import InterviewWorkflowState
from utils.formatter import OutputFormatter

logger = logging.getLogger(__name__)

# ── Module-level singletons ────────────────────────────────────────────────────
_question_generator: QuestionGeneratorAgent | None = None
_validator: ValidationAgent | None = None
_formatter = OutputFormatter()


def _get_question_generator() -> QuestionGeneratorAgent:
    """Lazy singleton accessor for QuestionGeneratorAgent."""
    global _question_generator
    if _question_generator is None:
        _question_generator = QuestionGeneratorAgent()
    return _question_generator


def _get_validator() -> ValidationAgent:
    """Lazy singleton accessor for ValidationAgent."""
    global _validator
    if _validator is None:
        _validator = ValidationAgent()
    return _validator


# ============================================================
# NODE 1 — Process JD
# ============================================================


def process_jd_node(state: InterviewWorkflowState) -> Dict[str, Any]:
    """
    Extract the job role from the raw Job Description.

    Input state keys : ``jd``
    Output state keys: ``job_role``, ``current_step``, ``errors``
    """
    _log_banner("NODE 1 — Process Job Description")

    errors = list(state.get("errors", []))
    jd = state.get("jd", "").strip()

    if not jd:
        logger.error("Empty Job Description received.")
        return {
            "job_role": "Unknown",
            "current_step": "process_jd_failed",
            "errors": errors + ["Empty Job Description provided."],
        }

    try:
        job_role = _get_question_generator().analyze_jd(jd)
        logger.info("Extracted job role: %s", job_role)
        return {
            "job_role": job_role,
            "current_step": "process_jd_complete",
            "errors": errors,
        }

    except Exception as exc:  # noqa: BLE001
        logger.error("JD processing failed: %s", exc)
        return {
            "job_role": "Software Engineer",
            "current_step": "process_jd_error",
            "errors": errors + [f"JD processing error: {exc}"],
        }


# ============================================================
# NODE 2 — Generate Questions
# ============================================================


def generate_questions_node(state: InterviewWorkflowState) -> Dict[str, Any]:
    """
    Run the Question Generator Agent to produce 10 interview Q&As.

    Input state keys : ``jd``, ``job_role``
    Output state keys: ``generated_qa``, ``job_role``, ``current_step``, ``errors``
    """
    _log_banner("NODE 2 — Generate Interview Questions")

    errors = list(state.get("errors", []))

    try:
        generated_qa = _get_question_generator().generate(state["jd"])

        # Sync job_role from LLM output if it's richer than what we extracted
        if generated_qa.get("job_role"):
            job_role = generated_qa["job_role"]
        else:
            job_role = state.get("job_role", "Software Engineer")
            generated_qa["job_role"] = job_role

        logger.info(
            "Generated %d questions for role: %s",
            len(generated_qa.get("questions", [])),
            job_role,
        )
        return {
            "generated_qa": generated_qa,
            "job_role": job_role,
            "current_step": "generate_questions_complete",
            "errors": errors,
        }

    except Exception as exc:  # noqa: BLE001
        logger.error("Question generation failed: %s", exc)
        return {
            "generated_qa": {},
            "current_step": "generate_questions_failed",
            "errors": errors + [f"Generation failed: {exc}"],
        }


# ============================================================
# NODE 3 — Validate Questions
# ============================================================


def validate_questions_node(state: InterviewWorkflowState) -> Dict[str, Any]:
    """
    Run the Validation Agent to refine the generated Q&As.

    Falls back to the original ``generated_qa`` if validation fails entirely.

    Input state keys : ``jd``, ``generated_qa``
    Output state keys: ``validated_qa``, ``current_step``, ``errors``
    """
    _log_banner("NODE 3 — Validate & Refine Questions")

    errors = list(state.get("errors", []))
    generated_qa = state.get("generated_qa", {})

    if not generated_qa:
        logger.warning("No generated Q&A to validate — skipping validation.")
        return {
            "validated_qa": {},
            "current_step": "validate_questions_skipped",
            "errors": errors + ["Validation skipped: no generated Q&A found."],
        }

    try:
        validated_qa = _get_validator().validate(state["jd"], generated_qa)
        logger.info(
            "Validation complete. Questions in refined set: %d",
            len(validated_qa.get("questions", [])),
        )
        return {
            "validated_qa": validated_qa,
            "current_step": "validate_questions_complete",
            "errors": errors,
        }

    except Exception as exc:  # noqa: BLE001
        logger.error("Validation node error: %s", exc)
        # Graceful degradation: proceed with original output
        return {
            "validated_qa": generated_qa,
            "current_step": "validate_questions_fallback",
            "errors": errors + [f"Validation warning (used fallback): {exc}"],
        }


# ============================================================
# NODE 4 — Format Output
# ============================================================


def format_output_node(state: InterviewWorkflowState) -> Dict[str, Any]:
    """
    Convert the validated Q&A dict into the final production-ready JSON schema.

    Input state keys : ``validated_qa`` (or ``generated_qa`` as fallback),
                       ``job_role``
    Output state keys: ``final_output``, ``current_step``, ``errors``
    """
    _log_banner("NODE 4 — Format Final Output")

    errors = list(state.get("errors", []))

    # Prefer validated, fall back to generated
    qa_data = state.get("validated_qa") or state.get("generated_qa", {})

    try:
        final_output = _formatter.format(
            qa_data,
            job_role=state.get("job_role", "Software Engineer"),
        )
        logger.info(
            "Final output formatted — %d questions ready.",
            len(final_output.get("questions", [])),
        )
        _log_banner("WORKFLOW COMPLETE ✓")
        return {
            "final_output": final_output,
            "current_step": "workflow_complete",
            "errors": errors,
        }

    except Exception as exc:  # noqa: BLE001
        logger.error("Output formatting failed: %s", exc)
        return {
            "final_output": qa_data,
            "current_step": "format_output_failed",
            "errors": errors + [f"Formatting error: {exc}"],
        }


# ── Utility ───────────────────────────────────────────────────────────────────


def _log_banner(title: str) -> None:
    """Print a clearly visible section banner to the logs."""
    bar = "=" * 55
    logger.info(bar)
    logger.info("  %s", title)
    logger.info(bar)
