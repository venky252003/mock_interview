"""
graph/workflow.py — LangGraph StateGraph definition and MockInterviewSystem.

Workflow topology:
  START
    │
    ▼
  process_jd          (Node 1 — extract job role from JD)
    │
    ▼
  generate_questions   (Node 2 — Question Generator Agent)
    │
    ▼
  validate_questions   (Node 3 — Validation Agent)
    │
    ▼
  format_output        (Node 4 — Final Output Formatter)
    │
    ▼
   END

``MockInterviewSystem`` wraps the compiled graph and exposes two public
methods:  ``run()`` (blocking) and ``stream()`` (generator).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Generator

from langgraph.graph import END, START, StateGraph

from graph.nodes import (
    format_output_node,
    generate_questions_node,
    process_jd_node,
    validate_questions_node,
)
from graph.state import InterviewWorkflowState

logger = logging.getLogger(__name__)


# ── Graph factory ─────────────────────────────────────────────────────────────


def create_interview_workflow():
    """
    Build and compile the LangGraph StateGraph for mock-interview generation.

    Returns:
        A compiled ``CompiledGraph`` ready to be invoked or streamed.
    """
    graph = StateGraph(InterviewWorkflowState)

    # ── Register nodes ─────────────────────────────────────────────────────
    graph.add_node("process_jd", process_jd_node)
    graph.add_node("generate_questions", generate_questions_node)
    graph.add_node("validate_questions", validate_questions_node)
    graph.add_node("format_output", format_output_node)

    # ── Define sequential edges ────────────────────────────────────────────
    graph.add_edge(START, "process_jd")
    graph.add_edge("process_jd", "generate_questions")
    graph.add_edge("generate_questions", "validate_questions")
    graph.add_edge("validate_questions", "format_output")
    graph.add_edge("format_output", END)

    compiled = graph.compile()
    logger.info("LangGraph interview workflow compiled successfully.")
    return compiled


# ── High-level system interface ───────────────────────────────────────────────


class MockInterviewSystem:
    """
    Top-level façade for the Mock Interview Agentic AI System.

    Usage
    -----
    >>> system = MockInterviewSystem()
    >>> result = system.run(jd_text)          # blocking
    >>> for chunk in system.stream(jd_text):  # streaming
    ...     print(chunk)
    """

    def __init__(self) -> None:
        """Compile the LangGraph workflow once at construction time."""
        self.workflow = create_interview_workflow()
        logger.info("MockInterviewSystem ready.")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _build_initial_state(self, jd: str) -> InterviewWorkflowState:
        """Create a clean initial state dict for a new workflow run."""
        return InterviewWorkflowState(
            jd=jd,
            job_role="",
            generated_qa={},
            validated_qa={},
            final_output={},
            errors=[],
            current_step="initialized",
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self, jd: str) -> Dict[str, Any]:
        """
        Execute the full workflow synchronously and return the final output.

        Args:
            jd: Raw Job Description text.

        Returns:
            Production-ready interview Q&A dict:
            ``{"job_role": str, "questions": [...]}``
        """
        logger.info("MockInterviewSystem.run() — invoking workflow")
        final_state = self.workflow.invoke(self._build_initial_state(jd))

        if final_state.get("errors"):
            logger.warning("Workflow finished with warnings: %s", final_state["errors"])

        return final_state.get("final_output", {})

    def stream(self, jd: str) -> Generator[Dict[str, Any], None, None]:
        """
        Stream workflow execution, yielding state snapshots after each node.

        Useful for progress reporting in UIs or CLI tools.

        Args:
            jd: Raw Job Description text.

        Yields:
            Dicts of the form ``{node_name: partial_state_update}`` after
            each node completes.
        """
        logger.info("MockInterviewSystem.stream() — streaming workflow")
        yield from self.workflow.stream(self._build_initial_state(jd))
