"""
models/schemas.py — Pydantic data models and LangGraph state definition
for the Mock Interview Agentic AI System.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field
from typing_extensions import TypedDict


# ============================================================
# Enumerations
# ============================================================


class QuestionType(str, Enum):
    """Supported question categories."""

    TECHNICAL = "technical"
    NON_TECHNICAL = "non-technical"
    MCQ = "mcq"
    CODING = "coding"


class DifficultyLevel(str, Enum):
    """Question difficulty tiers."""

    EASY = "Easy"
    MEDIUM = "Medium"
    HARD = "Hard"


# ============================================================
# Core Domain Models
# ============================================================


class Question(BaseModel):
    """
    Represents a single interview question with its answer and metadata.

    Fields are intentionally loose (Optional) so the LLM can omit
    fields that don't apply to the question type (e.g. ``options``
    only makes sense for MCQ questions).
    """

    id: int = Field(..., description="1-based question index")
    type: QuestionType = Field(..., description="Category of the question")
    question: str = Field(..., description="The interview question text")

    # MCQ-only
    options: Optional[List[str]] = Field(
        default=None,
        description='Answer options — e.g. ["A. Option 1", "B. Option 2", ...]',
    )
    correct_option: Optional[str] = Field(
        default=None,
        description="Letter of the correct MCQ option (A / B / C / D)",
    )

    # Universal answer field
    answer: str = Field(..., description="Detailed, correct answer or explanation")

    difficulty: DifficultyLevel = Field(..., description="Easy / Medium / Hard")

    # Coding-question extras
    problem_statement: Optional[str] = Field(
        default=None, description="Full problem statement for coding questions"
    )
    sample_input: Optional[str] = Field(
        default=None, description="Sample input for the coding problem"
    )
    sample_output: Optional[str] = Field(
        default=None, description="Expected output for the coding problem"
    )
    code_solution: Optional[str] = Field(
        default=None, description="Complete, runnable Python solution"
    )
    explanation: Optional[str] = Field(
        default=None, description="Step-by-step explanation of the code solution"
    )

    # Taxonomy
    tags: Optional[List[str]] = Field(
        default=None, description="Topic tags relevant to this question"
    )


class InterviewQA(BaseModel):
    """
    Complete mock-interview question-answer set for a given job role.
    This is the canonical output schema consumed by downstream systems.
    """

    job_role: str = Field(..., description="Target job role / title")
    questions: List[Question] = Field(..., description="Ordered list of questions")

    @property
    def total_questions(self) -> int:
        return len(self.questions)

    def by_type(self, q_type: QuestionType) -> List[Question]:
        """Filter questions by type."""
        return [q for q in self.questions if q.type == q_type]


class ValidationSummary(BaseModel):
    """Metadata produced by the Validation Agent."""

    total_reviewed: int = Field(default=10)
    issues_found: List[str] = Field(default_factory=list)
    improvements_made: List[str] = Field(default_factory=list)
    overall_quality_score: float = Field(
        default=0.0, description="Quality score out of 10"
    )


# ============================================================
# LangGraph State Schema
# ============================================================


class InterviewWorkflowState(TypedDict):
    """
    Shared mutable state that flows through every node in the
    LangGraph interview-generation workflow.

    Each node reads from this dict and returns a *partial* update dict
    that LangGraph merges back automatically.
    """

    # ── Inputs ────────────────────────────────────────────────────────────────
    jd: str
    """Raw Job Description text provided by the user."""

    # ── Intermediate results ──────────────────────────────────────────────────
    job_role: str
    """Job title / role extracted from the JD."""

    generated_qa: Dict[str, Any]
    """Raw output dict from the Question Generator Agent."""

    validated_qa: Dict[str, Any]
    """Refined output dict from the Validation Agent."""

    # ── Final output ──────────────────────────────────────────────────────────
    final_output: Dict[str, Any]
    """
    Production-ready JSON structure:
        {
            "job_role": str,
            "questions": [ { "type", "question", "options", "answer", "difficulty" } ]
        }
    """

    # ── Workflow housekeeping ─────────────────────────────────────────────────
    errors: List[str]
    """Non-fatal errors / warnings accumulated during the run."""

    current_step: str
    """Name of the last completed workflow step."""
