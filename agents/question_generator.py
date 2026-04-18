"""
agents/question_generator.py — Question Generator Agent.

Responsible for:
  1. Analysing the JD to extract the job role.
  2. Generating 10 structured interview questions (6 technical, 4 behavioral,
     ≥2 MCQ, ≥1 coding) with answers, difficulty labels, and tags.

Uses a LangChain LCEL chain (prompt | LLM | JsonOutputParser) with
configurable retry logic for resilience against LLM JSON-formatting hiccups.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import JsonOutputParser

from config import settings
from prompts.templates import jd_analyzer_prompt, question_generator_prompt

logger = logging.getLogger(__name__)


class QuestionGeneratorAgent:
    """
    LangChain-powered agent that converts a raw Job Description into a
    structured set of 10 mock-interview questions.

    Architecture
    ────────────
    • ``jd_analyzer_chain``  : ChatPromptTemplate | LLM | JsonOutputParser
    • ``generation_chain``   : ChatPromptTemplate | LLM | JsonOutputParser

    Both chains are built lazily once during ``__init__`` and reused across
    every call, making the agent safe to instantiate as a module-level
    singleton.
    """

    def __init__(self) -> None:
        """Initialise the agent, building LangChain chains."""
        self.llm = settings.get_llm()
        self._parser = JsonOutputParser()
        self._build_chains()
        logger.info("QuestionGeneratorAgent initialised (model: %s)", settings.model_name)

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _build_chains(self) -> None:
        """Compose LCEL chains for JD analysis and question generation."""
        # Chain 1: JD → job role string
        self.jd_analyzer_chain = jd_analyzer_prompt | self.llm | self._parser

        # Chain 2: JD → 10 Q&As (full structured JSON)
        self.generation_chain = question_generator_prompt | self.llm | self._parser

    def _validate_generated_output(self, result: Dict[str, Any]) -> None:
        """
        Raise ValueError if the LLM output does not meet minimum quality
        gates — catches obvious generation failures early.
        """
        if not isinstance(result, dict):
            raise ValueError("LLM did not return a JSON object.")

        if "questions" not in result:
            raise ValueError("Generated output is missing the 'questions' key.")

        n = len(result["questions"])
        if n < 8:
            raise ValueError(
                f"Expected at least 8 questions, but the LLM only produced {n}."
            )

        # Check mandatory question types
        types = {str(q.get("type", "")).lower() for q in result["questions"]}
        if "mcq" not in types:
            raise ValueError("Output is missing at least one MCQ question.")
        if "coding" not in types:
            raise ValueError("Output is missing at least one coding question.")

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def analyze_jd(self, jd: str) -> str:
        """
        Extract the primary job role from a Job Description.

        Args:
            jd: Raw Job Description text.

        Returns:
            Extracted job role string, or ``"Software Engineer"`` on failure.
        """
        try:
            result = self.jd_analyzer_chain.invoke({"jd": jd})
            role = result.get("job_role", "").strip()
            return role if role else "Software Engineer"
        except Exception as exc:  # noqa: BLE001
            logger.warning("JD role extraction failed (%s). Using default.", exc)
            return "Software Engineer"

    def generate(self, jd: str) -> Dict[str, Any]:
        """
        Generate 10 interview questions from the given Job Description.

        Retries up to ``settings.max_retries`` times on JSON parsing
        or structural validation failures.

        Args:
            jd: Raw Job Description text.

        Returns:
            Dictionary conforming to the InterviewQA JSON schema.

        Raises:
            ValueError: If all retry attempts are exhausted.
        """
        logger.info("QuestionGeneratorAgent.generate() — starting question generation")

        last_error: Exception | None = None

        for attempt in range(1, settings.max_retries + 1):
            logger.debug("Generation attempt %d / %d", attempt, settings.max_retries)
            try:
                result: Dict[str, Any] = self.generation_chain.invoke({"jd": jd})
                self._validate_generated_output(result)

                # Ensure job_role is populated
                if not result.get("job_role"):
                    result["job_role"] = self.analyze_jd(jd)

                logger.info(
                    "Question generation successful — %d questions produced.",
                    len(result["questions"]),
                )
                return result

            except (OutputParserException, json.JSONDecodeError, ValueError) as exc:
                last_error = exc
                logger.warning(
                    "Attempt %d failed (parseable error): %s", attempt, exc
                )
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                logger.error("Attempt %d failed (unexpected error): %s", attempt, exc)

        raise ValueError(
            f"QuestionGeneratorAgent failed after {settings.max_retries} attempts. "
            f"Last error: {last_error}"
        )
