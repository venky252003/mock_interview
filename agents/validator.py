"""
agents/validator.py — Validation Agent.

Responsible for:
  • Reviewing the generated Q&A set for relevance, correctness, and clarity.
  • Fixing incorrect answers and buggy code solutions.
  • Removing redundant questions and improving shallow answers.
  • Returning a refined, production-ready Q&A dict alongside a validation summary.

Falls back to the original generated Q&A if validation itself fails, ensuring
the workflow always completes.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import JsonOutputParser

from config import settings
from prompts.templates import validator_prompt

logger = logging.getLogger(__name__)


class ValidationAgent:
    """
    LangChain-powered agent that reviews and refines AI-generated interview
    content before it is presented to users.

    Architecture
    ────────────
    • ``validation_chain`` : ChatPromptTemplate | LLM | JsonOutputParser

    The agent uses the same configurable LLM as the generator but with its
    own dedicated prompt that encodes a thorough QA checklist.
    """

    def __init__(self) -> None:
        """Initialise the agent, building the validation LangChain chain."""
        self.llm = settings.get_llm()
        self._parser = JsonOutputParser()
        self._build_chain()
        logger.info("ValidationAgent initialised (model: %s)", settings.model_name)

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _build_chain(self) -> None:
        """Compose the LCEL validation chain."""
        self.validation_chain = validator_prompt | self.llm | self._parser

    def _validate_output(self, result: Dict[str, Any]) -> None:
        """
        Raise ValueError if the validation output doesn't meet minimum gates.
        """
        if not isinstance(result, dict):
            raise ValueError("Validator returned non-dict output.")

        if "questions" not in result:
            raise ValueError("Validator output is missing 'questions' key.")

        if len(result["questions"]) < 8:
            raise ValueError(
                f"Validator returned only {len(result['questions'])} questions."
            )

    def _log_summary(self, result: Dict[str, Any]) -> None:
        """Log the validation summary if present."""
        summary = result.get("validation_summary", {})
        if not summary:
            return
        score = summary.get("overall_quality_score", "N/A")
        issues = summary.get("issues_found", [])
        improvements = summary.get("improvements_made", [])
        logger.info("Validation quality score : %s / 10", score)
        logger.info("Issues found             : %d", len(issues))
        logger.info("Improvements made        : %d", len(improvements))
        for issue in issues:
            logger.debug("  [ISSUE] %s", issue)
        for imp in improvements:
            logger.debug("  [IMPROVED] %s", imp)

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def validate(
        self,
        jd: str,
        generated_qa: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Validate and refine the generated interview Q&A.

        Retries up to ``settings.max_retries`` times on failure.
        If every attempt fails, the *original* ``generated_qa`` is returned
        unchanged so the workflow pipeline can still complete.

        Args:
            jd:           Original Job Description text.
            generated_qa: Dict produced by ``QuestionGeneratorAgent.generate()``.

        Returns:
            Refined Q&A dict (may include a ``validation_summary`` key).
        """
        logger.info("ValidationAgent.validate() — starting QA review")

        generated_qa_str = json.dumps(generated_qa, indent=2, ensure_ascii=False)
        last_error: Exception | None = None

        for attempt in range(1, settings.max_retries + 1):
            logger.debug("Validation attempt %d / %d", attempt, settings.max_retries)
            try:
                result: Dict[str, Any] = self.validation_chain.invoke(
                    {"jd": jd, "generated_qa": generated_qa_str}
                )
                self._validate_output(result)
                self._log_summary(result)

                # Ensure job_role propagates
                if not result.get("job_role"):
                    result["job_role"] = generated_qa.get("job_role", "")

                logger.info(
                    "Validation successful — %d questions refined.",
                    len(result["questions"]),
                )
                return result

            except (OutputParserException, json.JSONDecodeError, ValueError) as exc:
                last_error = exc
                logger.warning(
                    "Validation attempt %d failed (parseable error): %s", attempt, exc
                )
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                logger.error(
                    "Validation attempt %d failed (unexpected error): %s", attempt, exc
                )

        # Graceful degradation — return original output
        logger.warning(
            "All %d validation attempts failed. "
            "Returning original generated Q&A. Last error: %s",
            settings.max_retries,
            last_error,
        )
        return generated_qa
