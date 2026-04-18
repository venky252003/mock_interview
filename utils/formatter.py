"""
utils/formatter.py — OutputFormatter.

Converts the raw dict produced by the Validation Agent into the clean,
canonical JSON schema required by the Job Portal's Mock Interview feature:

    {
        "job_role": "<string>",
        "questions": [
            {
                "type":       "technical | non-technical | mcq | coding",
                "question":   "<string>",
                "options":    ["A. ...", ...],   // MCQ only
                "answer":     "<string>",
                "difficulty": "Easy | Medium | Hard"
            }
        ]
    }

Coding questions get their code_solution, sample I/O, and explanation
inlined into the ``answer`` field so consumers need no special-casing.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Emoji decorators used when building the extended coding answer
_CODING_ICONS = {
    "problem": "📋",
    "input":   "📥",
    "output":  "📤",
    "code":    "💻",
    "explain": "📖",
}

# Icon map used in the console summary
_TYPE_ICONS: Dict[str, str] = {
    "technical":     "🔧",
    "non-technical": "💬",
    "mcq":           "📋",
    "coding":        "💻",
}

_DIFFICULTY_COLOURS: Dict[str, str] = {
    "Easy":   "🟢",
    "Medium": "🟡",
    "Hard":   "🔴",
}


class OutputFormatter:
    """
    Stateless utility class that normalises raw LLM output dicts into the
    canonical Mock Interview JSON schema.
    """

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def format(
        self,
        qa_data: Dict[str, Any],
        job_role: str = "",
    ) -> Dict[str, Any]:
        """
        Transform an agent-produced Q&A dict into the canonical output schema.

        Args:
            qa_data:  Raw Q&A dict from the generator or validator agent.
            job_role: Fallback job role string.

        Returns:
            Dict conforming to the canonical ``{job_role, questions}`` schema.
        """
        final_role: str = (
            (qa_data.get("job_role") or "").strip() or job_role or "Software Engineer"
        )
        raw_questions: List[Dict[str, Any]] = qa_data.get("questions", [])

        formatted: List[Dict[str, Any]] = []
        for raw_q in raw_questions:
            question_obj = self._format_question(raw_q)
            if question_obj:
                formatted.append(question_obj)

        logger.debug(
            "OutputFormatter: %d / %d questions formatted successfully.",
            len(formatted),
            len(raw_questions),
        )

        return {
            "job_role": final_role,
            "questions": formatted,
        }

    def to_json(self, formatted_output: Dict[str, Any], indent: int = 2) -> str:
        """Serialise the formatted output to a pretty-printed JSON string."""
        return json.dumps(formatted_output, indent=indent, ensure_ascii=False)

    def print_summary(self, formatted_output: Dict[str, Any]) -> None:
        """Print a human-readable console summary of the generated interview."""
        job_role = formatted_output.get("job_role", "Unknown")
        questions = formatted_output.get("questions", [])

        print()
        print("=" * 62)
        print("  🎯  MOCK INTERVIEW GENERATED")
        print(f"  Role          : {job_role}")
        print(f"  Total Q&As    : {len(questions)}")
        print("=" * 62)

        # Distribution counters
        type_counts: Dict[str, int] = {}
        diff_counts: Dict[str, int] = {}
        for q in questions:
            qt = q.get("type", "unknown")
            diff = q.get("difficulty", "unknown")
            type_counts[qt] = type_counts.get(qt, 0) + 1
            diff_counts[diff] = diff_counts.get(diff, 0) + 1

        print("\n  📊 Distribution by type:")
        for qt, cnt in type_counts.items():
            icon = _TYPE_ICONS.get(qt, "❓")
            print(f"     {icon}  {qt.capitalize():<18} {cnt}")

        print("\n  📈 Distribution by difficulty:")
        for diff, cnt in diff_counts.items():
            colour = _DIFFICULTY_COLOURS.get(diff, "⚪")
            print(f"     {colour}  {diff:<18} {cnt}")

        print("\n  📝 Question Preview:")
        for i, q in enumerate(questions, start=1):
            icon = _TYPE_ICONS.get(q.get("type", ""), "❓")
            colour = _DIFFICULTY_COLOURS.get(q.get("difficulty", ""), "⚪")
            snippet = q.get("question", "")[:78]
            if len(q.get("question", "")) > 78:
                snippet += "…"
            print(f"\n  {i:>2}. {colour} {icon}  {snippet}")
        print()

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _format_question(
        self, raw: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Format a single raw question dict into the canonical schema.

        Returns ``None`` if the question is malformed and should be skipped.
        """
        try:
            q_type = str(raw.get("type", "technical")).lower().strip()
            question_text = str(raw.get("question", "")).strip()
            difficulty = str(raw.get("difficulty", "Medium")).strip()
            answer = self._build_answer(raw)

            if not question_text or not answer:
                logger.warning("Skipping question with empty text or answer.")
                return None

            result: Dict[str, Any] = {
                "type": q_type,
                "question": question_text,
                "answer": answer,
                "difficulty": difficulty,
            }

            # MCQ — add options and mark the correct one
            if q_type == "mcq":
                options = raw.get("options")
                if options and isinstance(options, list):
                    result["options"] = options
                if raw.get("correct_option"):
                    result["correct_option"] = raw["correct_option"]

            # Optional taxonomy tags
            if raw.get("tags") and isinstance(raw["tags"], list):
                result["tags"] = raw["tags"]

            return result

        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not format question — skipping. Error: %s", exc)
            return None

    def _build_answer(self, raw: Dict[str, Any]) -> str:
        """
        Assemble the ``answer`` string, enriching coding questions with their
        problem statement, sample I/O, Python solution, and explanation.
        """
        q_type = str(raw.get("type", "")).lower().strip()
        base_answer = str(raw.get("answer", "")).strip()

        if q_type != "coding":
            return base_answer

        # ── Coding question — build a rich, multi-section answer ──────────────
        parts: List[str] = []

        if base_answer:
            parts.append(base_answer)

        if raw.get("problem_statement"):
            parts.append(
                f"\n{_CODING_ICONS['problem']} Problem Statement:\n"
                f"{raw['problem_statement']}"
            )

        if raw.get("sample_input") and raw.get("sample_output"):
            parts.append(
                f"\n{_CODING_ICONS['input']} Sample Input:\n{raw['sample_input']}\n"
                f"\n{_CODING_ICONS['output']} Sample Output:\n{raw['sample_output']}"
            )
        elif raw.get("sample_input"):
            parts.append(
                f"\n{_CODING_ICONS['input']} Sample Input:\n{raw['sample_input']}"
            )

        if raw.get("code_solution"):
            parts.append(
                f"\n{_CODING_ICONS['code']} Python Solution:\n"
                f"```python\n{raw['code_solution']}\n```"
            )

        if raw.get("explanation"):
            parts.append(
                f"\n{_CODING_ICONS['explain']} Explanation:\n{raw['explanation']}"
            )

        return "\n".join(parts) if parts else base_answer
