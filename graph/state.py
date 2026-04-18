"""
graph/state.py — Re-exports the LangGraph state TypedDict.

Keeping the state definition here (as a thin re-export from models.schemas)
preserves a clean graph/ boundary and makes future state extensions easy
without touching the broader models package.
"""

from models.schemas import InterviewWorkflowState

__all__ = ["InterviewWorkflowState"]
