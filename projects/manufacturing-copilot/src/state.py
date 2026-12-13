"""State passed between the LangGraph manufacturing agents."""
import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage


def merge_reports(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return {**left, **right}


class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], operator.add]
    user_query: str
    target_date: str | None
    plan: list[str]
    language: str
    final_answer: str
    agent_traces: Annotated[list[dict[str, Any]], operator.add]
    allow_replan: bool
    reports: Annotated[dict[str, Any], merge_reports]
