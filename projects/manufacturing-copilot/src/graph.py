"""Conditional LangGraph routing and structured report aggregation."""
from langgraph.graph import END, StateGraph

from src.agents import (
    _llm_summarise,
    run_inventory_agent,
    run_orchestrator_agent,
    run_production_agent,
    run_replan_agent,
    run_supplier_agent,
)
from src.models import Report, ReportSection, ReportTable
from src.state import AgentState


def _table(rows, title):
    rows = rows or []
    return ReportTable(title, list(rows[0]) if rows else [], rows)


def run_final_answer(state: AgentState):
    traces = [item for item in state.get("agent_traces", []) if item["sender"] != "orchestrator"]
    fallback = "\n\n".join(item["content"] for item in traces) or "No domain results."
    reports = state.get("reports", {})
    final = _llm_summarise(
        "final_answer",
        "Synthesize the supplied manufacturing findings, identifying material, staffing and "
        "supplier risks. Distinguish facts from recommendations. Do not invent values. "
        "Respond in the requested language.",
        f"Language: {state.get('language', 'English')}\n"
        f"Question: {state['user_query']}\nDate: {state['target_date']}\n{fallback}",
        fallback,
    )
    sections = [
        ReportSection("rm_health", "Raw material requirements", tables=[
            _table(reports.get("rm_req_df"), "Material requirements")]),
        ReportSection("production_manpower", "Production and manpower", tables=[
            _table(reports.get("line_cap_df"), "Line capacity"),
            _table(reports.get("manpower_gaps_df"), "Staffing gaps")]),
        ReportSection("supplier_inbound", "Supplier and inbound", tables=[
            _table(reports.get("in_transit_df"), "Inbound purchase orders")]),
    ]
    report = Report(f"Manufacturing status: {state['target_date']}", final, sections)
    return {"final_answer": final, "reports": {"final_report_obj": report}}


ORDER = ("replan", "inventory", "production", "supplier")


def _route_after(node, state):
    remaining = ORDER[ORDER.index(node) + 1:] if node in ORDER else ORDER
    return next((candidate for candidate in remaining if candidate in state.get("plan", [])), "final")


workflow = StateGraph(AgentState)
workflow.add_node("orchestrator", run_orchestrator_agent)
workflow.add_node("replan", run_replan_agent)
workflow.add_node("inventory", run_inventory_agent)
workflow.add_node("production", run_production_agent)
workflow.add_node("supplier", run_supplier_agent)
workflow.add_node("final", run_final_answer)
workflow.set_entry_point("orchestrator")
for node in ("orchestrator", *ORDER):
    destinations = ORDER[ORDER.index(node) + 1:] if node in ORDER else ORDER
    workflow.add_conditional_edges(
        node, lambda state, current=node: _route_after(current, state),
        {destination: destination for destination in (*destinations, "final")},
    )
workflow.add_edge("final", END)
graph = workflow.compile()
