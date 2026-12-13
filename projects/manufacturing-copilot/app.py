"""Local Streamlit demonstration using generated manufacturing data."""
from datetime import date

import altair as alt
import pandas as pd
import streamlit as st
from langchain_core.messages import HumanMessage

from generate_data import main as regenerate
from src.agents import apply_staffing_change
from src.config import get_app_config
from src.data_loader import load_data_context
from src.graph import graph
from src.tools import (
    compute_line_capacity_for_date,
    compute_manpower_gaps_for_date,
    compute_max_producible_per_product,
    compute_rm_requirements_for_plan,
)

st.set_page_config(page_title="Manufacturing Copilot", layout="wide")
st.title("Agentic Manufacturing Copilot")
st.caption("Synthetic manufacturing data · local demonstration")
cfg = get_app_config()
st.sidebar.caption("Model summaries enabled" if cfg.openai_api_key else
                   "Offline mode: deterministic calculations and summaries")
if cfg.langsmith_tracing:
    st.sidebar.warning("LangSmith tracing enabled. Queries and traces may be sent to that service.")
if st.sidebar.button("Reset synthetic dataset"):
    regenerate()
    st.session_state.pop("planning_date", None)
    st.session_state.pop("chat", None)
    st.rerun()

ctx = load_data_context()
dates = sorted(ctx.prod_plan["date"].astype(str).unique())
if not dates:
    st.error("Generate a nonempty production plan before running the app.")
    st.stop()
today = date.today().isoformat()
default = next((day for day in dates if day >= today), dates[-1])
day = st.sidebar.selectbox("Planning date", dates, index=dates.index(default), key="planning_date")
language = st.sidebar.radio("Response language", ["English", "Japanese"])
chat, dashboard, planning = st.tabs(["Assistant", "Planning dashboard", "Staffing scenario"])

with dashboard:
    materials = compute_rm_requirements_for_plan(ctx, day)
    capacity = compute_line_capacity_for_date(ctx, day)
    gaps = compute_manpower_gaps_for_date(ctx, day)
    inbound = ctx.in_transit
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Material shortages", int((materials["status"] == "SHORT").sum()))
    c2.metric("Delayed purchase orders", int((inbound["status"] == "Delayed").sum()))
    c3.metric("Operators short", int(gaps["shortage_operators"].sum()))
    utilization = capacity["utilization_pct"].mean()
    c4.metric("Mean staffed-line utilization", f"{utilization:.1f}%" if pd.notna(utilization) else "N/A")
    left, right = st.columns(2)
    with left:
        st.subheader("Material requirements")
        chart = alt.Chart(materials.melt(
            id_vars=["rm_id"], value_vars=["required_qty", "on_hand_qty"],
            var_name="quantity_type", value_name="quantity")).mark_bar().encode(
            x="rm_id:N", xOffset="quantity_type:N", y="quantity:Q", color="quantity_type:N")
        st.altair_chart(chart, use_container_width=True)
        st.dataframe(materials, hide_index=True)
    with right:
        st.subheader("Production capacity")
        st.altair_chart(alt.Chart(capacity).mark_bar().encode(
            x="line_id:N", y="utilization_pct:Q", color="operator_gap:Q",
            tooltip=["line_id", "product_id", "required_operators", "available_operators"]),
            use_container_width=True)
        st.dataframe(capacity, hide_index=True)
    st.subheader("Supplier and inbound")
    st.dataframe(inbound, hide_index=True)
    st.subheader("Material-limited production")
    st.caption("Each product is evaluated independently; this is not a joint allocation.")
    st.dataframe(compute_max_producible_per_product(ctx), hide_index=True)
    with st.expander("Generated source tables"):
        for name, frame in ctx.as_dict().items():
            st.write(name)
            st.dataframe(frame, hide_index=True)

with planning:
    st.subheader("Change staffing in the local synthetic dataset")
    st.write("A change affects only the selected line, planning date and configured shift.")
    lines = sorted(ctx.prod_plan.loc[ctx.prod_plan["date"] == day, "line_id"].unique())
    with st.form("staffing"):
        line = st.selectbox("Line", lines)
        delta = st.number_input("Change in available operators", min_value=-100,
                                max_value=100, step=1, value=-1)
        confirm = st.checkbox("Apply this change to synthetic records")
        submit = st.form_submit_button("Apply")
    if submit:
        try:
            result = apply_staffing_change(line, day, int(delta), confirm)
            st.session_state["staffing_result"] = result
            st.rerun()
        except ValueError as error:
            st.warning(str(error))
    if "staffing_result" in st.session_state:
        st.info(st.session_state.pop("staffing_result"))

with chat:
    st.caption("Ask about stock shortages, staffing, capacity or delayed deliveries. "
               "Offline answers are based on numerical calculations; optional LLM summaries "
               "use the selected response language.")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    if st.button("Clear conversation"):
        st.session_state.chat = []
        st.rerun()
    for role, message in st.session_state.chat:
        with st.chat_message(role):
            st.markdown(message)
    if query := st.chat_input("Ask about the manufacturing plan"):
        st.session_state.chat.append(("user", query))
        with st.chat_message("user"):
            st.markdown(query)
        with st.chat_message("assistant"):
            try:
                with st.status("Analyzing planning data") as status:
                    result = graph.invoke({
                        "messages": [HumanMessage(content=query)], "user_query": query,
                        "target_date": day, "language": language,
                        "agent_traces": [], "reports": {},
                    })
                    for trace in result.get("agent_traces", []):
                        st.write(trace["sender"])
                    status.update(label="Analysis complete", state="complete")
                answer = result["final_answer"]
                st.markdown(answer)
                st.session_state.chat.append(("assistant", answer))
                with st.expander("Agent findings"):
                    for trace in result.get("agent_traces", []):
                        st.write(trace["sender"], trace["content"])
                with st.expander("Structured report"):
                    report = result["reports"]["final_report_obj"]
                    for section in report.sections:
                        st.write(section.title)
                        for table in section.tables:
                            if table.rows:
                                st.dataframe(pd.DataFrame(table.rows), hide_index=True)
            except Exception:
                st.error("Analysis failed. Check the local data and configuration.")
