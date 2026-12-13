"""Offline regression checks for generated manufacturing data and orchestration."""
import os
import unittest
from unittest.mock import patch

from langchain_core.messages import HumanMessage

from src.agents import apply_staffing_change, run_replan_agent
from src.data_loader import load_data_context
from src.graph import graph
from src.tools import (
    compute_line_capacity_for_date,
    compute_manpower_gaps_for_date,
    compute_max_producible_per_product,
    compute_rm_requirements_for_plan,
)


class ManufacturingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        environment = patch.dict(os.environ, {
            "OPENAI_API_KEY": "", "LANGCHAIN_API_KEY": "", "LANGSMITH_API_KEY": "",
            "LANGSMITH_TRACING": "false",
        })
        environment.start()
        cls.addClassCleanup(environment.stop)
        from generate_data import main
        main()
        cls.ctx = load_data_context()
        cls.day = str(cls.ctx.prod_plan["date"].min())

    def test_material_requirements(self):
        rows = compute_rm_requirements_for_plan(self.ctx, self.day)
        self.assertEqual(len(rows), 10)
        self.assertTrue((rows["required_qty"] > 0).all())
        self.assertTrue((rows["shortage_qty"] >= 0).all())

    def test_production_capacity(self):
        rows = compute_line_capacity_for_date(self.ctx, self.day)
        self.assertEqual(len(rows), 10)
        self.assertTrue((rows["required_operators"] >= 1).all())
        self.assertTrue((rows["available_operators"] >= 0).all())

    def test_no_plan(self):
        self.assertTrue(compute_rm_requirements_for_plan(self.ctx, "1900-01-01").empty)
        self.assertTrue(compute_manpower_gaps_for_date(self.ctx, "1900-01-01").empty)

    def test_material_limited_output(self):
        result = compute_max_producible_per_product(self.ctx)
        self.assertEqual(set(result["product_id"]), {"P1", "P2"})
        self.assertTrue((result["max_producible_units"] >= 0).all())

    def test_replan_requires_explicit_permission(self):
        with self.assertRaises(ValueError):
            apply_staffing_change("L1", self.day, -1, False)
        result = run_replan_agent({"user_query": "Two absent", "target_date": self.day})
        self.assertIn("No records modified", result["agent_traces"][0]["content"])

    def test_graph_preserves_all_reports(self):
        result = graph.invoke({
            "user_query": "Summarize manufacturing risks",
            "messages": [HumanMessage(content="Summarize manufacturing risks")],
            "target_date": self.day, "language": "English", "agent_traces": [], "reports": {},
        })
        self.assertTrue(result["final_answer"])
        for key in ("rm_req_df", "line_cap_df", "manpower_gaps_df", "in_transit_df", "final_report_obj"):
            self.assertIn(key, result["reports"])


if __name__ == "__main__":
    unittest.main()
