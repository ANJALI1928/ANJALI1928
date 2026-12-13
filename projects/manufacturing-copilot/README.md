# Agentic Manufacturing Copilot

A manufacturing planning prototype that uses LangGraph to route natural-language questions to inventory, production, supplier and replanning agents. Deterministic tools calculate material requirements, line capacity and manpower gaps from generated data. Optional OpenAI calls interpret those calculations rather than replace them.

## Architecture

```mermaid
flowchart TD
    Q[Manufacturing question] --> O[Orchestrator]
    O --> R[Replanning agent]
    O --> I[Inventory agent]
    O --> P[Production agent]
    O --> S[Supplier agent]
    R --> F[Structured report]
    I --> F
    P --> F
    S --> F
    D[Synthetic manufacturing tables] --> I
    D --> P
    D --> S
```

The graph executes the relevant domain agents in sequence and combines their reports. The dashboard displays material shortages, line utilization, operator gaps and inbound purchase orders. Staffing changes are made only through an explicit, confirmed control, not through an LLM-generated instruction.

## Local execution

Use Python 3.11 from this directory.

```bash
python -m venv .venv
# Activate the virtual environment for your operating system.
python -m pip install -r requirements.txt
python generate_data.py
python -m unittest discover -s tests -v
streamlit run app.py --server.address 127.0.0.1
```

No API credentials are needed for the offline calculations and regression tests. Copy `.env.example` to `.env` to enable optional OpenAI model summaries. LangSmith tracing is disabled by default; enable it only with non-sensitive inputs.

## Source layout

| File | Role |
| --- | --- |
| [app.py](app.py) | Streamlit assistant, dashboard and staffing scenario |
| [generate_data.py](generate_data.py) | Nine synthetic manufacturing tables |
| [src/graph.py](src/graph.py) | Conditional LangGraph routing and report aggregation |
| [src/agents.py](src/agents.py) | Domain agents and optional model summaries |
| [src/tools.py](src/tools.py) | Material, capacity and staffing calculations |
| [src/data_loader.py](src/data_loader.py) | Typed data context and CSV loading |
| [src/state.py](src/state.py), [src/models.py](src/models.py) | Shared graph state and structured reports |
| [tests/](tests/) | Offline regression checks |

## Scope

This is a public portfolio adaptation of the supplied manufacturing copilot prototype. It preserves the original domain-agent architecture, synthetic data model and core planning calculations, with a simplified Streamlit interface and explicit staffing confirmation. Original chat histories, trace logs, environment files and supplied CSVs are excluded. The published version generates fresh local data and does not persist conversations.

The independent material-limit calculations do not solve a joint production allocation problem. The demo is not connected to manufacturing systems and is not a production planning optimizer. The tests validate offline computation and graph execution, not live model accuracy or factory performance.
