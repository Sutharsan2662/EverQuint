# AptitudeIQ 0.4 — LangGraph + semantic independent verifier

Incremental patch for the modular, web, general-solver and math-tools versions.
Extract into `task_4` (not into a new nested folder). Keep `.env`, `.venv`,
`test_cases.json`, `benchmark_extended.json` and all unchanged backend files.

## Run on Windows (activated virtual environment)

```cmd
uv pip install --no-cache -r requirements-web.txt
python -m unittest tests.test_semantic_verifier tests.test_math_tools tests.test_graph tests.test_web tests.test_general_solver -v
python agent_app_1.py --self-test
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

The legacy Streamlit entry point is still supported if its dependencies are installed.
If a previous Uvicorn server is running, stop it before replacing files.

## Workflow

`START -> solve -> independent -> evaluate -> finish -> END`.
Conditional edges return to solve when a check fails or JSON is invalid, at most once
when Auto-correct is enabled. A successful local deterministic solver skips the blind
Groq call. Otherwise Deep verification (default on) asks Groq to formulate the original
question only, then computes it with the existing bounded Python/SymPy functions.
The independent evidence is reused on repair, not regenerated to match the new answer.
No LangSmith key, LangChain API key, new model download, or arbitrary Python execution.

The original API schema is extended with optional `verified` (default true). Existing
API consumers remain compatible. Groq API key and model are unchanged.

## Evidence rubric (100 possible points)

- Independent answer agreement (30): computed independent quantity matches primary answer.
- Input grounding (15): deterministic template or matching excerpts covering numeric givens.
- Method corroboration (20): independently supplied arithmetic expression or linear system
  exactly matches a primary claim after whitespace normalization. Equivalent alternate
  formulations may earn zero here; template solvers currently do not supply comparable claims.
- Mathematical evidence (25): all supplied primary arithmetic/equation claims pass.
- Output units and consistency (10): comparable complete quantities and units agree.

Missing evidence is unverified, not an incorrect answer. Exact matching of source quotes
is not full semantic verification. Shared model errors can affect both formulations.
Unsupported units, rounded answers, ambiguous labels, multiple-choice labels, nonnumeric
logic, nonlinear equations, >2 outputs and some complex problems may remain unverified.
Do not interpret the score as a probability. An independent formulator error/429 does
not discard an otherwise usable primary solution. No retry on missing evidence alone.

## API usage

1 request for local-template or Fast mode; 2 typical requests for Deep verification on
an unseen numeric question. At most 3 attempted calls with one correction enabled.
A 29-question benchmark can use up to 58 calls without repair; use Fast mode to limit quota.

## Verification of this patch

Standalone semantic verifier and math tools: 14 tests passed in the build environment.
Python compilation and JS syntax checked. LangGraph installation was unavailable in
that environment, so actual graph invocation and web regression tests must be run locally.
No live Groq calls, browser runtime test, deployment or repository mutation performed.
