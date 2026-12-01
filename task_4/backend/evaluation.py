"""Framework-independent benchmark loading and evaluation."""
import json
from typing import Callable
from .config import BASE_DIR
from .agent import ReasoningAgent
from .groq_client import Usage, ProviderError
from .math_engine import equivalent


def load_benchmark() -> list[dict]:
    path=BASE_DIR/"test_cases.json"
    with path.open(encoding="utf-8") as f:
        cases=json.load(f)
    extended=BASE_DIR/"benchmark_extended.json"
    if extended.exists():
        with extended.open(encoding="utf-8") as f:
            additional=json.load(f)
        if not isinstance(cases,list) or not isinstance(additional,list):
            raise ValueError("Benchmark files must contain lists.")
        cases=cases+additional
    if not isinstance(cases,list) or not cases or any(not isinstance(c,dict) or not isinstance(c.get("question"),str) or "expected_answer" not in c for c in cases):
        raise ValueError("test_cases.json must contain question and expected_answer fields.")
    return cases


def run_benchmark(
    agent: ReasoningAgent,
    cases: list[dict],
    usage: Usage,
    repair: bool = False,
    progress: Callable[[int, int], None] | None = None,
    verified: bool = True,
) -> tuple[list[dict], str | None]:
    """Return completed rows and an optional error; never depend on UI widgets."""
    rows = []
    for index, case in enumerate(cases, 1):
        if progress:
            progress(index - 1, len(cases))
        expected = str(case["expected_answer"])
        try:
            result = agent.solve(case["question"], [], usage, retry=repair, verified=verified)
        except (ProviderError, ValueError) as exc:
            return rows, f"Benchmark stopped at question {index}: {exc}"
        rows.append({
            "ID": case.get("id", str(index)),
            "Category": case.get("category", "unknown"),
            "Question": case["question"],
            "Expected": expected,
            "Got": result.solution.final_answer,
            "Match": equivalent(expected, result.solution.final_answer),
            "First pass": result.first_answer is not None and equivalent(expected, result.first_answer),
            "Score": result.score,
            "Verification": result.status,
            "Latency (s)": round(result.latency, 3),
            "API calls": result.requests,
            "Tokens": result.tokens,
            "Retries": result.retries,
        })
    return rows, None
