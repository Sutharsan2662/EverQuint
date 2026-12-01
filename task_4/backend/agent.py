"""Stateful LangGraph orchestration with a bounded repair loop."""
from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Callable, TypedDict
from pydantic import ValidationError
from langgraph.graph import StateGraph, START, END
from .config import MAX_QUESTION, MAX_HINT, MAX_RETRIES
from .schemas import Solution
from .groq_client import GroqClient, Usage, ProviderError
from .math_engine import IndependentResult
from .verifier import Check
from .semantic_verifier import Evidence, local_evidence, compute_plan, assess


@dataclass
class Result:
    question: str
    solution: Solution
    checks: list[Check]
    independent: IndependentResult | None
    latency: float
    requests: int
    tokens: int
    retries: int
    first_answer: str | None
    history: list[str]

    @property
    def score(self) -> int:
        return sum(c.weight for c in self.checks if c.status == 'pass')

    @property
    def status(self) -> str:
        if any(c.status == 'fail' for c in self.checks):
            return 'Needs review'
        if self.checks[0].status == 'pass':
            return 'Answer independently checked'
        return 'Not independently verified'


class Candidate(TypedDict):
    solution: Solution
    checks: list[Check]


class AgentState(TypedDict, total=False):
    question: str
    hints: list[str]
    verified: bool
    max_attempts: int
    attempts: int
    solution: Solution | None
    evidence: Evidence | None
    best: Candidate | None
    feedback: list[str]
    first_answer: str | None
    history: list[str]
    failed: bool
    stop: bool


def _rank(candidate: Candidate):
    checks = candidate['checks']
    return (checks[0].status == 'pass', -sum(c.status == 'fail' for c in checks),
            sum(c.weight for c in checks if c.status == 'pass'))


class ReasoningAgent:
    """Primary solver, blind independent formulation, tools, evidence, conditional repair."""
    def __init__(self, client: GroqClient):
        self.client = client

    def solve(self, question: str, hints: list[str], usage: Usage,
              retry: bool = True, progress: Callable[[str,int],None] | None = None,
              verified: bool = True) -> Result:
        question = question.strip()
        if not question or len(question)>MAX_QUESTION:
            raise ValueError(f'Enter a question of 1–{MAX_QUESTION} characters.')
        if any(len(h)>MAX_HINT for h in hints) or len(hints)>5:
            raise ValueError('Use at most five short hints.')
        notify = progress or (lambda *_: None)
        last_percent = 0
        def update(label, percent):
            nonlocal last_percent
            last_percent = max(last_percent, percent)
            notify(label, last_percent)
        start, requests_before, tokens_before = time.perf_counter(), usage.requests, usage.tokens
        graph = self.build_graph(usage, update)
        state = graph.invoke({'question':question,'hints':hints,'verified':verified,
                              'max_attempts':1+(MAX_RETRIES if retry else 0),'attempts':0,
                              'solution':None,'evidence':None,'best':None,'feedback':[],
                              'first_answer':None,'history':[],'failed':False,'stop':False},
                             config={'recursion_limit':20})
        best = state['best']
        if best is None:
            raise ProviderError('No valid solution was generated. Please retry.')
        evidence = state['evidence']
        return Result(question,best['solution'],best['checks'],evidence.result if evidence else None,
                      time.perf_counter()-start,usage.requests-requests_before,usage.tokens-tokens_before,
                      max(0,state['attempts']-1),state['first_answer'],state['history'])

    def build_graph(self, usage: Usage, update: Callable[[str,int],None]):
        """Build invocation-local graph; no shared state or credentials in graph state."""
        def solve_node(s: AgentState):
            attempt=s['attempts']+1
            update('Planning and solving with Groq' if attempt==1 else 'Repairing failed evidence checks',20 if attempt==1 else 85)
            payload={'question':s['question'],'hints':s['hints']}
            if s['feedback']:
                payload['feedback']=s['feedback']
                if s['solution'] is not None:
                    payload['previous_answer']=s['solution'].final_answer
            try:
                solution=self.client.generate(payload,usage)
            except ValidationError:
                return {'attempts':attempt,'solution':None,'failed':True,
                        'feedback':['Return valid solution JSON matching the requested fields.'],
                        'history':s['history']+['Invalid structured solution response.']}
            except ProviderError as exc:
                if not s['best']: raise
                return {'attempts':attempt,'solution':None,'stop':True,
                        'history':s['history']+[f'Repair unavailable: {exc}']}
            return {'attempts':attempt,'solution':solution,'first_answer':solution.final_answer if attempt==1 else s['first_answer'],
                    'failed':False}

        def route_solution(s: AgentState):
            if s['stop']: return 'finish'
            if s['solution'] is None:
                return 'repair' if s['attempts']<s['max_attempts'] else 'finish'
            return 'independent' if s['evidence'] is None else 'evaluate'

        def independent_node(s: AgentState):
            update('Checking original question independently',48)
            evidence=local_evidence(s['question'])
            if evidence.result is None and s['verified']:
                try:
                    plan=self.client.formulate(s['question'],usage)
                    evidence=compute_plan(s['question'],plan)
                except (ProviderError,ValidationError) as exc:
                    # Keep the primary answer; an unavailable verifier is not a passed check.
                    evidence=Evidence(note='Independent verifier unavailable or returned invalid structured data.' + (f' {exc}' if isinstance(exc,ProviderError) else ''))
            elif evidence.result is None:
                evidence=Evidence(note='Fast mode: independent LLM formulation skipped; no deterministic template matched.')
            update('Independent mathematical computation complete',65)
            return {'evidence':evidence,'history':s['history']+[evidence.note]}

        def evaluate_node(s: AgentState):
            update('Comparing answers, calculations and units',75 if s['attempts']==1 else 94)
            checks=assess(s['question'],s['solution'],s['evidence'])
            failed=[c.detail for c in checks if c.status=='fail']
            candidate={'solution':s['solution'],'checks':checks}
            best=s['best']
            if best is None or _rank(candidate)>=_rank(best): best=candidate
            return {'best':best,'failed':bool(failed),'feedback':failed,
                    'history':s['history']+[f"Attempt {s['attempts']}: {s['solution'].final_answer} — "+('checks failed' if failed else 'no failed checks (some may be unverified)')]}

        def route_evaluation(s: AgentState):
            return 'repair' if s['failed'] and s['attempts']<s['max_attempts'] else 'finish'

        def finish_node(s: AgentState):
            if s['best'] is None: raise ProviderError('The model did not return a valid solution JSON. Please retry.')
            update('Solution ready',100)
            return {}

        builder=StateGraph(AgentState)
        builder.add_node('solve',solve_node)
        builder.add_node('independent',independent_node)
        builder.add_node('evaluate',evaluate_node)
        builder.add_node('finish',finish_node)
        builder.add_edge(START,'solve')
        builder.add_conditional_edges('solve',route_solution,{'repair':'solve','independent':'independent','evaluate':'evaluate','finish':'finish'})
        builder.add_edge('independent','evaluate')
        builder.add_conditional_edges('evaluate',route_evaluation,{'repair':'solve','finish':'finish'})
        builder.add_edge('finish',END)
        return builder.compile()
