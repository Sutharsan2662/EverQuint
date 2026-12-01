"""Independent formulation, bounded execution and conservative evidence scoring."""
from dataclasses import dataclass
import re
from .schemas import IndependentPlan, Solution
from .math_engine import IndependentResult, independent_solve, equivalent, quantity, normalize_answer
from .math_tools import exact_math, solve_linear
from .verifier import Check, verify


@dataclass
class Evidence:
    result: IndependentResult | None = None
    plan: IndependentPlan | None = None
    grounded: bool = False
    note: str = "No independent solver matched."


def _norm(text):
    return ' '.join(text.casefold().split())


def _numbers(text):
    return set(re.findall(r'\d+(?:\.\d+)?', text.replace(',', '')))


def _display(v):
    # Exact terminating decimals are easier to read; retain nonterminating fractions.
    n, d = v.numerator, v.denominator
    for places in range(13):
        scale = 10**places
        if scale % d == 0:
            k = abs(n)*(scale//d)
            if not places: return str(n//d)
            whole, frac = divmod(k, scale)
            return ('-' if n<0 else '')+f'{whole}.{frac:0{places}d}'
    return str(v)


def compute_plan(question: str, plan: IndependentPlan) -> Evidence:
    if plan.kind == 'unsupported':
        return Evidence(plan=plan, note='Independent formulator abstained: '+plan.method)
    grounded = all(_norm(q) in _norm(question) for q in plan.source_quotes) and _numbers(question) <= _numbers(' '.join(plan.source_quotes))
    if not grounded:
        return Evidence(plan=plan, note='Independent formulation did not cite all numeric givens using matching source excerpts.')
    try:
        if plan.kind == 'linear':
            variables = sorted(set(re.findall(r'\b[xy]\b', ' '.join(plan.equations))))
            values = solve_linear(plan.equations, variables)
            computed = [values[o.variable] for o in plan.outputs]
        else:
            # Do not accept a bare number as evidence of independent computation.
            if any(re.fullmatch(r'[+\-]?\s*\d+(?:\.\d+)?', o.expression.strip()) for o in plan.outputs):
                raise ValueError('Bare numeric result')
            computed = [exact_math(o.expression) for o in plan.outputs]
        parts = []
        for o, v in zip(plan.outputs, computed):
            unit = o.unit.strip()
            # Units are presentation only; never interpreted as code.
            value = f'{_display(v)} {unit}'.strip()
            if len(plan.outputs)>1:
                value = f'{o.label.strip()}: {value}'
            parts.append(value)
        return Evidence(IndependentResult('; '.join(parts), 'Blind Groq formulation + local Python/SymPy computation'), plan, True,
                        'Independent mathematical formulation executed locally; its interpretation is still model-derived.')
    except (ValueError, ArithmeticError, KeyError, RecursionError):
        return Evidence(plan=plan, grounded=True, note='Independent formulation could not be executed by the supported bounded math tools.')


def local_evidence(question):
    result = independent_solve(question)
    return Evidence(result=result, grounded=result is not None,
                    note='Deterministic question template matched.' if result else 'No deterministic template matched.')


def _parts(answer):
    # Multi-output answer labels must match; do not accept swapped values.
    chunks = answer.split(';')
    if len(chunks)>1:
        if any(':' not in c for c in chunks): return None
        pairs = [(normalize_answer(c.split(':',1)[0]), quantity(c.split(':',1)[1])) for c in chunks]
        if len({k for k,v in pairs})!=len(pairs) or any(v is None for k,v in pairs): return None
        return dict(pairs)
    # An option label requires mapping to the original choices; abstain rather than strip it.
    q = quantity(answer)
    return {'':q} if q is not None else None


def compare(expected, actual):
    if equivalent(expected,actual): return 'pass', 'The independent computed answer agrees with the final answer.', None
    a,b = _parts(expected),_parts(actual)
    if a is None or b is None or a.keys()!=b.keys():
        return 'unverified','Answer formatting or output labels could not be compared safely.',None
    if any(a[k][1]!=b[k][1] for k in a):
        return 'fail','Output units differ from the independent formulation.',False
    if any(a[k][0]!=b[k][0] for k in a):
        return 'fail','Computed numerical values disagree.',True
    return 'pass','All comparable values and units agree.',True


def _compact(s): return re.sub(r'\s+', '', s.casefold())


def assess(question: str, solution: Solution, evidence: Evidence) -> list[Check]:
    old, _ = verify(question, solution)
    math = old[1]
    ind = evidence.result
    plan = evidence.plan
    checks = []
    status, detail, unit_match = ('unverified', evidence.note, None)
    if ind:
        status, detail, unit_match = compare(ind.answer, solution.final_answer)
        detail += f' Independent result: {ind.answer}. {evidence.note}'
    checks.append(Check('Independent answer agreement', status, detail, 30))
    checks.append(Check('Input grounding', 'pass' if evidence.grounded else 'unverified',
                        ('Verbatim excerpts cover numerical givens; this does not prove correct interpretation.' if plan else 'A deterministic template matched the complete question.') if evidence.grounded else evidence.note, 15))
    corroborated = False
    if ind and plan:
        if plan.kind=='expression':
            actual = {_compact(c.expression) for c in solution.calculations}
            corroborated = all(_compact(o.expression) in actual for o in plan.outputs)
        elif plan.kind=='linear':
            expected = {_compact(e) for e in plan.equations}
            corroborated = any(expected == {_compact(e) for e in c.equations} for c in solution.equation_checks)
    checks.append(Check('Method corroboration', 'pass' if corroborated else 'unverified',
                        'Both formulations used matching expressions or equations.' if corroborated else 'No exact method match established; equivalent alternative methods may still be correct.', 20))
    checks.append(Check('Mathematical evidence', math.status, math.detail,25))
    if ind and status=='pass' and unit_match is None:
        a,b=_parts(ind.answer),_parts(solution.final_answer)
        if a is not None and b is not None and a.keys()==b.keys(): unit_match=all(a[k][1]==b[k][1] for k in a)
    checks.append(Check('Output units and consistency', 'pass' if unit_match is True and status=='pass' else 'fail' if unit_match is False else 'unverified',
                        'Comparable quantities and units match.' if unit_match is True and status=='pass' else 'Output unit mismatch.' if unit_match is False else 'No independently comparable complete quantity/units established.', 10))
    return checks
