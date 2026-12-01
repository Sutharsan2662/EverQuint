"""Check independent answer agreement and exact mathematical claims."""
from dataclasses import dataclass
from typing import Literal
from .schemas import Solution
from .math_engine import IndependentResult, independent_solve, equivalent
from .math_tools import exact_math, solve_linear, UnsupportedMath

@dataclass
class Check:
    name: str
    status: Literal['pass','fail','unverified']
    detail: str
    weight: int


def verify(question: str, solution: Solution) -> tuple[list[Check], IndependentResult | None]:
    independent = independent_solve(question)
    if independent is None:
        checks=[Check('Independent answer','unverified','No independent question solver matched. The mathematical claims below can still be checked, but do not establish that the model interpreted the question correctly.',70)]
    else:
        passed=equivalent(independent.answer,solution.final_answer)
        checks=[Check('Independent answer','pass' if passed else 'fail',f'{independent.method}: {independent.answer}',70)]
    passed=[]; failed=[]; unknown=[]
    for calc in solution.calculations:
        try:
            computed=exact_math(calc.expression); claimed=exact_math(calc.result)
            if computed==claimed: passed.append(f'{calc.expression} = {calc.result}')
            else: failed.append(f'{calc.expression} = {computed}, not {calc.result}')
        except ZeroDivisionError:
            failed.append(f'Undefined division in {calc.expression} or {calc.result}')
        except (ValueError,ArithmeticError,RecursionError):
            unknown.append(f'Unsupported calculation: {calc.expression}')
    for claim in solution.equation_checks:
        try:
            actual=solve_linear(claim.equations,list(claim.values))
            expected={k:exact_math(v) for k,v in claim.values.items()}
            display=', '.join(f'{k}={v}' for k,v in actual.items())
            if actual==expected: passed.append('Linear system: '+display)
            else: failed.append('Linear system solves to '+display+', not the claimed values')
        except ZeroDivisionError:
            failed.append('Undefined division in supplied equation system')
        except (ValueError,ArithmeticError,RecursionError):
            unknown.append('Linear system unsupported or does not have a unique rational solution')
    status='fail' if failed else 'unverified' if unknown or not passed else 'pass'
    detail='; '.join([*(f'Passed: {p}' for p in passed),*(f'Failed: {p}' for p in failed),*(f'Unverified: {p}' for p in unknown)]) or 'No mathematical claims supplied.'
    checks.append(Check('Mathematical evidence',status,detail+'. Checks cover supplied claims, not the full solution or interpretation.',30))
    return checks,independent
