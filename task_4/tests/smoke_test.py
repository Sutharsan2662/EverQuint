"""Offline smoke tests. No Groq key or Streamlit required."""
from fractions import Fraction
from backend.config import DEFAULT_QUESTION, EXAMPLES
from backend.schemas import Calculation, Solution
from backend.groq_client import Usage
from backend.math_engine import safe_math, equivalent, independent_solve
from backend.agent import ReasoningAgent
from backend.evaluation import load_benchmark, run_benchmark


def self_test():
    assert safe_math("1/10 + 1/15") == Fraction(1,6)
    assert safe_math("0.1 + 0.2") == Fraction(3,10)
    for bad in ("__import__('os')","2**99","1/0","2//1"):
        try:
            safe_math(bad)
        except (ValueError,SyntaxError,ZeroDivisionError):
            pass
        else:
            raise AssertionError(f"Accepted unsafe expression {bad}")
    assert equivalent("$15.00","15 dollars")
    assert equivalent("700 grams","0.7 kg")
    assert equivalent("9:35 PM","09:35 pm")
    assert equivalent("Only the 11:00–12:00 slot can fit the 60-minute meeting.","11:00-12:00")
    assert not equivalent("8 chocolates","18 chocolates")
    assert not equivalent("8 chocolates","8 balloons")
    assert not equivalent("12 people","12")
    assert independent_solve("An unknown problem") is None
    for name,q in EXAMPLES.items():
        assert independent_solve(q) is not None, name
    try:
        cases=load_benchmark()
    except FileNotFoundError:
        cases=[]
    for c in cases:
        r=independent_solve(c['question'])
        if r is not None:
            assert equivalent(str(c['expected_answer']),r.answer),c['id']
    correct=Solution(category="Sets",plan=["Apply inclusion-exclusion"],formulas=[],steps=["12 + 15 - 15 = 12"],calculations=[Calculation(expression="12+15-15",result="12")],final_answer="12 people",assumptions=[])
    wrong=correct.model_copy(update={"final_answer":"8 people"})
    class MockClient:
        def __init__(self): self.calls=0
        def generate(self,payload,usage):
            self.calls+=1; usage.requests+=1; usage.tokens+=100
            return wrong if self.calls==1 else correct
    result=ReasoningAgent(MockClient()).solve(DEFAULT_QUESTION,[],Usage())
    assert result.score==80 and result.retries==1 and result.first_answer=="8 people"
    assert result.solution.final_answer=="12 people"
    rows, error = run_benchmark(ReasoningAgent(MockClient()), [{"question": DEFAULT_QUESTION, "expected_answer": "12 people"}], Usage(), repair=True)
    assert error is None and len(rows) == 1 and rows[0]["Match"] and not rows[0]["First pass"]
    print(f"Offline smoke tests passed. Benchmark fixtures checked: {len(cases)}. No live API calls made.")


if __name__ == "__main__":
    self_test()
