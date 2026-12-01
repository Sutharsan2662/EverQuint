import unittest
from backend.schemas import IndependentPlan, Solution
from backend.semantic_verifier import compute_plan, compare, assess, local_evidence

QUESTION = 'Calculate the compound interest on ₹50,000 at 8% per annum for 3 years, compounded annually.'

def plan(expression='50000*((1+8/100)**3-1)', quotes=None, unit='INR'):
    return IndependentPlan(kind='expression',source_quotes=quotes if quotes is not None else [QUESTION],method='Annual compounding, subtract principal.',outputs=[{'expression':expression,'unit':unit}])

def solution(answer='₹12,985.60', expression='50000*((1+8/100)**3-1)', result='12985.6'):
    return Solution(category='Interest',plan=['Apply compound interest'],formulas=[],steps=['Compute interest.'],calculations=[{'expression':expression,'result':result}],final_answer=answer,assumptions=[])

class SemanticTests(unittest.TestCase):
    def test_unseen_compound_interest(self):
        e=compute_plan(QUESTION,plan())
        self.assertIsNotNone(e.result)
        checks=assess(QUESTION,solution(),e)
        self.assertEqual([c.status for c in checks],['pass']*5)
        self.assertEqual(sum(c.weight for c in checks if c.status=='pass'),100)
    def test_wrong_final_answer(self):
        checks=assess(QUESTION,solution('₹12,000'),compute_plan(QUESTION,plan()))
        self.assertEqual(checks[0].status,'fail')
    def test_alternative_method(self):
        checks=assess(QUESTION,solution(expression='50000*0.259712'),compute_plan(QUESTION,plan()))
        self.assertEqual(checks[0].status,'pass')
        self.assertEqual(checks[2].status,'unverified')
        self.assertEqual(sum(c.weight for c in checks if c.status=='pass'),80)
    def test_unsafe_or_unsupported(self):
        for expr in ['__import__("os")','12985.6','2**999','1/0']:
            with self.subTest(expr=expr): self.assertIsNone(compute_plan(QUESTION,plan(expr)).result)
    def test_source_grounding(self):
        self.assertIsNone(compute_plan(QUESTION,plan(quotes=['₹50,000'])).result)
        self.assertIsNone(compute_plan(QUESTION,plan(quotes=['₹50,000 at 9% for 3 years'])).result)
    def test_multi_answer_labels(self):
        q='A father is three times as old as his son. After 10 years he will be twice as old. Find their present ages.'
        p=IndependentPlan(kind='linear',source_quotes=[q],method='Linear system',equations=['x=3*y','x+10=2*(y+10)'],outputs=[{'variable':'x','label':'Father','unit':'years'},{'variable':'y','label':'Son','unit':'years'}])
        e=compute_plan(q,p)
        self.assertEqual(compare(e.result.answer,'Son: 10 years; Father: 30 years')[0],'pass')
        self.assertEqual(compare(e.result.answer,'Son: 30 years; Father: 10 years')[0],'fail')
    def test_unit_mismatch(self):
        self.assertEqual(compare('12 km/h','12 mph')[0],'fail')
        self.assertEqual(compare('12 km/h','about twelve')[0],'unverified')
    def test_abstention(self):
        e=compute_plan('What is the speed?',IndependentPlan(kind='unsupported',method='Distance missing.'))
        self.assertIsNone(e.result)
        self.assertEqual(assess(QUESTION,solution(),e)[0].status,'unverified')
    def test_template(self):
        q='A train travels 240 km in 4 hours. What is its average speed?'
        self.assertEqual(local_evidence(q).result.answer,'60 km/h')

if __name__=='__main__': unittest.main()
