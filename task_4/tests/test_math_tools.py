import unittest
from fractions import Fraction
from backend.math_tools import exact_math, solve_linear, UnsupportedMath
from backend.schemas import Solution
from backend.verifier import verify

class MathToolTests(unittest.TestCase):
    def test_exact_calculations(self):
        for expression, expected in [('10000*(1+10/100)**2-10000',2100),('factorial(6)/(factorial(3)*factorial(2))',60),('comb(8,3)',56),('perm(8,3)',336),('sqrt(9**2+12**2)',15),('1/12+1/18+1/36',Fraction(1,6)),('5/8*4/7',Fraction(5,14))]:
            with self.subTest(expression=expression): self.assertEqual(exact_math(expression),expected)
    def test_rejected_expressions(self):
        for expression in ['__import__("os")','2**1000000','factorial(1000000)','(1).__class__','1//2','sqrt(2)','[1,2]','1e1000000']:
            with self.subTest(expression=expression), self.assertRaises((ValueError,OverflowError)):
                exact_math(expression)
    def test_linear(self):
        self.assertEqual(solve_linear(['x=3*y','x+10=2*(y+10)'],['x','y']),{'x':30,'y':10})
        self.assertEqual(solve_linear(['3*x+7=46'],['x']),{'x':13})
        for equations,variables in [(['x*y=10'],['x','y']),(['x+y=10'],['x','y']),(['x=1','x=2'],['x'])]:
            with self.assertRaises(UnsupportedMath): solve_linear(equations,variables)
    def test_verifier(self):
        data=dict(category='Algebra',plan=['Solve'],formulas=[],steps=['Solve system'],calculations=[],final_answer='13',assumptions=[],equation_checks=[{'equations':['3*x+7=46'],'values':{'x':'13'}}])
        s=Solution.model_validate(data)
        checks,_=verify('Solve 3x+7=46',s)
        self.assertEqual([c.status for c in checks],['unverified','pass'])
        data['equation_checks'][0]['values']['x']='12'
        checks,_=verify('Solve 3x+7=46',Solution.model_validate(data))
        self.assertEqual(checks[1].status,'fail')
        data['equation_checks']=[];data['calculations']=[{'expression':'sqrt(2)','result':'1.414'}]
        self.assertEqual(verify('Unknown',Solution.model_validate(data))[0][1].status,'unverified')
    def test_undefined_division(self):
        with self.assertRaises(ZeroDivisionError): exact_math('1/0')

if __name__=='__main__': unittest.main()
