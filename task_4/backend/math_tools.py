"""Bounded exact arithmetic and linear systems. Never parse/evaluate arbitrary Python or SymPy text."""
from __future__ import annotations
import ast
import re
import math
from fractions import Fraction
from sympy import Matrix, Rational, linsolve, symbols

class UnsupportedMath(ValueError):
    """A claim cannot be verified by the supported mathematical grammar."""


def _tree(text: str):
    if not isinstance(text,str) or len(text)>120 or not re.fullmatch(r'[0-9a-zA-Z_.,()+*/\- \t]+',text.strip()):
        raise UnsupportedMath('Expression outside supported grammar')
    try:
        tree=ast.parse(text.strip(),mode='eval')
    except SyntaxError as exc:
        raise UnsupportedMath('Invalid expression') from exc
    if sum(1 for _ in ast.walk(tree))>60:
        raise UnsupportedMath('Expression too complex')
    return tree.body


def _bounded(value: Fraction) -> Fraction:
    if max(value.numerator.bit_length(),value.denominator.bit_length())>256:
        raise UnsupportedMath('Numeric bound exceeded')
    return value


def _literal(text, node):
    source=ast.get_source_segment(text,node)
    if not source or len(source)>60 or not re.fullmatch(r'(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)',source):
        raise UnsupportedMath('Only bounded decimal literals are supported')
    return _bounded(Fraction(source))


def exact_math(text: str) -> Fraction:
    """Exact rational results for arithmetic, integer powers, roots and counting functions."""
    text=text.strip()
    def visit(node):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            return _literal(text,node)
        if isinstance(node,ast.UnaryOp) and type(node.op) in (ast.UAdd,ast.USub):
            return _bounded(visit(node.operand)*(-1 if isinstance(node.op,ast.USub) else 1))
        if isinstance(node,ast.BinOp):
            a,b=visit(node.left),visit(node.right)
            if isinstance(node.op,ast.Add): return _bounded(a+b)
            if isinstance(node.op,ast.Sub): return _bounded(a-b)
            if isinstance(node.op,ast.Mult): return _bounded(a*b)
            if isinstance(node.op,ast.Div): return _bounded(a/b)
            if isinstance(node.op,ast.Pow) and b.denominator==1 and abs(b)<=12:
                return _bounded(a**int(b))
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and not node.keywords:
            name=node.func.id; args=[visit(x) for x in node.args]
            if name=='sqrt' and len(args)==1 and args[0]>=0:
                a=args[0]; n,d=math.isqrt(a.numerator),math.isqrt(a.denominator)
                if n*n==a.numerator and d*d==a.denominator: return Fraction(n,d)
                raise UnsupportedMath('Non-rational square root; use a symbolic or approximate explanation')
            if all(a.denominator==1 and 0<=a<=50 for a in args):
                ints=list(map(int,args))
                if name=='factorial' and len(ints)==1: return _bounded(Fraction(math.factorial(ints[0])))
                if name in ('comb','perm') and len(ints)==2 and ints[1]<=ints[0]:
                    return _bounded(Fraction((math.comb if name=='comb' else math.perm)(*ints)))
        raise UnsupportedMath('Unsupported operation')
    return visit(_tree(text))


def solve_linear(equations: list[str], variables: list[str]) -> dict[str,Fraction]:
    """Solve a small rational linear system; reject nonlinear and underdetermined systems."""
    if not 1<=len(variables)<=2 or len(set(variables))!=len(variables) or any(v not in ('x','y') for v in variables):
        raise UnsupportedMath('Use x and/or y as variables')
    if not 1<=len(equations)<=3:
        raise UnsupportedMath('Use one to three equations')
    # Each AST is reduced to [constant, coefficient_x, coefficient_y].
    def linear(text):
        text=text.strip(); width=len(variables)+1
        def visit(node):
            if isinstance(node,ast.Name) and node.id in variables:
                v=[Fraction(0)]*width; v[variables.index(node.id)+1]=Fraction(1); return v
            if isinstance(node,ast.Constant) and type(node.value) in (int,float):
                return [_literal(text,node)]+[Fraction(0)]*(width-1)
            if isinstance(node,ast.UnaryOp) and type(node.op) in (ast.UAdd,ast.USub):
                return [_bounded(a*(-1 if isinstance(node.op,ast.USub) else 1)) for a in visit(node.operand)]
            if isinstance(node,ast.BinOp):
                a,b=visit(node.left),visit(node.right)
                if isinstance(node.op,ast.Add): return [_bounded(x+y) for x,y in zip(a,b)]
                if isinstance(node.op,ast.Sub): return [_bounded(x-y) for x,y in zip(a,b)]
                if isinstance(node.op,ast.Mult):
                    if not any(a[1:]): return [_bounded(a[0]*y) for y in b]
                    if not any(b[1:]): return [_bounded(b[0]*x) for x in a]
                if isinstance(node.op,ast.Div) and not any(b[1:]): return [_bounded(x/b[0]) for x in a]
            raise UnsupportedMath('Not a supported linear expression')
        return visit(_tree(text))
    rows=[]; rhs=[]
    for equation in equations:
        if equation.count('=')!=1: raise UnsupportedMath('Expected one equals sign')
        lhs, right=equation.split('='); a,b=linear(lhs),linear(right)
        row=[_bounded(x-y) for x,y in zip(a,b)]
        rows.append([Rational(x.numerator,x.denominator) for x in row[1:]])
        rhs.append(Rational(-row[0].numerator,row[0].denominator))
    syms=symbols(' '.join(variables),seq=True)
    solutions=linsolve((Matrix(rows),Matrix(rhs)),syms)
    if len(solutions)!=1: raise UnsupportedMath('No unique solution')
    values=next(iter(solutions))
    if any(not v.is_Rational for v in values): raise UnsupportedMath('No unique rational solution')
    return {name:_bounded(Fraction(int(v.p),int(v.q))) for name,v in zip(variables,values)}
