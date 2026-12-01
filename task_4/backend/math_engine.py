"""Safe arithmetic, answer matching, and deterministic problem templates."""
from __future__ import annotations
import ast
import re
from dataclasses import dataclass, field
from fractions import Fraction


def safe_math(expression: str) -> Fraction:
    """Evaluate bounded arithmetic, without eval/exec or arbitrary code."""
    expression = expression.strip()
    if len(expression) > 120 or not re.fullmatch(r"[0-9.()+*/\- \t]+", expression):
        raise ValueError("Unsupported arithmetic")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 60:
        raise ValueError("Expression too complex")

    def visit(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            source = ast.get_source_segment(expression, node)
            value = Fraction(source or str(node.value))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                value = a + b
            elif isinstance(node.op, ast.Sub):
                value = a - b
            elif isinstance(node.op, ast.Mult):
                value = a * b
            else:
                value = a / b
        else:
            raise ValueError("Unsupported arithmetic operation")
        if value.numerator.bit_length() > 256 or value.denominator.bit_length() > 256:
            raise ValueError("Numeric limit exceeded")
        return value

    return visit(tree.body)


def display_number(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return str(value)


def normalize_answer(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold().replace("**", "").replace("–", "-").replace("—", "-").strip()).rstrip(".! ")


UNIT_ALIASES = {
    "": "", "metre": "m", "metres": "m", "meter": "m", "meters": "m", "m": "m", "minute": "minute", "minutes": "minute", "min": "minute", "committee": "committee", "committees": "committee", "way": "way", "ways": "way", "%": "%", "percent": "%", "percentage": "%",
    "$": "usd", "dollar": "usd", "dollars": "usd", "usd": "usd",
    "₹": "inr", "rupee": "inr", "rupees": "inr", "inr": "inr", "rs": "inr",
    "km/h": "km/h", "kmph": "km/h", "kph": "km/h", "kilometers per hour": "km/h", "kilometres per hour": "km/h", "km per hour": "km/h",
    "mph": "mph", "mi/h": "mph", "miles per hour": "mph",
    "g": "g", "gram": "g", "grams": "g", "kg": "kg", "kilograms": "kg", "kilogram": "kg",
    "cm": "cm", "centimetres": "cm", "centimeters": "cm", "centimetre": "cm", "centimeter": "cm", "student": "student", "students": "student", "second": "second", "seconds": "second", "sec": "second", "s": "second", "litre": "litre", "litres": "litre", "liter": "litre", "liters": "litre", "l": "litre", "year": "year", "years": "year", "arrangement": "arrangement", "arrangements": "arrangement", "day": "day", "days": "day", "hour": "hour", "hours": "hour", "hr": "hour", "hrs": "hour",
    "people": "person", "persons": "person", "person": "person",
    "chocolate": "chocolate", "chocolates": "chocolate", "balloon": "balloon", "balloons": "balloon",
    "piece of fruit": "fruit", "pieces of fruit": "fruit", "fruit": "fruit", "fruits": "fruit",
}


def quantity(text: str):
    text = normalize_answer(text).replace(",", "")
    match = re.fullmatch(r"([$₹])?\s*([-+]?\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?)\s*(.*)", text)
    if not match:
        return None
    prefix, number, unit = match.groups()
    if prefix and unit and UNIT_ALIASES.get(unit) != UNIT_ALIASES[prefix]:
        return None
    unit = UNIT_ALIASES.get(prefix or unit)
    if unit is None:
        return None
    try:
        value = safe_math(number)
    except (ValueError, SyntaxError, ZeroDivisionError):
        return None
    if unit == "kg":
        value, unit = value * 1000, "g"
    return value, unit


def equivalent(expected: str, actual: str) -> bool:
    """Conservative comparison: exact normalized text, compatible quantity or slot."""
    a, b = normalize_answer(expected), normalize_answer(actual)
    if a == b:
        return True
    # Recognize explicit people-count answers with redundant set-membership wording.
    # Full match only: never accept extra numbers, negation, or a conflicting unit.
    def count_people(s):
        m = re.fullmatch(r"(\d+) (?:people|persons)(?: (?:like|prefer|enjoy) both(?: coffee and tea| tea and coffee| beverages| drinks)?| who (?:like|prefer|enjoy) both(?: coffee and tea| tea and coffee| beverages| drinks)?)?", s)
        return int(m[1]) if m else None
    pa, pb = count_people(a), count_people(b)
    if pa is not None and pb is not None:
        return pa == pb
    qa, qb = quantity(a), quantity(b)
    if qa is not None and qb is not None:
        return qa == qb
    # Compare time values independently of spacing and AM/PM capitalization.
    def clock(s):
        m = re.fullmatch(r"(\d{1,2}):(\d{2})\s*(am|pm)", s)
        if not m:
            return None
        h, minute = int(m[1]), int(m[2])
        return (h % 12 + (12 if m[3] == "pm" else 0)) * 60 + minute if 1 <= h <= 12 and minute < 60 else None
    ca, cb = clock(a), clock(b)
    if ca is not None and cb is not None:
        return ca == cb
    # Accept the original benchmark's full sentence or a single bare slot.
    def slot(s):
        m = re.fullmatch(r"(?:only the )?(\d{2}:\d{2})\s*-\s*(\d{2}:\d{2})(?: slot can fit the \d+-minute meeting| only)?", s)
        return (m[1], m[2]) if m else None
    return slot(a) is not None and slot(a) == slot(b)


@dataclass
class IndependentResult:
    answer: str
    method: str
    kind: str = "none"
    values: dict = field(default_factory=dict)


def independent_solve(question: str) -> IndependentResult | None:
    """Only solve explicitly supported templates; abstain on other wording."""
    q = " ".join(question.strip().split()).lower()
    if any(len(n) > 12 for n in re.findall(r"\d+", q)):
        return None
    # Narrow full-match patterns intentionally prevent applying formulas to
    # questions with extra conditions the rule engine does not understand.
    m = re.fullmatch(r"out of (\d+) people, (\d+) like coffee and (\d+) like tea\. if (\d+) (?:people )?like neither, how many (?:people )?like both(?: coffee and tea)?\?", q)
    if m:
        total, coffee, tea, neither = map(int, m.groups())
        both = coffee + tea - (total - neither)
        if min(total, coffee, tea, neither, both, coffee-both, tea-both) >= 0 and total >= neither:
            return IndependentResult(f"{both} people", "Inclusion-exclusion", "sets", {"total": total, "coffee_only": coffee-both, "tea_only": tea-both, "both": both, "neither": neither})
    m = re.fullmatch(r"a (?:train|car) travels (\d+(?:\.\d+)?) (km|miles) in (\d+(?:\.\d+)?) hours\. (?:what is its average speed|find its average speed)(?: in miles per hour)?[?.]", q)
    if m:
        distance, hours = Fraction(m[1]), Fraction(m[3])
        if hours > 0:
            speed = distance / hours
            unit = "km/h" if m[2] == "km" else "mph"
            return IndependentResult(f"{display_number(speed)} {unit}", "Distance ÷ time", "speed", {"distance": float(distance), "hours": float(hours), "speed": float(speed), "unit": unit})
    m = re.fullmatch(r"a can complete a task in (\d+) days and b in (\d+) days\. how long will they take together\?", q)
    if m and int(m[1]) > 0 and int(m[2]) > 0:
        a, b = int(m[1]), int(m[2]); rate = Fraction(1,a)+Fraction(1,b)
        return IndependentResult(f"{display_number(1/rate)} days", "1 ÷ combined work rate", "work", {"a": float(Fraction(1,a)), "b": float(Fraction(1,b)), "combined": float(rate)})
    m = re.fullmatch(r"an item (?:purchased|bought) for ₹([\d,]+) is sold for ₹([\d,]+)\. (?:find|calculate) the profit percentage[?.]", q)
    if m:
        cost, selling = (int(v.replace(",", "")) for v in m.groups())
        if cost > 0 and selling >= cost:
            return IndependentResult(f"{display_number(Fraction((selling-cost)*100,cost))}%", "Profit ÷ cost × 100", "profit", {"cost": cost, "selling": selling, "profit": selling-cost})
    m = re.fullmatch(r"if john buys (\d+) notebooks at \$(\d+(?:\.\d+)?) each and (\d+) pens at \$(\d+(?:\.\d+)?) each, how much does he spend in total\?", q)
    if m:
        total = int(m[1])*Fraction(m[2])+int(m[3])*Fraction(m[4])
        return IndependentResult(f"${display_number(total)}", "Sum of item quantities × prices")
    m = re.fullmatch(r"a movie starts at (\d{1,2}):(\d{2}) (am|pm) and runs for (\d+) hour(?:s)? and (\d+) minutes\. what time does the movie end\?", q)
    if m and 1 <= int(m[1]) <= 12 and int(m[2]) < 60:
        minutes = ((int(m[1])%12 + (12 if m[3]=="pm" else 0))*60+int(m[2])+int(m[4])*60+int(m[5]))%1440
        h, minute = divmod(minutes,60)
        return IndependentResult(f"{h%12 or 12}:{minute:02d} {'PM' if h>=12 else 'AM'}", "Clock arithmetic")
    m = re.fullmatch(r"a recipe requires (\d+) grams of flour\. if i have (\d+(?:\.\d+)?) kilograms, how many grams of flour will be left over\?", q)
    if m:
        left = Fraction(m[2])*1000-int(m[1])
        if left >= 0:
            return IndependentResult(f"{display_number(left)} grams", "Convert kilograms to grams, then subtract")
    m = re.fullmatch(r"a box contains (\d+) chocolates\. if the chocolates are equally distributed among (\d+) children, how many chocolates does each child get\?", q)
    if m and int(m[2]) > 0 and int(m[1])%int(m[2])==0:
        return IndependentResult(f"{int(m[1])//int(m[2])} chocolates", "Equal division")
    m = re.fullmatch(r"a meeting needs (\d+) minutes\. there are free slots: ((?:\d{2}:\d{2}[–—-]\d{2}:\d{2})(?:, \d{2}:\d{2}[–—-]\d{2}:\d{2})*)\. which slots can fit the meeting\?", q)
    if m:
        def mins(s):
            h, minute = map(int,s.split(":")); return 60*h+minute if 0<=h<24 and 0<=minute<60 else -1
        slots = [re.split(r"[–—-]", s) for s in m[2].split(", ")]
        if all(0 <= mins(a) <= mins(b) for a,b in slots):
            matches = [f"{a}-{b}" for a,b in slots if mins(b)-mins(a)>=int(m[1])]
            if len(matches)==1:
                return IndependentResult(matches[0], "Compare each available duration with the requested duration")
    m = re.fullmatch(r"i have (\d+) apples\. i buy twice as many bananas as apples, and then give away half of my bananas\. how many pieces of fruit \(apples and bananas\) do i have left in total\?", q)
    if m:
        return IndependentResult(f"{2*int(m[1])} pieces of fruit", "Twice the apples, halve bananas, add remaining fruit")
    m = re.fullmatch(r"there are (\d+) sets of twins\. if each twin needs (\d+) balloons, how many balloons are needed for all the children\?", q)
    if m:
        return IndependentResult(f"{2*int(m[1])*int(m[2])} balloons", "Two children per set × balloons per child")
    return None
