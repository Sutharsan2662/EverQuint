"""Validated model response contracts."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Calculation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expression: str = Field(min_length=1, max_length=120)
    result: str = Field(min_length=1, max_length=120)


class VisualItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str = Field(min_length=1, max_length=120)
    value: float | None = Field(default=None, ge=0, le=1e15, allow_inf_nan=False)
    detail: str = Field(default="", max_length=160)


class Visualization(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["bars", "sequence", "flow"]
    title: str = Field(min_length=1, max_length=100)
    items: list[VisualItem] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def check_bars(self):
        if self.kind == "bars" and any(item.value is None for item in self.items):
            raise ValueError("Bar charts require a nonnegative numeric value for every item")
        return self


class EquationCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    equations: list[str] = Field(min_length=1, max_length=3)
    values: dict[Literal["x", "y"], str] = Field(min_length=1, max_length=2)

    @model_validator(mode="after")
    def bound_claims(self):
        if any(len(eq)>241 for eq in self.equations) or any(len(v)>120 for v in self.values.values()):
            raise ValueError("Equation claim too long")
        return self


class Solution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: str = Field(min_length=1, max_length=100)
    plan: list[str] = Field(min_length=1, max_length=8)
    formulas: list[str] = Field(max_length=8)
    steps: list[str] = Field(min_length=1, max_length=12)
    calculations: list[Calculation] = Field(max_length=12)
    final_answer: str = Field(min_length=1, max_length=300)
    assumptions: list[str] = Field(max_length=8)

    visualization: Visualization | None = None

    equation_checks: list[EquationCheck] = Field(default_factory=list, max_length=3)


class IndependentOutput(BaseModel):
    """A requested numeric output, not an LLM-provided answer."""
    model_config = ConfigDict(extra="forbid")
    label: str = Field(default="", max_length=60)
    unit: str = Field(default="", max_length=40)
    expression: str = Field(default="", max_length=120)
    variable: Literal["", "x", "y"] = ""


class IndependentPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["expression", "linear", "unsupported"]
    source_quotes: list[str] = Field(default_factory=list, max_length=16)
    method: str = Field(default="", max_length=400)
    equations: list[str] = Field(default_factory=list, max_length=3)
    outputs: list[IndependentOutput] = Field(default_factory=list, max_length=2)

    @model_validator(mode="after")
    def check_plan(self):
        if any(not q.strip() or len(q)>2000 for q in self.source_quotes):
            raise ValueError("Invalid source quote")
        if any(len(eq)>241 for eq in self.equations):
            raise ValueError("Equation too long")
        if self.kind == "unsupported":
            if self.outputs or self.equations:
                raise ValueError("Unsupported plans must abstain")
            return self
        if not self.outputs or not self.source_quotes or not self.method.strip():
            raise ValueError("A computable plan requires source quotes, method and outputs")
        if len(self.outputs)>1 and (any(not o.label.strip() for o in self.outputs) or len({o.label.casefold().strip() for o in self.outputs})!=len(self.outputs)):
            raise ValueError("Multiple answers require distinct labels")
        if self.kind == "expression" and (self.equations or any(not o.expression or o.variable for o in self.outputs)):
            raise ValueError("Expression plans require arithmetic expressions only")
        if self.kind == "linear" and (not self.equations or any(not o.variable or o.expression for o in self.outputs)):
            raise ValueError("Linear plans require equations and output variables")
        return self
