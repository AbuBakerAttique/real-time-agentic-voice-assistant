"""Arithmetic without `eval`.

`eval` would run any Python the LLM writes. Here the text is only parsed into a syntax tree, and
we compute the few node types listed below. Everything else is refused.
"""

import ast
import decimal
import operator
import re
from decimal import Decimal

from pydantic import BaseModel, Field

from voiceagent.tools.base import Permission, Tool, ToolError, ToolInput

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SYMBOLS = str.maketrans({"×": "*", "·": "*", "÷": "/", "−": "-", "–": "-"})
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")

_HELP = "Use only numbers, + - * / **, brackets and sqrt(), for example (3 + 4) * 2."


class CalculateInput(ToolInput):
    expression: str = Field(
        min_length=1,
        max_length=200,
        description="Arithmetic with + - * / **, brackets and sqrt(), for example 12*7. "
        "Write 15 percent as 15/100.",
    )


class CalculateOutput(BaseModel):
    result: str  # text, because JSON numbers would lose digits
    rounded: bool


class Calculate(Tool):
    name = "calculate"
    description = "Work out an arithmetic expression exactly."
    Input = CalculateInput
    Output = CalculateOutput
    permission = Permission.SAFE
    timeout_s = 1.0

    def run(self, args: CalculateInput) -> CalculateOutput:
        text = args.expression.strip().translate(_SYMBOLS).replace("^", "**")
        text = _THOUSANDS.sub("", text)
        # In Python "%" is the remainder, so "100 + 10% + 5" would give a wrong answer silently.
        if "%" in text:
            raise ToolError("Do not use %. Write 15 percent as 15/100.")
        try:
            tree = ast.parse(text, mode="eval")
        except (SyntaxError, ValueError, MemoryError, RecursionError):
            raise ToolError(f"Not a valid expression. {_HELP}") from None

        # Decimal gives 0.1 + 0.2 = 0.3. The exponent limit makes 9**9**9 fail at once instead of
        # computing a number with 370 million digits.
        with decimal.localcontext(decimal.Context(prec=28, Emax=99, Emin=-99)) as context:
            try:
                value = _evaluate(tree.body)
                return CalculateOutput(
                    result=_format(value), rounded=bool(context.flags[decimal.Inexact])
                )
            except decimal.DivisionByZero:
                raise ToolError("Division by zero has no result.") from None
            except decimal.Overflow:
                raise ToolError("The result is too large.") from None
            except decimal.InvalidOperation:
                raise ToolError("This has no result among the real numbers.") from None


def _evaluate(node: ast.expr) -> Decimal:
    match node:
        # type() and not isinstance(): True is an int in Python.
        case ast.Constant(value=value) if type(value) in (int, float):
            number = Decimal(str(value))
            if not number.is_finite():  # Python reads 1e999 as infinity
                raise decimal.Overflow
            return +number  # "+" applies the limits to the number itself
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
            return _BINARY[type(op)](_evaluate(left), _evaluate(right))
        case ast.UnaryOp(op=op, operand=operand) if type(op) in _UNARY:
            return _UNARY[type(op)](_evaluate(operand))
        case ast.Call(func=ast.Name(id="sqrt"), args=[argument], keywords=[]):
            return _evaluate(argument).sqrt()
        case _:
            raise ToolError(f"Not supported. {_HELP}")


def _format(value: Decimal) -> str:
    if value != value.to_integral_value():
        value = decimal.Context(prec=12).plus(value)  # enough for speech, hides 9.999...9
    if value == 0:
        return "0"
    style = "f" if -7 < value.adjusted() < 28 else "E"
    return f"{value.normalize():{style}}"
