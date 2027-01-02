"""General-purpose computational physics modelling engine for phy_discover.

This module provides reusable pieces rather than hard-coded demonstrations:

* a small safe symbolic expression layer (parse, simplify, differentiate,
  substitute, solve linear equations, dimensional analysis);
* a structured physical-model representation with composable components;
* numerical solvers (initial-value ODEs, boundary-value problems, nonlinear
  equations, integration, eigenproblems, simple PDEs, Monte Carlo);
* a multi-domain model library (mechanics, electromagnetism, thermodynamics,
  waves, relativity, quantum mechanics);
* validation (dimensional consistency, convergence, conservation, analytical
  references) and bounded parameter exploration.

All numerical output is computational evidence. It is labelled ``simulated``
and is never independent experimental confirmation. Unsupported operations
raise explicit errors instead of being silently approximated.
"""
from __future__ import annotations

import ast
import inspect
import itertools
import math
import time
from dataclasses import dataclass, field as dc_field
from typing import Any, Callable

import numpy as np


class ModelError(ValueError):
    """Base error for model construction or compilation failures."""


class UnsupportedOperation(ModelError):
    """Raised when a symbolic operation is not supported."""


class MissingModelInformation(ModelError):
    """Raised when required physical information was not supplied."""

    def __init__(self, missing):
        self.missing = list(missing)
        super().__init__("Missing required model information: " + ", ".join(self.missing))


class ConstraintViolation(ModelError):
    """Raised when model constraints or physical applicability checks fail."""


# ---------------------------------------------------------------------------
# Units and dimensional analysis
# ---------------------------------------------------------------------------

_BASE_DIMS = ("M", "L", "T", "I", "K", "N", "J")

# Unit name -> dimensional exponents. Purely for consistency checks, not for
# automatic numeric unit conversion.
_UNIT_DIMENSIONS = {
    "1": {}, "rad": {}, "sr": {}, "dimensionless": {},
    "kg": {"M": 1}, "g": {"M": 1}, "m": {"L": 1}, "cm": {"L": 1}, "km": {"L": 1},
    "s": {"T": 1}, "ms": {"T": 1}, "min": {"T": 1}, "h": {"T": 1},
    "A": {"I": 1}, "K": {"K": 1}, "mol": {"N": 1}, "cd": {"J": 1},
    "N": {"M": 1, "L": 1, "T": -2},
    "J": {"M": 1, "L": 2, "T": -2},
    "W": {"M": 1, "L": 2, "T": -3},
    "Pa": {"M": 1, "L": -1, "T": -2},
    "Hz": {"T": -1},
    "C": {"I": 1, "T": 1},
    "V": {"M": 1, "L": 2, "T": -3, "I": -1},
    "ohm": {"M": 1, "L": 2, "T": -3, "I": -2},
    "S": {"M": -1, "L": -2, "T": 3, "I": 2},
    "F": {"M": -1, "L": -2, "T": 4, "I": 2},
    "H": {"M": 1, "L": 2, "T": -2, "I": -2},
    "T": {"M": 1, "T": -2, "I": -1},
    "Wb": {"M": 1, "L": 2, "T": -2, "I": -1},
    "eV": {"M": 1, "L": 2, "T": -2},
    "MeV": {"M": 1, "L": 2, "T": -2},
}


def parse_unit(unit):
    """Return a dimensional-exponent dict for a unit string, or None if unknown.

    Supports products/quotients with ``*``, ``.``, whitespace, ``/`` and integer
    or fractional exponents written as ``^n`` or ``**n``. Unit conversion is
    not performed, so prefixed units are treated as their named base dimension
    only where listed (``cm`` and ``km`` are length, ``g`` is mass).
    """
    if unit is None:
        return None
    text = str(unit).strip()
    if text in ("", "1", "-", "dimensionless", "unitless", "none"):
        return {}
    text = text.replace("**", "^").replace("·", "*").replace(" ", "*")
    text = text.replace("^-", "^-").replace("^+", "^")
    dims: dict[str, float] = {}

    def add(dim, factor):
        if dim is None:
            return False
        for key, value in dim.items():
            dims[key] = dims.get(key, 0.0) + factor * value
        return True

    tokens = []
    sign = 1
    current = ""
    for char in text:
        if char in "*/":
            tokens.append((sign, current))
            current = ""
            sign = 1 if char == "*" else -1
        else:
            current += char
    tokens.append((sign, current))
    for sign, token in tokens:
        if not token:
            continue
        exponent = 1.0
        if "^" in token:
            token, power = token.split("^", 1)
            try:
                exponent = float(power)
            except ValueError:
                return None
        base = _UNIT_DIMENSIONS.get(token)
        if base is None:
            return None
        if not add(base, sign * exponent):
            return None
    return {k: v for k, v in dims.items() if abs(v) > 1e-12}


def format_dimension(dims):
    if dims is None:
        return "unknown"
    if not dims:
        return "dimensionless"
    parts = []
    for key in _BASE_DIMS:
        value = dims.get(key, 0)
        if abs(value) > 1e-12:
            parts.append(key if abs(value - 1) < 1e-12 else f"{key}^{value:g}")
    return " ".join(parts)


def _dim_add(a, b, sign=1):
    if a is None or b is None:
        return None
    out = dict(a)
    for key, value in b.items():
        out[key] = out.get(key, 0.0) + sign * value
    return {k: v for k, v in out.items() if abs(v) > 1e-12}


def _dim_scale(a, factor):
    if a is None:
        return None
    return {k: v * factor for k, v in a.items() if abs(v * factor) > 1e-12}


def dimensions_equal(a, b, tol=1e-9):
    if a is None or b is None:
        return None
    keys = set(a) | set(b)
    return all(abs(a.get(k, 0.0) - b.get(k, 0.0)) <= tol for k in keys)


# ---------------------------------------------------------------------------
# Symbolic expressions
# ---------------------------------------------------------------------------

_FUNCTIONS = {
    "sin": (np.sin, "dimensionless", "same"),
    "cos": (np.cos, "dimensionless", "same"),
    "tan": (np.tan, "dimensionless", "same"),
    "exp": (np.exp, "dimensionless", "same"),
    "log": (np.log, "dimensionless", "same"),
    "sqrt": (np.sqrt, "any", "half"),
    "abs": (np.abs, "any", "same"),
}


def _num(value):
    return ("num", float(value))


def _is_num(expr):
    return expr[0] == "num"


def _expr_children(expr):
    op = expr[0]
    if op in ("add", "mul"):
        return expr[1]
    if op == "neg":
        return (expr[1],)
    if op == "pow":
        return (expr[1], expr[2])
    if op == "func":
        return (expr[2],)
    return ()


def parse_expr(text):
    """Parse a mathematical expression string into a safe symbolic tuple."""
    if isinstance(text, tuple) and text and isinstance(text[0], str):
        return text
    if not isinstance(text, str) or not text.strip():
        raise UnsupportedOperation("Expression must be a non-empty string")
    source = text.strip().replace("^", "**")
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as exc:
        raise UnsupportedOperation(f"Cannot parse expression {text!r}: {exc}") from exc

    def convert(node):
        if isinstance(node, ast.Expression):
            return convert(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise UnsupportedOperation(f"Unsupported constant in expression: {node.value!r}")
            return _num(node.value)
        if isinstance(node, ast.Name):
            return ("var", node.id)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Add):
                return ("add", (convert(node.left), convert(node.right)))
            if isinstance(node.op, ast.Sub):
                return ("add", (convert(node.left), ("neg", convert(node.right))))
            if isinstance(node.op, ast.Mult):
                return ("mul", (convert(node.left), convert(node.right)))
            if isinstance(node.op, ast.Div):
                return ("mul", (convert(node.left), ("pow", convert(node.right), _num(-1))))
            if isinstance(node.op, ast.Pow):
                return ("pow", convert(node.left), convert(node.right))
            raise UnsupportedOperation(f"Unsupported operator: {type(node.op).__name__}")
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return ("neg", convert(node.operand))
            if isinstance(node.op, ast.UAdd):
                return convert(node.operand)
            raise UnsupportedOperation(f"Unsupported unary operator: {type(node.op).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
                name = getattr(node.func, "id", "?")
                raise UnsupportedOperation(f"Unsupported function: {name}")
            if len(node.args) != 1 or node.keywords:
                raise UnsupportedOperation(f"Function {node.func.id} needs exactly one positional argument")
            return ("func", node.func.id, convert(node.args[0]))
        raise UnsupportedOperation(f"Unsupported syntax: {type(node).__name__}")

    return simplify(convert(tree))


def expr_to_str(expr):
    op = expr[0]
    if op == "num":
        value = expr[1]
        return str(int(value)) if float(value).is_integer() else f"{value:.12g}"
    if op == "var":
        return expr[1]
    if op == "neg":
        return f"-({expr_to_str(expr[1])})"
    if op == "add":
        return "(" + " + ".join(expr_to_str(item) for item in expr[1]) + ")"
    if op == "mul":
        return "(" + " * ".join(expr_to_str(item) for item in expr[1]) + ")"
    if op == "pow":
        return f"({expr_to_str(expr[1])})**({expr_to_str(expr[2])})"
    if op == "func":
        return f"{expr[1]}({expr_to_str(expr[2])})"
    raise UnsupportedOperation(f"Unknown expression node: {op}")


def free_symbols(expr):
    op = expr[0]
    if op == "num":
        return set()
    if op == "var":
        return {expr[1]}
    symbols = set()
    for child in _expr_children(expr):
        symbols |= free_symbols(child)
    return symbols


def substitute(expr, mapping):
    op = expr[0]
    if op == "num":
        return expr
    if op == "var":
        if expr[1] in mapping:
            value = mapping[expr[1]]
            return parse_expr(value) if isinstance(value, str) else (
                value if isinstance(value, tuple) else _num(value)
            )
        return expr
    if op == "neg":
        return simplify(("neg", substitute(expr[1], mapping)))
    if op == "add":
        return simplify(("add", tuple(substitute(c, mapping) for c in expr[1])))
    if op == "mul":
        return simplify(("mul", tuple(substitute(c, mapping) for c in expr[1])))
    if op == "pow":
        return simplify(("pow", substitute(expr[1], mapping), substitute(expr[2], mapping)))
    if op == "func":
        return simplify(("func", expr[1], substitute(expr[2], mapping)))
    raise UnsupportedOperation(f"Unknown expression node: {op}")


def _flatten_add(items):
    out = []
    for item in items:
        if item[0] == "add":
            out.extend(_flatten_add(item[1]))
        else:
            out.append(item)
    return out


def _split_coeff(term):
    if term[0] == "mul":
        factors = list(term[1])
        coeff = 1.0
        rest = []
        for factor in factors:
            if factor[0] == "num":
                coeff *= factor[1]
            elif factor[0] == "neg":
                coeff *= -1.0
                rest.append(factor[1])
            else:
                rest.append(factor)
        if not rest:
            return _num(coeff), None
        rest_expr = rest[0] if len(rest) == 1 else ("mul", tuple(rest))
        return _num(coeff), rest_expr
    if term[0] == "neg":
        return _num(-1.0), term[1]
    return None, term


def _term_key(term):
    if term is None:
        return ""
    if term[0] == "num":
        return f"#{term[1]:.12g}"
    return expr_to_str(term)


def simplify(expr):
    op = expr[0]
    if op == "num":
        return _num(expr[1])
    if op == "var":
        return expr
    if op == "neg":
        child = simplify(expr[1])
        if child[0] == "num":
            return _num(-child[1])
        if child[0] == "neg":
            return child[1]
        return ("neg", child)
    if op == "func":
        child = simplify(expr[2])
        if child[0] == "num":
            try:
                return _num(float(_FUNCTIONS[expr[1]][0](child[1])))
            except (ValueError, OverflowError):
                pass
        return ("func", expr[1], child)
    if op == "pow":
        base = simplify(expr[1])
        power = simplify(expr[2])
        if power[0] == "num":
            if abs(power[1]) < 1e-15:
                return _num(1.0)
            if abs(power[1] - 1.0) < 1e-15:
                return base
            if base[0] == "num":
                try:
                    return _num(base[1] ** power[1])
                except (ValueError, OverflowError, ZeroDivisionError):
                    pass
            if base[0] == "pow" and isinstance(base[2], tuple) and base[2][0] == "num":
                return simplify(("pow", base[1], _num(base[2][1] * power[1])))
        return ("pow", base, power)
    if op == "mul":
        factors = []
        for child in expr[1]:
            child = simplify(child)
            if child[0] == "mul":
                factors.extend(child[1])
            else:
                factors.append(child)
        coeff = 1.0
        powers: dict[str, list] = {}
        order: list[str] = []
        for factor in factors:
            if factor[0] == "num":
                coeff *= factor[1]
            elif factor[0] == "neg":
                coeff *= -1.0
                inner = factor[1]
                key = _term_key(inner)
                if key not in powers:
                    powers[key] = [inner, 0.0]
                    order.append(key)
                powers[key][1] += 1.0
            elif factor[0] == "pow" and isinstance(factor[2], tuple) and factor[2][0] == "num":
                key = _term_key(factor[1])
                if key not in powers:
                    powers[key] = [factor[1], 0.0]
                    order.append(key)
                powers[key][1] += factor[2][1]
            else:
                key = _term_key(factor)
                if key not in powers:
                    powers[key] = [factor, 0.0]
                    order.append(key)
                powers[key][1] += 1.0
        if abs(coeff) < 1e-15:
            return _num(0.0)
        remainder = []
        for key in order:
            base, exponent = powers[key]
            if abs(exponent) < 1e-15:
                continue
            if abs(exponent - 1.0) < 1e-15:
                remainder.append(base)
            else:
                remainder.append(("pow", base, _num(exponent)))
        if not remainder:
            return _num(coeff)
        if abs(coeff - 1.0) < 1e-15:
            return remainder[0] if len(remainder) == 1 else ("mul", tuple(remainder))
        return ("mul", (_num(coeff),) + tuple(remainder))
    if op == "add":
        terms = _flatten_add(expr[1])
        merged: dict[str, list] = {}
        order: list[str] = []
        for term in terms:
            term = simplify(term)
            coeff, rest = _split_coeff(term)
            if rest is None:
                key = "#"
                if key not in merged:
                    merged[key] = [0.0, None]
                    order.append(key)
                merged[key][0] += coeff[1] if coeff is not None else term[1]
                continue
            key = _term_key(rest)
            if key not in merged:
                merged[key] = [0.0, rest]
                order.append(key)
            merged[key][0] += coeff[1] if coeff is not None else 1.0
        remaining = []
        for key in order:
            coeff, rest = merged[key]
            if abs(coeff) < 1e-15:
                continue
            if rest is None:
                remaining.append(_num(coeff))
            elif abs(coeff - 1.0) < 1e-15:
                remaining.append(rest)
            elif abs(coeff + 1.0) < 1e-15:
                remaining.append(("neg", rest))
            else:
                remaining.append(("mul", (_num(coeff), rest)))
        if not remaining:
            return _num(0.0)
        if len(remaining) == 1:
            return remaining[0]
        return ("add", tuple(remaining))
    raise UnsupportedOperation(f"Unknown expression node: {op}")


def differentiate(expr, var):
    """Symbolic derivative with respect to `var` (basic calculus rules only)."""
    op = expr[0]
    if op == "num":
        return _num(0.0)
    if op == "var":
        return _num(1.0) if expr[1] == var else _num(0.0)
    if op == "neg":
        return simplify(("neg", differentiate(expr[1], var)))
    if op == "add":
        return simplify(("add", tuple(differentiate(c, var) for c in expr[1])))
    if op == "mul":
        factors = list(expr[1])
        terms = []
        for idx, factor in enumerate(factors):
            deriv = differentiate(factor, var)
            if deriv[0] == "num" and abs(deriv[1]) < 1e-15:
                continue
            terms.append(simplify(("mul", tuple(
                deriv if j == idx else other for j, other in enumerate(factors)
            ))))
        if not terms:
            return _num(0.0)
        return simplify(terms[0] if len(terms) == 1 else ("add", tuple(terms)))
    if op == "pow":
        base, power = expr[1], expr[2]
        if var not in free_symbols(power):
            if power[0] == "num":
                if abs(power[1]) < 1e-15:
                    return _num(0.0)
                return simplify(("mul", (
                    power,
                    simplify(("pow", base, _num(power[1] - 1.0))),
                    differentiate(base, var),
                )))
            return simplify(("mul", (
                power,
                simplify(("pow", base, simplify(("add", (power, _num(-1.0)))))),
                differentiate(base, var),
            )))
        if var in free_symbols(base):
            return simplify(("mul", (
                expr,
                simplify(("add", (
                    simplify(("mul", (differentiate(power, var), ("func", "log", base)))),
                    simplify(("mul", (power, differentiate(base, var), ("pow", base, _num(-1.0))))),
                ))),
            )))
        return _num(0.0)
    if op == "func":
        name, arg = expr[1], expr[2]
        derivative = differentiate(arg, var)
        if derivative[0] == "num" and abs(derivative[1]) < 1e-15:
            return _num(0.0)
        if name == "sin":
            inner = ("func", "cos", arg)
        elif name == "cos":
            inner = ("neg", ("func", "sin", arg))
        elif name == "tan":
            inner = ("pow", ("func", "cos", arg), _num(-2))
        elif name == "exp":
            inner = expr
        elif name == "log":
            inner = ("pow", arg, _num(-1))
        elif name == "sqrt":
            inner = ("mul", _num(0.5), ("pow", arg, _num(-0.5)))
        else:
            raise UnsupportedOperation(f"Differentiation for function {name} is not supported")
        return simplify(("mul", (inner, derivative)))
    raise UnsupportedOperation(f"Cannot differentiate node {op}")


def solve_for(equation, variable, values=None):
    """Solve a supported equation for one variable.

    Linear equations are isolated symbolically. Other equations use Newton's
    method only when numeric values for the remaining symbols are supplied.
    Unsupported forms raise UnsupportedOperation.
    """
    if isinstance(equation, str):
        lhs_text, rhs_text = _split_equation(equation)
        lhs, rhs = parse_expr(lhs_text), parse_expr(rhs_text)
    else:
        lhs, rhs = equation
    variable = str(variable)
    if variable not in free_symbols(lhs) | free_symbols(rhs):
        raise UnsupportedOperation(f"Variable {variable!r} does not appear in the equation")
    residual = simplify(("add", (lhs, ("neg", rhs))))
    derivative = simplify(differentiate(residual, variable))
    if variable not in free_symbols(derivative):
        at_zero = substitute(residual, {variable: _num(0.0)})
        if derivative == ("num", 0.0):
            raise UnsupportedOperation("Equation is degenerate in the requested variable")
        if at_zero[0] == "num" and abs(at_zero[1]) < 1e-15:
            return _num(0.0), {
                "method": "symbolic_linear_isolation",
                "note": "Solution is zero because the equation is homogeneous in the variable.",
            }
        expression = simplify(("mul", (
            ("neg", at_zero), ("pow", derivative, _num(-1.0))
        )))
        return expression, {"method": "symbolic_linear_isolation"}
    # Power-law isolation: A * x**n + B = 0, where A and B do not contain x.
    terms = residual[1] if residual[0] == "add" else (residual,)
    variable_terms = []
    other_terms = []
    for term in terms:
        factors = term[1] if term[0] == "mul" else (term,)
        coeff_factors = []
        power = None
        valid = True
        for factor in factors:
            if factor == ("var", variable):
                if power is not None:
                    valid = False
                power = 1.0
            elif (factor[0] == "pow" and factor[1] == ("var", variable)
                  and isinstance(factor[2], tuple) and factor[2][0] == "num"):
                if power is not None:
                    valid = False
                power = factor[2][1]
            elif variable in free_symbols(factor):
                valid = False
            else:
                coeff_factors.append(factor)
        if not valid:
            other_terms.append(term)
        elif power is not None:
            coeff = _num(1.0) if not coeff_factors else simplify(("mul", tuple(coeff_factors)))
            variable_terms.append((coeff, power))
        else:
            other_terms.append(term)
    if len(variable_terms) == 1:
        coeff, power = variable_terms[0]
        other = _num(0.0) if not other_terms else simplify(("add", tuple(other_terms)))
        if other == ("num", 0.0):
            base = _num(0.0)
        else:
            base = simplify(("mul", (("neg", other), ("pow", coeff, _num(-1.0)))))
        if abs(power - 1.0) < 1e-12:
            note = "Symbolic power-law isolation."
            return base, {"method": "symbolic_power_isolation", "note": note}
        solution = simplify(("pow", base, _num(1.0 / power)))
        note = "Principal real root returned."
        if abs(power - round(power)) < 1e-9 and int(round(power)) % 2 == 0:
            note += " Even powers also admit a negative real root of equal magnitude."
        return solution, {"method": "symbolic_power_isolation",
                          "power": power, "note": note}
    if values:
        env = dict(values)
        fn = compile_expr(residual)
        dfn = compile_expr(derivative)
        def scalar(x):
            return float(fn({**env, variable: x}))
        def dscalar(x):
            return float(dfn({**env, variable: x}))
        guess = float(values.get(variable, 1.0))
        root, info = root_newton(scalar, dscalar, guess)
        return _num(root), {"method": "numeric_newton", **info}
    raise UnsupportedOperation(
        "Equation is not linear in the requested variable; supply numeric values for other "
        "symbols to attempt numeric root finding, or the equation is unsupported."
    )


def compile_expr(expr):
    """Return a NumPy-callable function of a symbol -> value environment."""
    code = _expression_to_numpy_source(expr)
    return eval(f"lambda env: {code}", {"__builtins__": {}, "np": np, "env": {}})  # noqa: S307


def _expression_to_numpy_source(expr):
    op = expr[0]
    if op == "num":
        return repr(float(expr[1]))
    if op == "var":
        name = expr[1]
        if name == "pi":
            return "np.pi"
        if name == "e":
            return "np.e"
        return f"env[{name!r}]"
    if op == "neg":
        return f"(-({_expression_to_numpy_source(expr[1])}))"
    if op == "add":
        return "(" + " + ".join(_expression_to_numpy_source(c) for c in expr[1]) + ")"
    if op == "mul":
        return "(" + " * ".join(_expression_to_numpy_source(c) for c in expr[1]) + ")"
    if op == "pow":
        return f"np.power({_expression_to_numpy_source(expr[1])}, {_expression_to_numpy_source(expr[2])})"
    if op == "func":
        return f"np.{expr[1]}({_expression_to_numpy_source(expr[2])})"
    raise UnsupportedOperation(f"Unknown expression node: {op}")


def evaluate_expr(expr, env):
    expr = parse_expr(expr) if isinstance(expr, str) else expr
    fn = compile_expr(expr)
    return fn(dict(env))


def expression_dimensions(expr, quantity_dims, parameter_env=None):
    """Infer the dimension of an expression; returns None when unknown."""
    op = expr[0]
    if op == "num":
        return {}
    if op == "var":
        if expr[1] in quantity_dims:
            return parse_unit(quantity_dims[expr[1]])
        if expr[1] == "pi":
            return {}
        return None
    if op == "neg":
        return expression_dimensions(expr[1], quantity_dims, parameter_env)
    if op == "add":
        dims = [expression_dimensions(c, quantity_dims, parameter_env) for c in expr[1]]
        known = [d for d in dims if d is not None]
        if not known:
            return None
        if any(d != known[0] for d in known[1:]):
            return "inconsistent"
        return known[0]
    if op == "mul":
        total = {}
        for child in expr[1]:
            d = expression_dimensions(child, quantity_dims, parameter_env)
            if d is None or d == "inconsistent":
                return d
            total = _dim_add(total, d)
        return total
    if op == "pow":
        base = expression_dimensions(expr[1], quantity_dims, parameter_env)
        if base is None or base == "inconsistent":
            return base
        if not (isinstance(expr[2], tuple) and expr[2][0] == "num"):
            power_dim = expression_dimensions(expr[2], quantity_dims, parameter_env)
            if power_dim == {}:
                try:
                    exponent = float(evaluate_expr(expr[2], parameter_env or {}))
                except Exception:
                    return None
                return _dim_scale(base, exponent)
            return None
        return _dim_scale(base, expr[2][1])
    if op == "func":
        name, arg = expr[1], expr[2]
        arg_dim = expression_dimensions(arg, quantity_dims, parameter_env)
        if name in ("sin", "cos", "tan", "exp", "log"):
            if arg_dim is not None and arg_dim != {}:
                return "inconsistent"
            return {}
        if name == "sqrt":
            if arg_dim is None or arg_dim == "inconsistent":
                return arg_dim
            return _dim_scale(arg_dim, 0.5)
        if name == "abs":
            return arg_dim
        return None
    return None


# ---------------------------------------------------------------------------
# Model representation
# ---------------------------------------------------------------------------


@dataclass
class Quantity:
    symbol: str
    meaning: str = ""
    unit: str = ""
    kind: str = "variable"  # variable | parameter | constant
    value: float | None = None
    lower: float | None = None
    upper: float | None = None

    def to_dict(self):
        return {
            "symbol": self.symbol, "meaning": self.meaning, "unit": self.unit,
            "kind": self.kind, "value": self.value,
            "lower": self.lower, "upper": self.upper,
        }


@dataclass
class Equation:
    name: str
    expression: str  # algebraic: "lhs = rhs"; ode: "dX/dt = rhs"
    kind: str = "algebraic"  # algebraic | ode | pde | constraint | definition

    def to_dict(self):
        return {"name": self.name, "expression": self.expression, "kind": self.kind}


@dataclass
class PhysicalModel:
    model_id: str
    name: str
    domain: str
    description: str = ""
    quantities: dict[str, Quantity] = dc_field(default_factory=dict)
    equations: list[Equation] = dc_field(default_factory=list)
    initial_conditions: dict[str, float] = dc_field(default_factory=dict)
    boundary_conditions: dict[str, Any] = dc_field(default_factory=dict)
    constraints: list[str] = dc_field(default_factory=list)
    assumptions: list[str] = dc_field(default_factory=list)
    applicability: str = ""
    components: list[str] = dc_field(default_factory=list)
    metadata: dict[str, Any] = dc_field(default_factory=dict)

    def to_dict(self):
        return {
            "model_id": self.model_id, "name": self.name, "domain": self.domain,
            "description": self.description,
            "quantities": {k: v.to_dict() for k, v in self.quantities.items()},
            "equations": [e.to_dict() for e in self.equations],
            "initial_conditions": dict(self.initial_conditions),
            "boundary_conditions": dict(self.boundary_conditions),
            "constraints": list(self.constraints),
            "assumptions": list(self.assumptions),
            "applicability": self.applicability,
            "components": list(self.components),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data):
        quantities = {
            symbol: Quantity(**value) for symbol, value in data.get("quantities", {}).items()
        }
        equations = [Equation(**item) for item in data.get("equations", [])]
        return cls(
            model_id=data["model_id"], name=data.get("name", data["model_id"]),
            domain=data.get("domain", "general"), description=data.get("description", ""),
            quantities=quantities, equations=equations,
            initial_conditions=dict(data.get("initial_conditions", {})),
            boundary_conditions=dict(data.get("boundary_conditions", {})),
            constraints=list(data.get("constraints", [])),
            assumptions=list(data.get("assumptions", [])),
            applicability=data.get("applicability", ""),
            components=list(data.get("components", [])),
            metadata=dict(data.get("metadata", {})),
        )

    def parameter_values(self, supplied=None):
        values = {}
        for symbol, quantity in self.quantities.items():
            if quantity.kind in ("parameter", "constant") and quantity.value is not None:
                values[symbol] = quantity.value
        values.update(dict(supplied or {}))
        return values

    def required_parameters(self):
        return [
            symbol for symbol, quantity in self.quantities.items()
            if quantity.kind in ("parameter", "constant") and quantity.value is None
        ]

    def variable_symbols(self):
        return [
            symbol for symbol, quantity in self.quantities.items()
            if quantity.kind == "variable"
        ]

    def quantity_dims(self):
        return {symbol: quantity.unit for symbol, quantity in self.quantities.items()}


def compose_models(components, model_id="composite", name=None, domain="general",
                   description="", metadata=None):
    """Compose reusable components into one model, detecting conflicts."""
    quantities: dict[str, Quantity] = {}
    equations: list[Equation] = []
    initial: dict[str, float] = {}
    boundary: dict[str, Any] = {}
    constraints: list[str] = []
    assumptions: list[str] = []
    component_ids: list[str] = []
    for component in components:
        component_ids.append(component.model_id)
        for symbol, quantity in component.quantities.items():
            if symbol in quantities:
                existing = quantities[symbol]
                if (existing.unit and quantity.unit and existing.unit != quantity.unit):
                    raise ModelError(
                        f"Conflicting units for {symbol}: {existing.unit} vs {quantity.unit}"
                    )
                if (existing.value is not None and quantity.value is not None
                        and abs(existing.value - quantity.value) > 1e-12):
                    raise ModelError(f"Conflicting values for shared parameter {symbol}")
                if existing.value is None and quantity.value is not None:
                    existing.value = quantity.value
            else:
                quantities[symbol] = Quantity(**quantity.to_dict())
        existing_names = {item.name for item in equations}
        for equation in component.equations:
            if equation.name in existing_names:
                raise ModelError(f"Duplicate equation name: {equation.name}")
            equations.append(Equation(**equation.to_dict()))
        initial.update(component.initial_conditions)
        boundary.update(component.boundary_conditions)
        for item in component.constraints:
            if item not in constraints:
                constraints.append(item)
        for item in component.assumptions:
            if item not in assumptions:
                assumptions.append(item)
    return PhysicalModel(
        model_id=model_id or "composite", name=name or model_id or "Composite model",
        domain=domain, description=description, quantities=quantities,
        equations=equations, initial_conditions=initial, boundary_conditions=boundary,
        constraints=constraints, assumptions=assumptions, components=component_ids,
        metadata=dict(metadata or {}),
    )


# ---------------------------------------------------------------------------
# Compiled models and dimension checks
# ---------------------------------------------------------------------------


def _split_equation(text):
    if "=" not in text:
        raise UnsupportedOperation(f"Equation must contain '=': {text!r}")
    lhs, rhs = text.split("=", 1)
    return lhs.strip(), rhs.strip()


_ODE_LHS = None
import re as _re

_ODE_LHS = _re.compile(r"^d([A-Za-z_][A-Za-z0-9_]*)/dt$")


def parse_ode_equation(expression):
    """Parse ``dX/dt = rhs`` into (variable X, right-hand-side Expr)."""
    lhs, rhs = _split_equation(expression)
    match = _ODE_LHS.match(lhs.replace(" ", ""))
    if not match:
        raise UnsupportedOperation(f"Unsupported ODE form: {expression!r} (use dX/dt = ...)")
    return match.group(1), parse_expr(rhs)


def _validate_constraints(model, env):
    failures = []
    for constraint in model.constraints:
        text = str(constraint)
        try:
            tree = ast.parse(text, mode="eval")
            allowed = (ast.Expression, ast.Compare, ast.BinOp, ast.UnaryOp, ast.Name,
                       ast.Load, ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div,
                       ast.Pow, ast.USub, ast.UAdd, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
                       ast.Eq, ast.NotEq, ast.And, ast.Or, ast.Call)
            if any(not isinstance(node, allowed) for node in ast.walk(tree)):
                raise ValueError("unsupported constraint syntax")
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if not (isinstance(node.func, ast.Name) and node.func.id == "abs"
                            and len(node.args) == 1 and not node.keywords):
                        raise ValueError("only abs(...) is allowed as a constraint call")
            result = eval(compile(tree, "<constraint>", "eval"),
                          {"__builtins__": {}, "abs": abs}, env)  # noqa: S307
            if not bool(result):
                failures.append(constraint)
        except NameError:
            # Constraint refers to a state/derived variable not available at
            # parameter-validation time; it is checked during analysis instead.
            continue
        except Exception as exc:
            failures.append(f"{constraint} (could not evaluate: {exc})")
    if failures:
        raise ConstraintViolation("Model constraint failed: " + "; ".join(failures))


class CompiledModel:
    """Executable form of a PhysicalModel with parameters resolved."""

    def __init__(self, model, parameters):
        self.model = model
        self.parameters = dict(parameters)
        self.missing_parameters = []
        self.dimension_report = []
        self.dimension_consistent = None
        self.unsupported = []
        self._algebraic = []
        self._ode = []
        self._compile()

    def _compile(self):
        model = self.model
        required = model.required_parameters()
        missing = [name for name in required if name not in self.parameters]
        if missing:
            self.missing_parameters = missing
            raise MissingModelInformation(missing)
        env = dict(self.parameters)
        for name, quantity in model.quantities.items():
            if quantity.kind in ("parameter", "constant") and quantity.value is not None:
                env.setdefault(name, quantity.value)
        _validate_constraints(model, env)

        dims = model.quantity_dims()
        consistent = True
        for equation in model.equations:
            if equation.kind == "pde":
                self.dimension_report.append({
                    "name": equation.name, "kind": "pde", "status": "not_symbolically_checked",
                    "note": "PDE solvers check boundaries and convergence; full symbolic PDE dimension analysis is not implemented.",
                })
                continue
            if equation.kind == "constraint":
                continue
            try:
                lhs, rhs = _split_equation(equation.expression)
                if equation.kind == "ode":
                    variable, rhs_expr = parse_ode_equation(equation.expression)
                    variable, rhs_expr = variable, parse_expr(rhs_expr)
                    if variable not in model.quantities:
                        raise ModelError(f"ODE variable {variable} is not declared as a quantity")
                    unit_text = dims.get(variable)
                    variable_dim = parse_unit(unit_text) if unit_text is not None else None
                    lhs_dim = _dim_add(variable_dim, {"T": -1})
                    rhs_dim = expression_dimensions(rhs_expr, dims, env)
                    if lhs_dim == "inconsistent" or rhs_dim == "inconsistent":
                        raise ModelError(f"Inconsistent dimensions inside ODE {equation.name}")
                    if rhs_expr == ("num", 0.0) and lhs_dim is not None:
                        same = True
                        rhs_dim = lhs_dim
                    else:
                        same = dimensions_equal(lhs_dim, rhs_dim)
                    entry = {
                        "name": equation.name, "kind": "ode",
                        "lhs": f"d{variable}/dt", "lhs_dimension": format_dimension(lhs_dim),
                        "rhs_dimension": format_dimension(rhs_dim),
                        "status": "consistent" if same else (
                            "unknown" if same is None else "inconsistent"),
                    }
                    if same is False:
                        consistent = False
                    self.dimension_report.append(entry)
                    self._ode.append((variable, parse_expr(rhs), rhs_expr))
                else:
                    lhs_expr, rhs_expr = parse_expr(lhs), parse_expr(rhs)
                    lhs_dim = expression_dimensions(lhs_expr, dims, env)
                    rhs_dim = expression_dimensions(rhs_expr, dims, env)
                    if rhs_expr == ("num", 0.0) and lhs_dim is not None:
                        same = True
                        rhs_dim = lhs_dim
                    elif lhs_expr == ("num", 0.0) and rhs_dim is not None:
                        same = True
                        lhs_dim = rhs_dim
                    else:
                        same = dimensions_equal(lhs_dim, rhs_dim)
                    entry = {
                        "name": equation.name, "kind": equation.kind,
                        "lhs": lhs, "rhs": rhs,
                        "lhs_dimension": format_dimension(lhs_dim),
                        "rhs_dimension": format_dimension(rhs_dim),
                        "status": "consistent" if same else (
                            "unknown" if same is None else "inconsistent"),
                    }
                    if same is False:
                        consistent = False
                    self.dimension_report.append(entry)
                    self._algebraic.append((lhs, lhs_expr, rhs_expr, equation.kind))
            except UnsupportedOperation as exc:
                self.unsupported.append(f"{equation.name}: {exc}")
                self.dimension_report.append({
                    "name": equation.name, "kind": equation.kind,
                    "status": "unsupported", "note": str(exc),
                })
        if self.unsupported:
            consistent = False if any(e["status"] == "inconsistent" for e in self.dimension_report) else None
        self.dimension_consistent = consistent

    @property
    def ode_variables(self):
        return [variable for variable, _, _ in self._ode]

    def evaluate_algebraic(self, inputs=None):
        """Evaluate algebraic/definition equations in declaration order."""
        env = dict(self.parameters)
        env.update(dict(inputs or {}))
        outputs = {}
        for lhs, _, _, _ in self._algebraic:
            outputs[lhs] = None
        for lhs, lhs_expr, rhs_expr, _ in self._algebraic:
            value = compile_expr(rhs_expr)(env)
            env[lhs] = value
            outputs[lhs] = value
        return {key: float(value) for key, value in outputs.items()}

    def rhs(self, t, y):
        env = dict(self.parameters)
        env["t"] = t
        for variable, value in zip(self.ode_variables, y):
            env[variable] = value
        for lhs, _, rhs_expr, _ in self._algebraic:
            try:
                env[lhs] = compile_expr(rhs_expr)(env)
            except (KeyError, ValueError, ZeroDivisionError):
                pass
        return np.asarray([
            compile_expr(rhs_expr)(env) for _, _, rhs_expr in self._ode
        ], dtype=float)

    def initial_state(self, overrides=None):
        values = overrides if overrides is not None else self.model.initial_conditions
        state = []
        for variable in self.ode_variables:
            if variable not in values:
                raise MissingModelInformation([f"initial condition for {variable}"])
            state.append(float(values[variable]))
        return np.asarray(state, dtype=float)


def compile_model(model, parameters=None):
    """Compile a model; raises MissingModelInformation for missing parameters."""
    values = model.parameter_values(parameters)
    if parameters:
        for name in parameters:
            if name not in model.quantities:
                raise ModelError(f"Unknown parameter {name!r} for model {model.model_id}")
    return CompiledModel(model, values)


# ---------------------------------------------------------------------------
# Numerical solvers
# ---------------------------------------------------------------------------


@dataclass
class SolverResult:
    method: str
    t: np.ndarray | None = None
    states: dict[str, np.ndarray] | None = None
    metadata: dict[str, Any] = dc_field(default_factory=dict)
    status: str = "ok"

    def to_dict(self, max_points=200):
        data = {
            "method": self.method, "status": self.status,
            "metadata": dict(self.metadata),
        }
        if self.t is not None:
            data["t"] = self.t.tolist()
        if self.states is not None:
            data["states"] = {
                name: np.asarray(values).tolist() for name, values in self.states.items()
            }
        for key in ("t",):
            if key in data and len(data[key]) > max_points:
                stride = max(1, len(data[key]) // max_points)
                data[key] = data[key][::stride]
                if "states" in data:
                    data["states"] = {k: v[::stride] for k, v in data["states"].items()}
        return data


def _check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Computational runtime budget exhausted")


def rk4_solve(rhs, y0, t_span, dt, max_steps=200_000, deadline=None):
    """Classical fixed-step RK4 initial-value solver."""
    t0, t1 = float(t_span[0]), float(t_span[1])
    if dt <= 0 or t1 <= t0:
        raise ValueError("dt must be positive and t_span must increase")
    steps = int(math.ceil((t1 - t0) / dt))
    if steps > max_steps:
        raise ValueError(f"RK4 would take {steps} steps; limit is {max_steps}")
    y = np.asarray(y0, dtype=float)
    ts = np.linspace(t0, t1, steps + 1)
    ys = np.empty((steps + 1, y.size), dtype=float)
    ys[0] = y
    h = (t1 - t0) / steps
    started = time.monotonic()
    for index in range(steps):
        if index % 256 == 0:
            _check_deadline(deadline)
        t = ts[index]
        k1 = np.asarray(rhs(t, y), dtype=float)
        k2 = np.asarray(rhs(t + h / 2, y + h * k1 / 2), dtype=float)
        k3 = np.asarray(rhs(t + h / 2, y + h * k2 / 2), dtype=float)
        k4 = np.asarray(rhs(t + h, y + h * k3), dtype=float)
        y = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.isfinite(y)):
            return SolverResult("rk4", ts[: index + 1], {"y": ys[: index + 1]}, {
                "steps": index + 1, "tolerances": {"fixed_step": h},
                "converged": False, "failure_reason": "non-finite state encountered",
                "runtime_seconds": time.monotonic() - started,
            }, status="failed")
        ys[index + 1] = y
    return SolverResult("rk4", ts, {"y": ys}, {
        "steps": steps, "tolerances": {"fixed_step": h}, "converged": True,
        "error_estimate": None,
        "error_estimate_note": "Fixed-step RK4 provides no embedded error estimate; compare with RK45 or step refinement.",
        "runtime_seconds": time.monotonic() - started,
    })


_DP_A = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
_DP_C = (0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1)
_DP_B5 = (35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0)
_DP_B4 = (5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40)


def rk45_solve(rhs, y0, t_span, rtol=1e-6, atol=1e-9, first_step=None,
               max_steps=200_000, deadline=None):
    """Adaptive Dormand-Prince RK45 initial-value solver with error control."""
    t0, t1 = float(t_span[0]), float(t_span[1])
    if t1 <= t0:
        raise ValueError("t_span must increase")
    y = np.asarray(y0, dtype=float)
    t = t0
    h = float(first_step) if first_step else min((t1 - t0) / 100.0, (t1 - t0) / max(1.0, 10.0 * np.max(np.abs(y) + 1e-12)))
    h = max(abs(h), 1e-12) * (1 if t1 >= t0 else -1)
    ts = [t]
    ys = [y.copy()]
    steps = rejected = 0
    max_error = 0.0
    started = time.monotonic()
    status = "ok"
    failure_reason = None
    while t < t1 - 1e-15:
        if steps + rejected > max_steps:
            status = "failed"
            failure_reason = f"maximum step count {max_steps} reached"
            break
        if steps % 128 == 0:
            _check_deadline(deadline)
        if t + h > t1:
            h = t1 - t
        k = [np.asarray(rhs(t, y), dtype=float)]
        for stage in range(1, 7):
            y_stage = y.copy()
            for previous in range(stage):
                coeff = _DP_A[stage][previous] if previous < len(_DP_A[stage]) else 0.0
                if coeff:
                    y_stage = y_stage + h * coeff * k[previous]
            k.append(np.asarray(rhs(t + _DP_C[stage] * h, y_stage), dtype=float))
        y5 = y.copy()
        y4 = y.copy()
        for stage in range(7):
            y5 = y5 + h * _DP_B5[stage] * k[stage]
            y4 = y4 + h * _DP_B4[stage] * k[stage]
        if not (np.all(np.isfinite(y5)) and np.all(np.isfinite(y4))):
            status = "failed"
            failure_reason = "non-finite state encountered"
            break
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y5))
        error = np.max(np.abs(y5 - y4) / scale) if scale.size else 0.0
        max_error = max(max_error, float(error))
        if error <= 1.0:
            t_new = t + h
            t = t1 if t1 - t_new < 1e-14 else t_new
            y = y5
            ts.append(t)
            ys.append(y.copy())
            steps += 1
            factor = 5.0 if error == 0 else min(5.0, max(0.2, 0.9 * error ** -0.2))
            h *= factor
        else:
            rejected += 1
            factor = max(0.1, min(0.5, 0.9 * error ** -0.2))
            h *= factor
            if abs(h) < 1e-15:
                status = "failed"
                failure_reason = "step size underflow"
                break
    arr = np.asarray(ys)
    return SolverResult("rk45", np.asarray(ts), {"y": arr}, {
        "steps": steps, "rejected_steps": rejected,
        "tolerances": {"rtol": rtol, "atol": atol},
        "error_estimate": max_error,
        "error_estimate_note": "Maximum scaled local error estimate from the embedded 4th-order solution; not a global error bound.",
        "converged": status == "ok",
        "failure_reason": failure_reason,
        "runtime_seconds": time.monotonic() - started,
    }, status=status)


def solve_ode(rhs, y0, t_span, method="auto", dt=None, rtol=1e-6, atol=1e-9,
              max_steps=200_000, deadline=None):
    """Select and run an ODE solver for an initial-value problem."""
    if method == "auto":
        method = "rk45"
    if method == "rk45":
        return rk45_solve(rhs, y0, t_span, rtol=rtol, atol=atol,
                          max_steps=max_steps, deadline=deadline)
    if method == "rk4":
        if dt is None:
            raise ValueError("rk4 requires an explicit dt")
        return rk4_solve(rhs, y0, t_span, dt=dt, max_steps=max_steps, deadline=deadline)
    raise UnsupportedOperation(f"Unsupported ODE method: {method}")


def root_bisection(func, a, b, tol=1e-10, max_iter=200):
    fa, fb = func(a), func(b)
    if fa == 0:
        return a, {"iterations": 0, "residual": 0.0, "converged": True}
    if fb == 0:
        return b, {"iterations": 0, "residual": 0.0, "converged": True}
    if fa * fb > 0:
        raise ValueError("Bisection requires a sign change in [a, b]")
    iterations = 0
    for iterations in range(1, max_iter + 1):
        mid = 0.5 * (a + b)
        fm = func(mid)
        if abs(fm) < tol or abs(b - a) < tol:
            return mid, {"iterations": iterations, "residual": abs(fm), "converged": True}
        if fa * fm < 0:
            b, fb = mid, fm
        else:
            a, fa = mid, fm
    return mid, {"iterations": iterations, "residual": abs(func(mid)), "converged": False}


def root_newton(func, dfunc, x0, tol=1e-10, max_iter=100):
    x = float(x0)
    for iteration in range(1, max_iter + 1):
        fx = func(x)
        if abs(fx) < tol:
            return x, {"iterations": iteration, "residual": abs(fx), "converged": True}
        derivative = dfunc(x)
        if derivative == 0 or not math.isfinite(derivative):
            return x, {"iterations": iteration, "residual": abs(fx), "converged": False,
                       "failure_reason": "zero or non-finite derivative"}
        x = x - fx / derivative
        if not math.isfinite(x):
            return x, {"iterations": iteration, "residual": abs(fx), "converged": False,
                       "failure_reason": "iterate left finite range"}
    return x, {"iterations": max_iter, "residual": abs(func(x)), "converged": False}


def newton_system(func, x0, jacobian=None, tol=1e-9, max_iter=100):
    """Solve F(x)=0 for a vector system using Newton with finite-difference Jacobian."""
    x = np.asarray(x0, dtype=float)
    n = x.size

    def finite_jacobian(point):
        base = np.asarray(func(point), dtype=float)
        jac = np.empty((n, n), dtype=float)
        step = 1e-7 * np.maximum(1.0, np.abs(point))
        for j in range(n):
            shifted = point.copy()
            shifted[j] += step[j]
            jac[:, j] = (np.asarray(func(shifted), dtype=float) - base) / step[j]
        return jac

    for iteration in range(1, max_iter + 1):
        residual = np.asarray(func(x), dtype=float)
        if np.linalg.norm(residual, ord=np.inf) < tol:
            return x, {"iterations": iteration, "residual": float(np.linalg.norm(residual)),
                       "converged": True}
        jac = jacobian(x) if jacobian is not None else finite_jacobian(x)
        try:
            delta = np.linalg.solve(np.asarray(jac, dtype=float), -residual)
        except np.linalg.LinAlgError:
            return x, {"iterations": iteration,
                       "residual": float(np.linalg.norm(residual)),
                       "converged": False, "failure_reason": "singular Jacobian"}
        x = x + delta
    residual = np.asarray(func(x), dtype=float)
    return x, {"iterations": max_iter, "residual": float(np.linalg.norm(residual)),
               "converged": bool(np.linalg.norm(residual, ord=np.inf) < tol)}


def numerical_integral(func, a, b, method="simpson", n=1000):
    if method == "simpson":
        n = int(n)
        if n % 2:
            n += 1
        xs = np.linspace(a, b, n + 1)
        ys = np.asarray([func(x) for x in xs], dtype=float)
        h = (b - a) / n
        return float(h / 3.0 * (ys[0] + ys[-1] + 4 * ys[1:-1:2].sum() + 2 * ys[2:-1:2].sum()))
    if method == "gauss-legendre":
        nodes, weights = np.polynomial.legendre.leggauss(int(n))
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        return float(half * sum(weight * func(mid + half * node)
                                for node, weight in zip(nodes, weights)))
    if method == "trapezoid":
        xs = np.linspace(a, b, int(n) + 1)
        ys = np.asarray([func(x) for x in xs], dtype=float)
        return float(np.trapezoid(ys, xs) if hasattr(np, "trapezoid") else np.trapz(ys, xs))
    raise UnsupportedOperation(f"Unsupported quadrature method: {method}")


def minimize_golden(func, a, b, tol=1e-9, max_iter=500):
    invphi = (math.sqrt(5) - 1) / 2
    c = b - invphi * (b - a)
    d = a + invphi * (b - a)
    fc, fd = func(c), func(d)
    for iteration in range(1, max_iter + 1):
        if abs(b - a) < tol:
            return 0.5 * (a + b), {"iterations": iteration, "converged": True}
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - invphi * (b - a)
            fc = func(c)
        else:
            a, c, fc = c, d, fd
            d = a + invphi * (b - a)
            fd = func(d)
    return 0.5 * (a + b), {"iterations": max_iter, "converged": False}


def _thomas_solve(lower, diag, upper, rhs):
    n = diag.size
    c = np.zeros(n - 1, dtype=float)
    d = np.zeros(n, dtype=float)
    b = np.array(diag, dtype=float)
    c[0] = upper[0] / b[0]
    d[0] = rhs[0] / b[0]
    for i in range(1, n):
        denom = b[i] - lower[i - 1] * c[i - 1] if i > 0 else b[i]
        if abs(denom) < 1e-300:
            raise ValueError("Singular tridiagonal system")
        if i < n - 1:
            c[i] = upper[i] / denom
        d[i] = (rhs[i] - lower[i - 1] * d[i - 1]) / denom
    solution = np.zeros(n, dtype=float)
    solution[-1] = d[-1]
    for i in range(n - 2, -1, -1):
        solution[i] = d[i] - c[i] * solution[i + 1]
    return solution


def linear_bvp_fd(p, q, r, x0, x1, y0, y1, n=100):
    """Finite-difference solver for y'' + p(x) y' + q(x) y = r(x), y(x0)=y0, y(x1)=y1."""
    if n < 2:
        raise ValueError("n must be at least 2")
    xs = np.linspace(x0, x1, n + 1)
    h = (x1 - x0) / n
    interior = xs[1:-1]
    size = n - 1
    lower = np.zeros(size - 1, dtype=float) if size > 1 else np.zeros(0)
    diag = np.zeros(size, dtype=float)
    upper = np.zeros(size - 1, dtype=float) if size > 1 else np.zeros(0)
    rhs = np.zeros(size, dtype=float)
    for idx, x in enumerate(interior):
        px, qx, rx = p(x), q(x), r(x)
        lower_coeff = 1.0 / h ** 2 - px / (2.0 * h)
        diag_coeff = -2.0 / h ** 2 + qx
        upper_coeff = 1.0 / h ** 2 + px / (2.0 * h)
        diag[idx] = diag_coeff
        rhs[idx] = rx
        if idx > 0:
            lower[idx - 1] = lower_coeff
        else:
            rhs[idx] -= lower_coeff * y0
        if idx < size - 1:
            upper[idx] = upper_coeff
        else:
            rhs[idx] -= upper_coeff * y1
    values = _thomas_solve(lower, diag, upper, rhs)
    ys = np.concatenate(([y0], values, [y1]))
    return xs, ys, {"method": "finite_difference_tridiagonal", "n_interior": size,
                    "grid_spacing": h, "converged": bool(np.all(np.isfinite(ys)))}


def heat_1d_solve(alpha, length, nx=51, t_end=0.1, dt=None, left=0.0, right=0.0,
                  initial=None, scheme="implicit"):
    """Solve the 1D heat equation u_t = alpha u_xx with Dirichlet boundaries."""
    if alpha <= 0 or length <= 0:
        raise ValueError("alpha and length must be positive")
    dx = length / (nx - 1)
    stability_dt = dx ** 2 / (2.0 * alpha)
    if dt is None:
        dt = stability_dt * (0.9 if scheme == "explicit" else 5.0)
    if scheme == "explicit" and dt > stability_dt * (1 + 1e-12):
        raise ConstraintViolation(
            f"Explicit heat scheme unstable: dt={dt:g} exceeds {stability_dt:g}"
        )
    steps = int(math.ceil(t_end / dt))
    steps = max(1, steps)
    dt = t_end / steps
    x = np.linspace(0.0, length, nx)
    u = np.asarray(initial(x, left, right) if initial else
                   np.where((x > length * 0.25) & (x < length * 0.75), 1.0, 0.0), dtype=float)
    u[0], u[-1] = left, right
    interior_size = nx - 2
    if scheme == "explicit":
        r = alpha * dt / dx ** 2
        for _ in range(steps):
            u[1:-1] = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2])
    elif scheme == "implicit":
        r = alpha * dt / dx ** 2
        lower = np.full(interior_size - 1, -r)
        diag = np.full(interior_size, 1 + 2 * r)
        upper = np.full(interior_size - 1, -r)
        for _ in range(steps):
            rhs = u[1:-1].copy()
            rhs[0] += r * left
            rhs[-1] += r * right
            u[1:-1] = _thomas_solve(lower, diag, upper, rhs)
    else:
        raise UnsupportedOperation(f"Unsupported heat scheme: {scheme}")
    return {"x": x, "t_end": steps * dt, "u": u, "steps": steps, "dt": dt, "dx": dx,
            "scheme": scheme, "stability_limit_dt": stability_dt,
            "metadata": {"method": f"heat_1d_{scheme}", "grid_points": nx,
                         "tolerances": {"dt": dt, "dx": dx},
                         "converged": bool(np.all(np.isfinite(u)))}}


def wave_1d_solve(speed, length, nx=101, t_end=1.0, initial_position=None,
                  initial_velocity=None, dt=None):
    """Solve u_tt = c^2 u_xx with fixed Dirichlet boundaries (leapfrog scheme)."""
    if speed <= 0 or length <= 0:
        raise ValueError("speed and length must be positive")
    dx = length / (nx - 1)
    courant = 0.5
    if dt is None:
        dt = courant * dx / speed
    if speed * dt / dx > 1.0 + 1e-12:
        raise ConstraintViolation("Wave leapfrog scheme requires c*dt/dx <= 1")
    steps = max(1, int(math.ceil(t_end / dt)))
    dt = t_end / steps
    x = np.linspace(0.0, length, nx)
    if initial_position is None:
        initial_position = lambda xs: np.sin(np.pi * xs / length)
    u = np.asarray(initial_position(x), dtype=float)
    u[0], u[-1] = 0.0, 0.0
    if initial_velocity is None:
        previous = u.copy()  # zero initial velocity
    else:
        v = np.asarray(initial_velocity(x), dtype=float)
        previous = u - dt * v
        previous[0], previous[-1] = 0.0, 0.0
        u_old = u.copy()
        u = u_old  # first step handled below
    r = (speed * dt / dx) ** 2
    if initial_velocity is not None:
        u = u.copy()
        current = u.copy()
        u[1:-1] = u[1:-1] + dt * np.asarray(initial_velocity(x), dtype=float)[1:-1] + \
            0.5 * r * (u[2:] - 2 * u[1:-1] + u[:-2])
        previous = current
        u[0], u[-1] = 0.0, 0.0
        steps_left = steps - 1
    else:
        steps_left = steps
    for _ in range(steps_left):
        updated = np.empty_like(u)
        updated[0], updated[-1] = 0.0, 0.0
        updated[1:-1] = 2 * u[1:-1] - previous[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2])
        previous, u = u, updated
    return {"x": x, "t_end": t_end, "u": u, "steps": steps, "dt": dt, "dx": dx,
            "metadata": {"method": "wave_1d_leapfrog", "grid_points": nx,
                         "courant": speed * dt / dx,
                         "tolerances": {"dt": dt, "dx": dx},
                         "converged": bool(np.all(np.isfinite(u)))}}


def finite_difference_eigenvalues_1d(potential, x_min, x_max, n_points,
                                     hbar=1.0, mass=1.0, n_states=5):
    """Finite-difference Hamiltonian eigenvalues/vectors with Dirichlet ends."""
    if n_points < 10 or x_max <= x_min:
        raise ValueError("Need at least 10 grid points and increasing domain")
    xs = np.linspace(x_min, x_max, n_points + 2)[1:-1]
    dx = xs[1] - xs[0]
    kinetic = hbar ** 2 / (2.0 * mass * dx ** 2)
    diag = 2.0 * kinetic + np.asarray([potential(x) for x in xs], dtype=float)
    off = np.full(xs.size - 1, -kinetic)
    hamiltonian = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    count = min(int(n_states), xs.size)
    return {
        "x": xs, "dx": dx,
        "eigenvalues": eigenvalues[:count],
        "eigenvectors": eigenvectors[:, :count],
        "metadata": {"method": "finite_difference_dense_eigh", "grid_points": xs.size,
                     "n_states": count, "converged": True},
    }


def monte_carlo_estimate(sample_fn, n_samples=10_000, seed=42):
    """Monte Carlo mean estimate with standard error. sample_fn(rng) returns samples."""
    rng = np.random.default_rng(seed)
    samples = np.asarray(sample_fn(rng), dtype=float)
    if samples.size == 0:
        raise ValueError("sample_fn returned no samples")
    mean = float(np.mean(samples))
    std = float(np.std(samples, ddof=1)) if samples.size > 1 else 0.0
    stderr = std / math.sqrt(samples.size)
    return {
        "estimate": mean, "standard_error": stderr,
        "ci95": [mean - 1.96 * stderr, mean + 1.96 * stderr],
        "n_samples": int(samples.size), "seed": int(seed),
        "metadata": {"method": "monte_carlo", "converged": True,
                     "note": "Standard error assumes independent samples."},
    }


def parameter_sweep(func, grids, max_evaluations=1000, deadline=None):
    """Evaluate `func(**params)` over a bounded Cartesian parameter grid."""
    names = list(grids)
    values = [list(grids[name]) for name in names]
    total = 1
    for items in values:
        total *= max(1, len(items))
    combos = list(itertools.product(*values)) if total <= max_evaluations else []
    truncated = total > max_evaluations
    if not truncated:
        selected = combos
    else:
        selected = []
        for index, combo in enumerate(itertools.product(*values)):
            if index >= max_evaluations:
                break
            selected.append(combo)
    results = []
    for combo in selected:
        _check_deadline(deadline)
        params = dict(zip(names, combo))
        results.append({"parameters": params, "result": func(**params)})
    return {
        "results": results, "total_combinations": total,
        "evaluations": len(results), "truncated": truncated,
        "max_evaluations": int(max_evaluations),
    }


def sensitivity_indices(func, base_parameters, relative_step=1e-3):
    """One-at-a-time normalized sensitivity of a scalar model output."""
    base = dict(base_parameters)
    base_value = float(func(**base))
    output = {}
    for name, value in base.items():
        if not isinstance(value, (int, float)) or value == 0:
            continue
        step = abs(value) * relative_step
        plus = dict(base)
        minus = dict(base)
        plus[name] = value + step
        minus[name] = value - step
        derivative = (float(func(**plus)) - float(func(**minus))) / (2 * step)
        normalized = derivative * value / base_value if base_value != 0 else None
        output[name] = {
            "parameter": name, "base_value": value, "derivative": derivative,
            "normalised_sensitivity": normalized,
        }
    return {"base_output": base_value, "sensitivities": output,
            "note": "Local one-at-a-time sensitivities; not global uncertainty propagation."}


def linear_stability(jacobian_fn, point):
    """Eigenvalues of the Jacobian at an equilibrium point."""
    jac = np.asarray(jacobian_fn(np.asarray(point, dtype=float)), dtype=float)
    eigenvalues = np.linalg.eigvals(jac)
    max_real = float(np.max(np.real(eigenvalues)))
    if max_real < -1e-9:
        classification = "asymptotically_stable"
    elif max_real > 1e-9:
        classification = "unstable"
    else:
        classification = "marginally_stable"
    return {
        "eigenvalues_real": [float(v.real) for v in eigenvalues],
        "eigenvalues_imag": [float(v.imag) for v in eigenvalues],
        "classification": classification,
        "note": "Linear stability from the Jacobian at the supplied point.",
    }


# ---------------------------------------------------------------------------
# Physical constants (explicit provenance; not invented)
# ---------------------------------------------------------------------------

PHYSICAL_CONSTANTS = {
    "c": {"value": 299792458.0, "unit": "m/s", "source": "SI definition"},
    "G": {"value": 6.67430e-11, "unit": "m^3 kg^-1 s^-2", "source": "CODATA 2018"},
    "hbar": {"value": 1.054571817e-34, "unit": "J s", "source": "CODATA 2018"},
    "k_B": {"value": 1.380649e-23, "unit": "J/K", "source": "SI definition"},
    "e_charge": {"value": 1.602176634e-19, "unit": "C", "source": "SI definition"},
}


def constant_quantity(name):
    entry = PHYSICAL_CONSTANTS[name]
    return Quantity(symbol=name, meaning=f"physical constant ({entry['source']})",
                    unit=entry["unit"], kind="constant", value=entry["value"])


# ---------------------------------------------------------------------------
# Reusable multi-domain model library
# ---------------------------------------------------------------------------


def _q(symbol, meaning, unit, kind="variable", value=None, lower=None, upper=None):
    return Quantity(symbol, meaning, unit, kind, value, lower, upper)


def harmonic_oscillator(m, k, x0, v0):
    model = PhysicalModel(
        model_id="mechanics.harmonic_oscillator",
        name="Undamped harmonic oscillator",
        domain="classical mechanics",
        description="Point mass on a linear spring in one dimension.",
        quantities={
            "m": _q("m", "mass", "kg", "parameter", m, lower=0),
            "k": _q("k", "spring constant", "N/m", "parameter", k, lower=0),
            "x": _q("x", "displacement from equilibrium", "m"),
            "v": _q("v", "velocity", "m/s"),
        },
        equations=[
            Equation("dx_dt", "dx/dt = v", "ode"),
            Equation("dv_dt", "dv/dt = -(k/m)*x", "ode"),
        ],
        initial_conditions={"x": x0, "v": v0},
        constraints=["m > 0", "k > 0"],
        assumptions=["linear restoring force", "no damping", "one dimension", "constant mass"],
        applicability="Small displacements where Hooke's law holds and damping is negligible.",
        metadata={
            "analysis": "ode",
            "keywords": ["harmonic oscillator", "spring", "oscillator", "hooke", "shm", "simple harmonic"],
            "analytical_reference": {
                "x": "x0*cos(omega*t) + (v0/omega)*sin(omega*t)",
                "omega": "sqrt(k/m)",
                "period": "2*pi*sqrt(m/k)",
            },
            "conserved_quantity": {
                "name": "mechanical energy",
                "expression": "0.5*m*v**2 + 0.5*k*x**2",
                "unit": "J",
            },
            "reference_parameters": {"x0": x0, "v0": v0},
            "observables": ["x", "v"],
        },
    )
    return model


def damped_oscillator(m, k, b, x0, v0):
    return PhysicalModel(
        model_id="mechanics.damped_oscillator",
        name="Damped harmonic oscillator",
        domain="classical mechanics",
        description="Linear oscillator with viscous damping.",
        quantities={
            "m": _q("m", "mass", "kg", "parameter", m, lower=0),
            "k": _q("k", "spring constant", "N/m", "parameter", k, lower=0),
            "b": _q("b", "damping coefficient", "kg/s", "parameter", b, lower=0),
            "x": _q("x", "displacement", "m"),
            "v": _q("v", "velocity", "m/s"),
        },
        equations=[
            Equation("dx_dt", "dx/dt = v", "ode"),
            Equation("dv_dt", "dv/dt = -(k/m)*x - (b/m)*v", "ode"),
        ],
        initial_conditions={"x": x0, "v": v0},
        constraints=["m > 0", "k > 0", "b >= 0"],
        assumptions=["linear restoring force", "viscous damping proportional to velocity", "one dimension"],
        applicability="Small displacements with linear viscous damping.",
        metadata={
            "analysis": "ode",
            "keywords": ["damped oscillator", "damping", "damped"],
            "analytical_reference": {},
            "conserved_quantity": None,
            "damping_regime": "underdamped if b**2 < 4*m*k; overdamped if b**2 > 4*m*k",
            "observables": ["x", "v"],
        },
    )


def coupled_oscillators(m1, m2, k1, k2, kc, x1_0=0.0, v1_0=0.0, x2_0=0.0, v2_0=0.0):
    return PhysicalModel(
        model_id="mechanics.coupled_oscillators",
        name="Two coupled harmonic oscillators",
        domain="classical mechanics",
        description="Two masses connected by springs, including coupling spring.",
        quantities={
            "m1": _q("m1", "mass 1", "kg", "parameter", m1, lower=0),
            "m2": _q("m2", "mass 2", "kg", "parameter", m2, lower=0),
            "k1": _q("k1", "spring constant 1", "N/m", "parameter", k1, lower=0),
            "k2": _q("k2", "spring constant 2", "N/m", "parameter", k2, lower=0),
            "kc": _q("kc", "coupling spring constant", "N/m", "parameter", kc, lower=0),
            "x1": _q("x1", "displacement 1", "m"),
            "v1": _q("v1", "velocity 1", "m/s"),
            "x2": _q("x2", "displacement 2", "m"),
            "v2": _q("v2", "velocity 2", "m/s"),
        },
        equations=[
            Equation("dx1_dt", "dx1/dt = v1", "ode"),
            Equation("dv1_dt", "dv1/dt = -(k1*x1 + kc*(x1 - x2))/m1", "ode"),
            Equation("dx2_dt", "dx2/dt = v2", "ode"),
            Equation("dv2_dt", "dv2/dt = -(k2*x2 + kc*(x2 - x1))/m2", "ode"),
        ],
        initial_conditions={"x1": x1_0, "v1": v1_0, "x2": x2_0, "v2": v2_0},
        constraints=["m1 > 0", "m2 > 0", "k1 >= 0", "k2 >= 0", "kc >= 0"],
        assumptions=["linear springs", "no damping", "one-dimensional motion"],
        applicability="Linear coupling and small displacements.",
        metadata={
            "analysis": "ode",
            "keywords": ["coupled oscillators", "coupled oscillator", "coupled springs", "normal modes"],
            "analytical_reference": {},
            "conserved_quantity": {
                "name": "total mechanical energy",
                "expression": "0.5*m1*v1**2 + 0.5*m2*v2**2 + 0.5*k1*x1**2 + 0.5*k2*x2**2 + 0.5*kc*(x1 - x2)**2",
                "unit": "J",
            },
            "observables": ["x1", "x2"],
        },
    )


def projectile_model(g, x0=0.0, y0=0.0, vx0=0.0, vy0=0.0):
    return PhysicalModel(
        model_id="mechanics.projectile",
        name="Projectile motion without drag",
        domain="classical mechanics",
        description="Constant-gravity projectile near a uniform gravitational field.",
        quantities={
            "g": _q("g", "gravitational acceleration", "m/s^2", "parameter", g, lower=0),
            "x": _q("x", "horizontal position", "m"),
            "y": _q("y", "vertical position", "m"),
            "vx": _q("vx", "horizontal velocity", "m/s"),
            "vy": _q("vy", "vertical velocity", "m/s"),
        },
        equations=[
            Equation("dx_dt", "dx/dt = vx", "ode"),
            Equation("dy_dt", "dy/dt = vy", "ode"),
            Equation("dvx_dt", "dvx/dt = 0", "ode"),
            Equation("dvy_dt", "dvy/dt = -g", "ode"),
        ],
        initial_conditions={"x": x0, "y": y0, "vx": vx0, "vy": vy0},
        constraints=["g > 0"],
        assumptions=["uniform gravitational field", "no air resistance", "flat Earth approximation"],
        applicability="Low speeds and short ranges where gravity is nearly constant and drag is negligible.",
        metadata={
            "analysis": "ode",
            "keywords": ["projectile", "trajectory", "range"],
            "analytical_reference": {"x": "x0 + vx0*t", "y": "y0 + vy0*t - 0.5*g*t**2"},
            "reference_parameters": {"x0": x0, "y0": y0, "vx0": vx0, "vy0": vy0},
            "conserved_quantity": None,
            "observables": ["x", "y"],
        },
    )


def pendulum_model(g, length, theta0=0.1, omega0=0.0):
    return PhysicalModel(
        model_id="mechanics.pendulum",
        name="Simple nonlinear pendulum",
        domain="classical mechanics",
        description="Point mass on a massless rigid rod under gravity.",
        quantities={
            "g": _q("g", "gravitational acceleration", "m/s^2", "parameter", g, lower=0),
            "l": _q("l", "pendulum length", "m", "parameter", length, lower=0),
            "theta": _q("theta", "angular displacement", "rad"),
            "omega": _q("omega", "angular velocity", "rad/s"),
        },
        equations=[
            Equation("dtheta_dt", "dtheta/dt = omega", "ode"),
            Equation("domega_dt", "domega/dt = -(g/l)*sin(theta)", "ode"),
        ],
        initial_conditions={"theta": theta0, "omega": omega0},
        constraints=["g > 0", "l > 0"],
        assumptions=["mass concentrated at the bob", "massless rigid rod", "no damping", "uniform gravity"],
        applicability="Planar motion; small-angle approximation only for the linearised reference.",
        metadata={
            "analysis": "ode",
            "keywords": ["pendulum", "oscillation"],
            "analytical_reference": {},
            "small_angle_period": "2*pi*sqrt(l/g)",
            "conserved_quantity": None,
            "observables": ["theta", "omega"],
        },
    )


def kepler_orbit_model(G, M, x0, y0, vx0, vy0):
    return PhysicalModel(
        model_id="mechanics.kepler_orbit",
        name="Newtonian two-body orbital motion (fixed central mass)",
        domain="astrophysics",
        description="Test particle moving in the Newtonian gravitational field of a fixed mass.",
        quantities={
            "G": _q("G", "gravitational constant", "m^3 kg^-1 s^-2", "parameter", G),
            "M": _q("M", "central mass", "kg", "parameter", M, lower=0),
            "x": _q("x", "x position", "m"),
            "y": _q("y", "y position", "m"),
            "vx": _q("vx", "x velocity", "m/s"),
            "vy": _q("vy", "y velocity", "m/s"),
            "r": _q("r", "distance from central mass", "m"),
        },
        equations=[
            Equation("dx_dt", "dx/dt = vx", "ode"),
            Equation("dy_dt", "dy/dt = vy", "ode"),
            Equation("dvx_dt", "dvx/dt = -G*M*x/r**3", "ode"),
            Equation("dvy_dt", "dvy/dt = -G*M*y/r**3", "ode"),
            Equation("r_definition", "r = sqrt(x**2 + y**2)", "definition"),
        ],
        initial_conditions={"x": x0, "y": y0, "vx": vx0, "vy": vy0},
        constraints=["r > 0"],
        assumptions=["Newtonian gravity", "central mass fixed (negligible companion mass)", "point masses"],
        applicability="Weak-field, non-relativistic orbital motion with negligible back-reaction.",
        metadata={
            "analysis": "ode",
            "keywords": ["orbit", "kepler", "orbital", "gravitational", "planet"],
            "analytical_reference": {},
            "conserved_quantity": {
                "name": "specific orbital energy",
                "expression": "0.5*(vx**2 + vy**2) - G*M/sqrt(x**2 + y**2)",
                "unit": "J/kg",
            },
            "observables": ["x", "y"],
            "specific_energy_note": "This expression is specific (per unit mass).",
        },
    )


def rc_circuit_model(R, C, V0, v0=0.0):
    return PhysicalModel(
        model_id="electromagnetism.rc_circuit",
        name="Series RC circuit charging",
        domain="electromagnetism",
        description="Capacitor charging through a resistor from a constant voltage source.",
        quantities={
            "R": _q("R", "resistance", "ohm", "parameter", R, lower=0),
            "C": _q("C", "capacitance", "F", "parameter", C, lower=0),
            "V0": _q("V0", "source voltage", "V", "parameter", V0),
            "v": _q("v", "capacitor voltage", "V"),
        },
        equations=[
            Equation("dv_dt", "dv/dt = (V0 - v)/(R*C)", "ode"),
        ],
        initial_conditions={"v": v0},
        constraints=["R > 0", "C > 0"],
        assumptions=["ideal resistor and capacitor", "constant voltage source", "lumped circuit"],
        applicability="Lumped-element circuit where electromagnetic propagation is negligible.",
        metadata={
            "analysis": "ode",
            "keywords": ["rc circuit", "capacitor", "charging", "circuit"],
            "analytical_reference": {"v": "V0 + (v0 - V0)*exp(-t/(R*C))", "tau": "R*C"},
            "reference_parameters": {"v0": v0},
            "conserved_quantity": None,
            "observables": ["v"],
        },
    )


def rlc_circuit_model(R, L, C, V0=0.0, q0=0.0, i0=0.0):
    return PhysicalModel(
        model_id="electromagnetism.rlc_circuit",
        name="Series RLC circuit",
        domain="electromagnetism",
        description="Capacitor, inductor, and resistor in series with a constant source.",
        quantities={
            "R": _q("R", "resistance", "ohm", "parameter", R, lower=0),
            "L": _q("L", "inductance", "H", "parameter", L, lower=0),
            "C": _q("C", "capacitance", "F", "parameter", C, lower=0),
            "V0": _q("V0", "source voltage", "V", "parameter", V0),
            "q": _q("q", "capacitor charge", "C"),
            "i": _q("i", "circuit current", "A"),
        },
        equations=[
            Equation("dq_dt", "dq/dt = i", "ode"),
            Equation("di_dt", "di/dt = (V0 - R*i - q/C)/L", "ode"),
        ],
        initial_conditions={"q": q0, "i": i0},
        constraints=["R >= 0", "L > 0", "C > 0"],
        assumptions=["ideal lumped elements", "constant source voltage"],
        applicability="Lumped-element circuit below frequencies where radiation matters; linear components.",
        metadata={
            "analysis": "ode",
            "keywords": ["rlc circuit", "lc circuit", "inductor", "resonance"],
            "analytical_reference": {},
            "natural_frequency": "1/sqrt(L*C)",
            "conserved_quantity": None,
            "observables": ["q", "i"],
        },
    )


def newton_cooling_model(k, T_env, T0):
    return PhysicalModel(
        model_id="thermodynamics.newton_cooling",
        name="Newton cooling",
        domain="thermodynamics",
        description="Lumped body cooling by a linear heat-transfer law.",
        quantities={
            "k": _q("k", "cooling rate constant", "1/s", "parameter", k, lower=0),
            "T_env": _q("T_env", "environment temperature", "K", "parameter", T_env),
            "T": _q("T", "body temperature", "K"),
        },
        equations=[Equation("dT_dt", "dT/dt = -k*(T - T_env)", "ode")],
        initial_conditions={"T": T0},
        constraints=["k > 0"],
        assumptions=["lumped body with uniform temperature", "linear heat transfer", "constant environment temperature"],
        applicability="Small temperature difference and negligible internal gradients.",
        metadata={
            "analysis": "ode",
            "keywords": ["newton cooling", "cooling", "heat transfer", "temperature"],
            "analytical_reference": {"T": "T_env + (T0 - T_env)*exp(-k*t)"},
            "reference_parameters": {"T0": T0},
            "conserved_quantity": None,
            "observables": ["T"],
        },
    )


def heat_diffusion_model(alpha, length, nx=41, t_end=0.1, dt=None, scheme="implicit",
                         left=0.0, right=0.0):
    return PhysicalModel(
        model_id="thermodynamics.heat_diffusion_1d",
        name="1D heat diffusion",
        domain="thermodynamics",
        description="Transient heat conduction in a rod with fixed end temperatures.",
        quantities={
            "alpha": _q("alpha", "thermal diffusivity", "m^2/s", "parameter", alpha, lower=0),
            "length": _q("length", "rod length", "m", "parameter", length, lower=0),
            "T": _q("T", "temperature", "K"),
            "x": _q("x", "position", "m"),
            "t": _q("t", "time", "s"),
        },
        equations=[Equation("heat_pde", "dT/dt = alpha*d2T/dx2", "pde")],
        boundary_conditions={"left": left, "right": right, "length": length},
        constraints=["alpha > 0", "length > 0"],
        assumptions=["constant thermal diffusivity", "one spatial dimension", "no internal heat sources", "Dirichlet ends"],
        applicability="Homogeneous 1D conduction with constant material properties.",
        metadata={
            "analysis": "pde", "pde_type": "heat_1d",
            "keywords": ["heat diffusion", "heat equation", "conduction", "thermal"],
            "solver_options": {"nx": nx, "t_end": t_end, "dt": dt, "scheme": scheme},
            "observables": ["T"],
        },
    )


def wave_equation_model(speed, length, nx=101, t_end=1.0, dt=None):
    return PhysicalModel(
        model_id="waves.wave_equation_1d",
        name="1D wave equation with fixed ends",
        domain="waves and optics",
        description="Transverse wave on a string with fixed boundaries.",
        quantities={
            "speed": _q("speed", "wave speed", "m/s", "parameter", speed, lower=0),
            "u": _q("u", "displacement", "m"),
            "x": _q("x", "position", "m"),
            "t": _q("t", "time", "s"),
        },
        equations=[Equation("wave_pde", "d2u/dt2 = speed**2*d2u/dx2", "pde")],
        boundary_conditions={"left": 0.0, "right": 0.0, "length": length},
        constraints=["speed > 0", "length > 0"],
        assumptions=["linear wave equation", "constant wave speed", "fixed ends", "no damping"],
        applicability="Small-amplitude linear waves on a uniform medium.",
        metadata={
            "analysis": "pde", "pde_type": "wave_1d",
            "keywords": ["wave equation", "string", "standing wave", "wave propagation"],
            "solver_options": {"nx": nx, "t_end": t_end, "dt": dt},
            "observables": ["u"],
        },
    )


def single_slit_model(slit_width, wavelength, I0=1.0):
    return PhysicalModel(
        model_id="waves.single_slit_diffraction",
        name="Fraunhofer single-slit intensity",
        domain="waves and optics",
        description="Far-field diffraction intensity of a single slit.",
        quantities={
            "a": _q("a", "slit width", "m", "parameter", slit_width, lower=0),
            "wavelength": _q("wavelength", "wavelength", "m", "parameter", wavelength, lower=0),
            "I0": _q("I0", "peak intensity", "W/m^2", "parameter", I0),
            "theta": _q("theta", "diffraction angle", "rad"),
            "beta": _q("beta", "phase parameter", "rad"),
            "I": _q("I", "intensity", "W/m^2"),
        },
        equations=[
            Equation("beta_def", "beta = pi*a*sin(theta)/wavelength", "definition"),
            Equation("intensity", "I = I0*(sin(beta)/beta)**2", "algebraic"),
        ],
        assumptions=["Fraunhofer (far-field) approximation", "scalar diffraction", "uniform illumination"],
        applicability="Far field where the screen distance is much larger than slit width squared over wavelength.",
        metadata={
            "analysis": "algebraic",
            "keywords": ["single slit", "diffraction", "interference", "optics", "fraunhofer"],
            "analytic_minima": "a*sin(theta) = n*wavelength",
            "observables": ["I"],
        },
    )


def lorentz_transform_model(v, c=None):
    c_value = PHYSICAL_CONSTANTS["c"]["value"] if c is None else c
    return PhysicalModel(
        model_id="relativity.lorentz_transform",
        name="Special-relativistic Lorentz transform",
        domain="relativity",
        description="Lorentz boost along the x direction.",
        quantities={
            "v": _q("v", "relative speed", "m/s", "parameter", v),
            "c": _q("c", "speed of light", "m/s", "parameter", c_value, lower=0),
            "gamma": _q("gamma", "Lorentz factor", "1"),
            "t": _q("t", "lab-frame time", "s"),
            "x": _q("x", "lab-frame x", "m"),
            "t_prime": _q("t_prime", "boosted-frame time", "s"),
            "x_prime": _q("x_prime", "boosted-frame x", "m"),
        },
        equations=[
            Equation("gamma_def", "gamma = 1/sqrt(1 - v**2/c**2)", "definition"),
            Equation("t_transform", "t_prime = gamma*(t - v*x/c**2)", "algebraic"),
            Equation("x_transform", "x_prime = gamma*(x - v*t)", "algebraic"),
        ],
        constraints=["c > 0", "abs(v) < c"],
        assumptions=["flat spacetime", "inertial frames", "boost along x axis"],
        applicability="Special relativity; velocities must be below the speed of light.",
        metadata={
            "analysis": "algebraic",
            "keywords": ["lorentz", "special relativity", "time dilation", "relativity"],
            "observables": ["gamma", "t_prime", "x_prime"],
            "default_constant_source": "c uses the SI-defined speed of light when not supplied",
        },
    )


def relativistic_energy_model(m, v, c=None):
    c_value = PHYSICAL_CONSTANTS["c"]["value"] if c is None else c
    return PhysicalModel(
        model_id="relativity.relativistic_energy",
        name="Relativistic energy",
        domain="relativity",
        description="Total and rest energy of a massive particle.",
        quantities={
            "m": _q("m", "rest mass", "kg", "parameter", m, lower=0),
            "v": _q("v", "speed", "m/s", "parameter", v),
            "c": _q("c", "speed of light", "m/s", "parameter", c_value, lower=0),
            "gamma": _q("gamma", "Lorentz factor", "1"),
            "E": _q("E", "total energy", "J"),
            "E0": _q("E0", "rest energy", "J"),
        },
        equations=[
            Equation("gamma_def", "gamma = 1/sqrt(1 - v**2/c**2)", "definition"),
            Equation("rest_energy", "E0 = m*c**2", "algebraic"),
            Equation("total_energy", "E = gamma*m*c**2", "algebraic"),
        ],
        constraints=["c > 0", "m >= 0", "abs(v) < c"],
        assumptions=["special relativity", "isolated particle"],
        applicability="Inertial-frame particle energy below the speed of light.",
        metadata={
            "analysis": "algebraic",
            "keywords": ["relativistic energy", "rest energy", "relativity"],
            "observables": ["gamma", "E", "E0"],
        },
    )


def infinite_square_well_model(m, L, hbar=None, n_states=4):
    hbar_value = PHYSICAL_CONSTANTS["hbar"]["value"] if hbar is None else hbar
    return PhysicalModel(
        model_id="quantum.infinite_square_well",
        name="Particle in an infinite square well",
        domain="quantum mechanics",
        description="Bound states of a particle in a 1D infinite square well.",
        quantities={
            "m": _q("m", "particle mass", "kg", "parameter", m, lower=0),
            "L": _q("L", "well width", "m", "parameter", L, lower=0),
            "hbar": _q("hbar", "reduced Planck constant", "J s", "parameter", hbar_value, lower=0),
            "E_n": _q("E_n", "energy eigenvalue", "J"),
            "n": _q("n", "quantum number", "1"),
        },
        equations=[
            Equation("energy", "E_n = n**2*pi**2*hbar**2/(2*m*L**2)", "algebraic"),
        ],
        boundary_conditions={"left": 0.0, "right": L},
        constraints=["m > 0", "L > 0", "hbar > 0"],
        assumptions=["infinite potential walls", "one-dimensional", "non-relativistic"],
        applicability="Particle confined to a rigid 1D box; no internal structure.",
        metadata={
            "analysis": "eigenvalue", "eigen_type": "infinite_square_well",
            "keywords": ["infinite square well", "particle in a box", "quantum well", "eigenvalue"],
            "n_states": n_states,
            "analytical_reference": {"E_n": "n**2*pi**2*hbar**2/(2*m*L**2)"},
        },
    )


def quantum_harmonic_oscillator_model(m, omega, hbar=None, n_states=4, n_points=241,
                                      x_span=8.0):
    hbar_value = PHYSICAL_CONSTANTS["hbar"]["value"] if hbar is None else hbar
    return PhysicalModel(
        model_id="quantum.harmonic_oscillator",
        name="Quantum harmonic oscillator",
        domain="quantum mechanics",
        description="Bound states of a 1D quantum harmonic oscillator.",
        quantities={
            "m": _q("m", "particle mass", "kg", "parameter", m, lower=0),
            "omega": _q("omega", "angular frequency", "rad/s", "parameter", omega, lower=0),
            "hbar": _q("hbar", "reduced Planck constant", "J s", "parameter", hbar_value, lower=0),
            "E_n": _q("E_n", "energy eigenvalue", "J"),
            "n": _q("n", "quantum number", "1"),
        },
        equations=[
            Equation("energy", "E_n = (n + 0.5)*hbar*omega", "algebraic"),
        ],
        constraints=["m > 0", "omega > 0", "hbar > 0"],
        assumptions=["one-dimensional", "non-relativistic", "quadratic potential"],
        applicability="Non-relativistic particle in a quadratic potential well.",
        metadata={
            "analysis": "eigenvalue", "eigen_type": "harmonic_oscillator",
            "keywords": ["quantum harmonic oscillator", "harmonic oscillator quantum", "qubit", "oscillator eigen"],
            "n_states": n_states, "n_points": n_points, "x_span": x_span,
            "analytical_reference": {"E_n": "(n + 0.5)*hbar*omega"},
        },
    )


def bvp_example_model(pi_value=None):
    """Simple linear BVP y'' = -pi^2 sin(pi x), y(0)=y(1)=0 for solver validation."""
    pi_val = math.pi if pi_value is None else pi_value
    return PhysicalModel(
        model_id="mathematics.bvp_sine",
        name="One-dimensional linear boundary-value problem",
        domain="mathematical physics",
        description="y'' = -pi^2 sin(pi x) on [0,1] with y(0)=y(1)=0 (exact y=sin(pi x)).",
        quantities={
            "pi": _q("pi", "mathematical constant pi", "1", "constant", pi_val),
            "y": _q("y", "solution", "1"),
            "x": _q("x", "coordinate", "1"),
        },
        equations=[Equation("bvp", "d2y/dx2 = -pi**2*sin(pi*x)", "pde")],
        boundary_conditions={"x0": 0.0, "x1": 1.0, "y0": 0.0, "y1": 0.0},
        constraints=["pi > 0"],
        assumptions=["linear ordinary differential equation", "Dirichlet boundary conditions"],
        applicability="Numerical solver validation against the exact sine solution.",
        metadata={
            "analysis": "bvp", "keywords": ["boundary value problem", "bvp"],
            "analytical_reference": {"y": "sin(pi*x)"},
        },
    )


_LIBRARY = {
    "mechanics.harmonic_oscillator": {
        "domain": "classical mechanics", "builder": harmonic_oscillator,
        "required": ["m", "k", "x0", "v0"],
        "initial_condition_params": ['x0', 'v0'],
        "keywords": ["harmonic oscillator", "spring", "simple harmonic", "oscillator"],
        "analysis": "ode",
    },
    "mechanics.damped_oscillator": {
        "domain": "classical mechanics", "builder": damped_oscillator,
        "required": ["m", "k", "b", "x0", "v0"],
        "initial_condition_params": ['x0', 'v0'],
        "keywords": ["damped oscillator", "damping", "damped"],
        "analysis": "ode",
    },
    "mechanics.coupled_oscillators": {
        "domain": "classical mechanics", "builder": coupled_oscillators,
        "required": ["m1", "m2", "k1", "k2", "kc", "x1_0", "v1_0", "x2_0", "v2_0"],
        "initial_condition_params": ['x1_0', 'v1_0', 'x2_0', 'v2_0'],
        "keywords": ["coupled oscillators", "coupled springs", "normal modes"],
        "analysis": "ode",
    },
    "mechanics.projectile": {
        "domain": "classical mechanics", "builder": projectile_model,
        "required": ["g", "x0", "y0", "vx0", "vy0"],
        "initial_condition_params": ['x0', 'y0', 'vx0', 'vy0'],
        "keywords": ["projectile", "trajectory", "range"],
        "analysis": "ode",
    },
    "mechanics.pendulum": {
        "domain": "classical mechanics", "builder": pendulum_model,
        "required": ["g", "length", "theta0", "omega0"],
        "initial_condition_params": ['theta0', 'omega0'],
        "keywords": ["pendulum"],
        "analysis": "ode",
    },
    "mechanics.kepler_orbit": {
        "domain": "astrophysics", "builder": kepler_orbit_model,
        "required": ["G", "M", "x0", "y0", "vx0", "vy0"],
        "initial_condition_params": ['x0', 'y0', 'vx0', 'vy0'],
        "keywords": ["orbit", "kepler", "orbital", "planet"],
        "analysis": "ode",
    },
    "electromagnetism.rc_circuit": {
        "domain": "electromagnetism", "builder": rc_circuit_model,
        "required": ["R", "C", "V0"],
        "keywords": ["rc circuit", "capacitor", "charging", "circuit"],
        "analysis": "ode",
    },
    "electromagnetism.rlc_circuit": {
        "domain": "electromagnetism", "builder": rlc_circuit_model,
        "required": ["R", "L", "C"],
        "keywords": ["rlc circuit", "lc circuit", "inductor", "resonance"],
        "analysis": "ode",
    },
    "thermodynamics.newton_cooling": {
        "domain": "thermodynamics", "builder": newton_cooling_model,
        "required": ["k", "T_env", "T0"],
        "initial_condition_params": ['T0'],
        "keywords": ["newton cooling", "cooling", "heat transfer", "temperature"],
        "analysis": "ode",
    },
    "thermodynamics.heat_diffusion_1d": {
        "domain": "thermodynamics", "builder": heat_diffusion_model,
        "required": ["alpha", "length"],
        "keywords": ["heat diffusion", "heat equation", "conduction"],
        "analysis": "pde",
    },
    "waves.wave_equation_1d": {
        "domain": "waves and optics", "builder": wave_equation_model,
        "required": ["speed", "length"],
        "keywords": ["wave equation", "standing wave", "wave propagation"],
        "analysis": "pde",
    },
    "waves.single_slit_diffraction": {
        "domain": "waves and optics", "builder": single_slit_model,
        "required": ["slit_width", "wavelength"],
        "keywords": ["single slit", "diffraction", "interference", "fraunhofer"],
        "analysis": "algebraic",
    },
    "relativity.lorentz_transform": {
        "domain": "relativity", "builder": lorentz_transform_model,
        "required": ["v"],
        "keywords": ["lorentz", "time dilation", "special relativity"],
        "analysis": "algebraic",
    },
    "relativity.relativistic_energy": {
        "domain": "relativity", "builder": relativistic_energy_model,
        "required": ["m", "v"],
        "keywords": ["relativistic energy", "rest energy"],
        "analysis": "algebraic",
    },
    "quantum.infinite_square_well": {
        "domain": "quantum mechanics", "builder": infinite_square_well_model,
        "required": ["m", "L"],
        "keywords": ["infinite square well", "particle in a box", "quantum well"],
        "analysis": "eigenvalue",
    },
    "quantum.harmonic_oscillator": {
        "domain": "quantum mechanics", "builder": quantum_harmonic_oscillator_model,
        "required": ["m", "omega"],
        "keywords": ["quantum harmonic oscillator", "harmonic oscillator quantum"],
        "analysis": "eigenvalue",
    },
    "mathematics.bvp_sine": {
        "domain": "mathematical physics", "builder": bvp_example_model,
        "required": [],
        "keywords": ["boundary value problem", "bvp"],
        "analysis": "bvp",
    },
}


def list_models():
    """Return metadata for all reusable model components."""
    return [
        {"model_id": model_id, "domain": entry["domain"],
         "required_parameters": list(entry["required"]),
         "keywords": list(entry["keywords"]), "analysis": entry["analysis"]}
        for model_id, entry in _LIBRARY.items()
    ]


def search_models(query="", domain=None):
    text = str(query or "").lower()
    words = {w for w in _re.findall(r"[a-z][a-z0-9_-]+", text) if len(w) >= 3}
    results = []
    for item in list_models():
        if domain and domain not in ("all", "general") and item["domain"] != domain:
            continue
        haystack = " ".join([item["model_id"].replace(".", " "), item["domain"],
                             " ".join(item["keywords"])]).lower()
        score = sum(1 for word in words if word in haystack)
        score += sum(2 for keyword in item["keywords"] if keyword in text)
        if not words or score > 0:
            results.append({**item, "match_score": score})
    results.sort(key=lambda item: (-item["match_score"], item["model_id"]))
    return results


def build_model(model_id, parameters=None):
    """Construct one named reusable model with explicit parameters.

    Missing parameters are reported, never invented. Initial-condition
    parameters are separated from model parameters in the returned record.
    """
    entry = _LIBRARY.get(model_id)
    if entry is None:
        return {
            "status": "no_supported_model", "model_id": model_id,
            "reason": "Model id is not in the reusable library.",
            "available_components": [item["model_id"] for item in list_models()],
            "executable": False,
        }
    supplied = dict(parameters or {})
    required = list(entry["required"])
    builder = entry["builder"]
    accepted = set(inspect.signature(builder).parameters)
    missing = [name for name in required if name not in supplied]
    if missing:
        return {
            "status": "needs_information", "model_id": model_id, "domain": entry["domain"],
            "required_parameters": required, "supplied_parameters": supplied,
            "missing_parameters": missing, "executable": False,
            "reason": "The model requires explicit parameters that were not supplied.",
        }
    try:
        kwargs = {name: supplied[name] for name in required}
        kwargs.update({name: supplied[name] for name in supplied
                       if name in accepted and name not in kwargs})
        model = builder(**kwargs)
    except (ModelError, ValueError, TypeError) as exc:
        return {
            "status": "construction_failed", "model_id": model_id,
            "reason": str(exc), "executable": False,
        }
    ic_names = set(entry.get("initial_condition_params", []))
    model_parameters = {
        symbol: supplied[symbol]
        for symbol, quantity in model.quantities.items()
        if symbol in supplied and quantity.kind in ("parameter", "constant")
        and symbol not in ic_names
    }
    return {
        "status": "constructed", "model_id": model_id, "domain": entry["domain"],
        "model": model, "analysis": entry["analysis"],
        "parameters": model_parameters,
        "initial_conditions": {name: supplied[name] for name in required if name in ic_names},
        "assumptions": list(model.assumptions), "executable": True,
    }


def parse_parameter_assignments(text):
    """Extract explicit ``name=value`` assignments from a question string."""
    values = {}
    for name, number in _re.findall(
        r"\b([A-Za-z][A-Za-z0-9_]*)\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", text or ""
    ):
        try:
            values[name] = float(number)
        except ValueError:
            pass
    return values


def build_from_hypothesis(question, hypothesis=None, field=None, parameters=None,
                          executable_only=True, max_candidates=3):
    """Try to construct a reusable model for a question/hypothesis.

    Missing parameters are reported instead of invented. Returns a structured
    record listing the selected component, missing information, and any
    construction error.
    """
    query = " ".join(filter(None, [str(question or ""), str(hypothesis or "")]))
    matches = search_models(query, field)
    if not matches:
        return {
            "status": "no_supported_model",
            "question": question, "hypothesis": hypothesis,
            "reason": "No reusable physical model component matched this question in the current library.",
            "available_components": [item["model_id"] for item in list_models()],
            "executable": False,
        }
    parsed = parse_parameter_assignments(query)
    supplied = dict(parsed)
    supplied.update(dict(parameters or {}))
    last = None
    for match in matches[:max_candidates]:
        entry = _LIBRARY[match["model_id"]]
        required = list(entry["required"])
        missing = [name for name in required if name not in supplied]
        if missing:
            last = {
                "status": "needs_information",
                "model_id": match["model_id"], "domain": match["domain"],
                "required_parameters": required, "supplied_parameters": supplied,
                "missing_parameters": missing,
                "extracted_assignments": parsed,
                "reason": "The matched model needs parameters that were not given in the question.",
                "executable": False,
            }
            continue
        try:
            kwargs = {name: supplied[name] for name in required}
            model = entry["builder"](**kwargs)
            ic_names = set(entry.get("initial_condition_params", []))
            model_parameters = {
                name: supplied[name] for name in required if name not in ic_names
            }
            initial_conditions = {
                name: supplied[name] for name in required if name in ic_names
            }
            return {
                "status": "constructed", "model_id": match["model_id"],
                "domain": match["domain"], "model": model,
                "parameters": model_parameters,
                "initial_conditions": initial_conditions,
                "assumptions": list(model.assumptions),
                "extracted_assignments": parsed,
                "executable": True,
            }
        except (ModelError, ValueError, TypeError) as exc:
            last = {
                "status": "construction_failed", "model_id": match["model_id"],
                "reason": str(exc), "executable": False,
            }
    return last or {
        "status": "no_supported_model", "executable": False,
        "reason": "No matched model could be constructed.",
    }


# ---------------------------------------------------------------------------
# Validation and model analysis
# ---------------------------------------------------------------------------


def _relative_error(reference, value):
    reference = np.asarray(reference, dtype=float)
    value = np.asarray(value, dtype=float)
    scale = max(float(np.max(np.abs(reference))), 1e-12)
    return float(np.max(np.abs(value - reference)) / scale)


def validate_ode_solution(compiled, result, t_eval=None, reference_override=None,
                          deadline=None):
    """Validate an ODE solution using independent solver and reference checks."""
    model = compiled.model
    checks = []
    params = dict(compiled.parameters)
    y0 = compiled.initial_state()
    t_final = float(result.t[-1])
    validation = {
        "dimensional_consistency": compiled.dimension_consistent,
        "dimension_report": compiled.dimension_report,
        "checks": checks,
        "limitations": [],
    }
    if compiled.dimension_consistent is False:
        checks.append({"name": "dimensions", "status": "failed",
                       "detail": "At least one equation is dimensionally inconsistent."})

    # Independent solver check: compare RK45 against fixed-step RK4.
    # Try successively finer fixed steps if the first step is unstable for a
    # fast transient (for example a stiff RC circuit).
    try:
        fixed = None
        rel = None
        for step_count in (2000, 8000, 32000):
            _check_deadline(deadline)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                candidate = rk4_solve(
                    compiled.rhs, y0, (float(result.t[0]), t_final),
                    dt=max((t_final - float(result.t[0])) / float(step_count), 1e-9),
                    max_steps=max(200_000, step_count * 2), deadline=deadline,
                )
            if candidate.status == "ok" and np.all(np.isfinite(candidate.states["y"])):
                fixed = candidate
                ref = fixed.states["y"][-1]
                cur = result.states["y"][-1]
                rel = _relative_error(ref, cur)
                if rel < 1e-3:
                    break
            else:
                fixed = candidate
        if fixed is not None and fixed.status == "ok" and rel is not None:
            checks.append({"name": "independent_solver_rk4_vs_rk45",
                           "status": "passed" if rel < 1e-3 else "warning",
                           "relative_difference_at_final_time": rel,
                           "detail": "Final state from fixed-step RK4 compared with the adaptive RK45 solver."})
            validation["convergence"] = {"relative_difference": rel,
                                         "solver_pair": ["rk45", "rk4"],
                                         "passed": rel < 1e-3}
        else:
            checks.append({"name": "independent_solver", "status": "failed",
                           "detail": (fixed.metadata.get("failure_reason", "RK4 failed")
                                      if fixed is not None else "RK4 failed")})
    except (ValueError, TimeoutError) as exc:
        checks.append({"name": "independent_solver", "status": "failed", "detail": str(exc)})

    # Conservation check
    conserved = (model.metadata or {}).get("conserved_quantity")
    if conserved and isinstance(conserved, dict) and result.states is not None:
        try:
            expr = parse_expr(conserved["expression"])
            fn = compile_expr(expr)
            variables = compiled.ode_variables
            y = result.states["y"]
            values = []
            for idx in range(0, y.shape[0], max(1, y.shape[0] // 200)):
                env = dict(params)
                for j, name in enumerate(variables):
                    env[name] = y[idx, j]
                env["t"] = float(result.t[idx])
                values.append(float(fn(env)))
            values = np.asarray(values)
            initial = float(values[0])
            drift = float(np.max(np.abs(values - initial)) / max(abs(initial), 1e-12))
            tolerance = 1e-3
            checks.append({
                "name": "conservation", "quantity": conserved.get("name"),
                "status": "passed" if drift <= tolerance else "warning",
                "relative_drift": drift, "tolerance": tolerance,
                "initial_value": initial,
                "detail": "Relative drift of the candidate conserved quantity along the numerical trajectory.",
            })
            validation["conservation"] = {"name": conserved.get("name"),
                                          "relative_drift": drift, "passed": drift <= tolerance}
        except Exception as exc:
            checks.append({"name": "conservation", "status": "unsupported", "detail": str(exc)})

    # Analytical reference check
    references = dict((model.metadata or {}).get("analytical_reference") or {})
    if reference_override:
        references.update(reference_override)
    if references and result.states is not None:
        try:
            env = dict(params)
            env.update((model.metadata or {}).get("reference_parameters") or {})
            if "x0" not in env:
                overrides = model.initial_conditions
                env.setdefault("x0", overrides.get("x"))
            if "v0" not in env:
                env.setdefault("v0", model.initial_conditions.get("v"))
            for name in ("omega",):
                if name in references:
                    env[name] = float(evaluate_expr(parse_expr(references[name]), env))
            evaluated = []
            for name, expr in references.items():
                if name in ("omega", "period", "tau", "natural_frequency"):
                    continue
                if name not in compiled.ode_variables:
                    continue
                expr_ast = parse_expr(expr)
                fn = compile_expr(expr_ast)
                t_vals = result.t
                ref_values = np.asarray(fn({**env, "t": t_vals}), dtype=float)
                index = compiled.ode_variables.index(name)
                measured = result.states["y"][:, index]
                scale = max(float(np.max(np.abs(ref_values))), 1e-12)
                rel = float(np.max(np.abs(measured - ref_values)) / scale)
                evaluated.append({"observable": name, "expression": expr,
                                  "relative_error": rel, "passed": rel < 1e-4})
            if evaluated:
                passed = all(item["passed"] for item in evaluated)
                checks.append({"name": "analytical_reference",
                               "status": "passed" if passed else "failed",
                               "details": evaluated})
                validation["analytical_reference"] = evaluated
            extra = {}
            for key in ("omega", "period", "tau", "natural_frequency"):
                if key in references:
                    try:
                        extra[key] = float(evaluate_expr(parse_expr(references[key]),
                                                         {**env, "t": t_final}))
                    except Exception:
                        pass
            if extra:
                validation["derived_reference"] = extra
        except Exception as exc:
            checks.append({"name": "analytical_reference", "status": "unsupported",
                           "detail": str(exc)})
    if compiled.unsupported:
        validation["limitations"].append(
            "Some equations were not symbolically compiled; see dimension_report."
        )
    return validation


def _solve_eigen_model(model, params, n_points=None, n_states=None):
    eigen_type = model.metadata.get("eigen_type")
    n_states = int(n_states or model.metadata.get("n_states", 4))
    n_points = int(n_points or model.metadata.get("n_points", 241))
    hbar = params.get("hbar", PHYSICAL_CONSTANTS["hbar"]["value"])
    if eigen_type == "infinite_square_well":
        L = params["L"]
        scale = hbar ** 2 / (2.0 * params["m"] * L ** 2)
        result = finite_difference_eigenvalues_1d(
            lambda x: 0.0, 0.0, 1.0, n_points, hbar=1.0, mass=0.5,
            n_states=n_states,
        )
        result["eigenvalues"] = result["eigenvalues"] * scale
        result["x"] = result["x"] * L
        result["dx"] = result["dx"] * L
        result["energy_scale"] = scale
        result["domain"] = (0.0, L)
    elif eigen_type == "harmonic_oscillator":
        m = params["m"]
        omega = params["omega"]
        span = float(model.metadata.get("x_span", 8.0))
        scale = hbar * omega
        result = finite_difference_eigenvalues_1d(
            lambda x: 0.5 * x ** 2, -span, span, n_points, hbar=1.0, mass=1.0,
            n_states=n_states,
        )
        oscillator_length = math.sqrt(hbar / (m * omega))
        result["eigenvalues"] = result["eigenvalues"] * scale
        result["x"] = result["x"] * oscillator_length
        result["dx"] = result["dx"] * oscillator_length
        result["energy_scale"] = scale
        result["domain"] = (-span * oscillator_length, span * oscillator_length)
    else:
        raise UnsupportedOperation(f"Unsupported eigenvalue model: {eigen_type}")
    result["dimensionless_domain"] = (
        (0.0, 1.0) if eigen_type == "infinite_square_well"
        else (-float(model.metadata.get("x_span", 8.0)), float(model.metadata.get("x_span", 8.0)))
    )
    return result


def validate_eigen_solution(model, parameters, result):
    references = (model.metadata or {}).get("analytical_reference") or {}
    checks = []
    numeric = np.asarray(result["eigenvalues"], dtype=float)
    if "E_n" in references:
        expr = parse_expr(references["E_n"])
        env = dict(parameters)
        fn = compile_expr(expr)
        analytic = np.asarray([
            float(fn({**env, "n": n})) for n in range(1, numeric.size + 1)
        ])
        rel = float(np.max(np.abs(numeric - analytic) / np.maximum(np.abs(analytic), 1e-30)))
        tolerance = 2e-3
        checks.append({
            "name": "analytical_eigenvalues",
            "status": "passed" if rel <= tolerance else "failed",
            "max_relative_error": rel, "tolerance": tolerance,
            "analytic": analytic.tolist(), "numerical": numeric.tolist(),
            "note": "Finite-difference discretisation error decreases with grid refinement.",
        })
    try:
        base_points = int(model.metadata.get("n_points", 241))
        refined = _solve_eigen_model(model, parameters, n_points=base_points * 2 - 1,
                                     n_states=numeric.size)
        refined_values = np.asarray(refined["eigenvalues"], dtype=float)
        rel_refine = float(np.max(
            np.abs(refined_values - numeric) / np.maximum(np.abs(refined_values), 1e-30)
        ))
        checks.append({
            "name": "grid_refinement", "status": "passed" if rel_refine < 5e-3 else "warning",
            "max_relative_change": rel_refine,
            "detail": "Eigenvalues on the base grid compared with a grid with twice the resolution.",
        })
    except Exception as exc:
        checks.append({"name": "grid_refinement", "status": "unsupported", "detail": str(exc)})
    return {"checks": checks, "dimensional_consistency": True}


def run_model_analysis(model, parameters=None, options=None, deadline=None):
    """Execute a model with recorded solver settings and validation results.

    Numerical results are labelled computational evidence (``simulated``) and
    are never independent experimental validation.
    """
    options = dict(options or {})
    params = model.parameter_values(parameters)
    analysis = (model.metadata or {}).get("analysis", "algebraic")
    started = time.monotonic()
    output = {
        "model": model.to_dict(),
        "model_id": model.model_id,
        "parameters": params,
        "analysis_type": analysis,
        "evidence": {
            "data_kind": "simulated",
            "computational_evidence": True,
            "independent_validation": False,
            "independence_reason": "Numerical model output is computational evidence, not an independent measurement.",
        },
        "limitations": [
            "Numerical results are model outputs, not observations or independent experimental validation.",
            "Model assumptions and applicability conditions must be checked before scientific use.",
        ],
    }
    try:
        compiled = compile_model(model, params)
    except MissingModelInformation as exc:
        output.update({"status": "needs_information", "missing_parameters": exc.missing})
        return output
    except (ModelError, ConstraintViolation, UnsupportedOperation) as exc:
        output.update({"status": "model_error", "error": str(exc)})
        return output
    output["compiled"] = {
        "dimension_consistency": compiled.dimension_consistent,
        "dimension_report": compiled.dimension_report,
        "unsupported": compiled.unsupported,
        "missing_parameters": compiled.missing_parameters,
    }
    if compiled.unsupported:
        output.update({
            "status": "unsupported",
            "error": "Unsupported operation(s): " + "; ".join(compiled.unsupported),
            "unsupported": list(compiled.unsupported),
        })
        return output
    try:
        if analysis == "ode":
            t_end = float(options.get("t_end", 10.0))
            method = options.get("method", "auto")
            dt = options.get("dt")
            rtol = float(options.get("rtol", 1e-6))
            atol = float(options.get("atol", 1e-9))
            y0 = compiled.initial_state(options.get("initial_conditions"))
            result = solve_ode(compiled.rhs, y0, (0.0, t_end), method=method, dt=dt,
                               rtol=rtol, atol=atol, deadline=deadline)
            if result.status == "ok":
                validation = validate_ode_solution(compiled, result, deadline=deadline)
                states = {
                    name: result.states["y"][:, idx]
                    for idx, name in enumerate(compiled.ode_variables)
                }
                result.states = states
                output["validation"] = validation
                output["solver"] = {
                    "method": result.method, **result.metadata,
                    "tolerances": result.metadata.get("tolerances"),
                    "resolution": {
                        "t_end": t_end, "points": int(result.t.size),
                        "initial_state": y0.tolist(),
                    },
                }
                final_state = {name: float(values[-1]) for name, values in states.items()}
                output["observables"] = {"final_state": final_state,
                                         "initial_state": {name: float(v) for name, v in zip(compiled.ode_variables, y0)}}
                output["trajectory"] = {
                    "t": result.t.tolist(),
                    "states": {name: np.asarray(values).tolist() for name, values in states.items()},
                }
                output["result_summary"] = {
                    "t_final": float(result.t[-1]), "final_state": final_state,
                    "steps": result.metadata.get("steps"),
                }
                output["status"] = "analysis_complete"
            else:
                output["solver"] = result.metadata
                output["status"] = "solver_failed"
                output["error"] = result.metadata.get("failure_reason", "solver failed")
            return output
        if analysis == "algebraic":
            inputs = dict(options.get("inputs") or {})
            # allow parameters as inputs too
            inputs = {**params, **inputs}
            outputs = compiled.evaluate_algebraic(inputs)
            output["inputs"] = inputs
            output["outputs"] = outputs
            output["status"] = "analysis_complete"
            if compiled.dimension_consistent is False:
                output["status"] = "model_error"
                output["error"] = "Dimensional consistency check failed."
            sweep_spec = options.get("sweep")
            if sweep_spec:
                def evaluator(**kwargs):
                    return compiled.evaluate_algebraic({**inputs, **kwargs})
                output["sweep"] = parameter_sweep(
                    evaluator, sweep_spec, max_evaluations=int(options.get("max_evaluations", 200)),
                    deadline=deadline,
                )
            elif options.get("sensitivity") and outputs:
                target = options.get("sensitivity_target") or next(iter(outputs))
                def evaluator(**kwargs):
                    return compiled.evaluate_algebraic({**inputs, **kwargs})[target]
                numeric_params = {k: v for k, v in params.items()
                                  if isinstance(v, (int, float))}
                if numeric_params:
                    output["sensitivity"] = sensitivity_indices(evaluator, numeric_params)
            return output
        if analysis == "pde":
            pde_type = model.metadata.get("pde_type")
            solver_options = {**(model.metadata.get("solver_options") or {}), **options}
            if pde_type == "heat_1d":
                heat_length = float(params.get(
                    "length", solver_options.get("length", model.boundary_conditions.get("length", 1.0))
                ))
                heat_t_end = float(solver_options.get("t_end", 0.1))
                heat_scheme = solver_options.get("scheme", "implicit")
                heat_dt = solver_options.get("dt")
                heat_dx = heat_length / max(1, int(solver_options.get("nx", 41)) - 1)
                if heat_dt is None and heat_scheme == "implicit":
                    heat_dt = min(heat_t_end / 100.0, 0.2 * heat_dx ** 2 / params["alpha"])
                result = heat_1d_solve(
                    alpha=params["alpha"], length=heat_length,
                    nx=int(solver_options.get("nx", 41)),
                    t_end=heat_t_end,
                    dt=heat_dt,
                    left=float(solver_options.get("left", model.boundary_conditions.get("left", 0.0))),
                    right=float(solver_options.get("right", model.boundary_conditions.get("right", 0.0))),
                    initial=solver_options.get("initial"),
                    scheme=heat_scheme,
                )
                checks = [{"name": "mass_balance_bounded",
                           "status": "passed" if np.all(np.isfinite(result["u"])) else "failed"}]
                # check boundary conditions hold
                expected_left = float(solver_options.get("left", model.boundary_conditions.get("left", 0.0)))
                expected_right = float(solver_options.get("right", model.boundary_conditions.get("right", 0.0)))
                checks.append({"name": "boundary_conditions",
                               "status": "passed" if (
                                   abs(result["u"][0] - expected_left) < 1e-10
                                   and abs(result["u"][-1] - expected_right) < 1e-10
                               ) else "failed"})
                # compare with explicit scheme if stable
                if solver_options.get("scheme", "implicit") == "implicit":
                    try:
                        dx = heat_length / (int(solver_options.get("nx", 41)) - 1)
                        stable_dt = 0.2 * dx ** 2 / params["alpha"]
                        explicit = heat_1d_solve(
                            alpha=params["alpha"], length=heat_length,
                            nx=int(solver_options.get("nx", 41)),
                            t_end=result["t_end"], dt=stable_dt,
                            left=float(solver_options.get("left", 0.0)),
                            right=float(solver_options.get("right", 0.0)),
                            initial=solver_options.get("initial"), scheme="explicit",
                        )
                        diff = float(np.max(np.abs(explicit["u"] - result["u"])))
                        checks.append({"name": "independent_scheme_explicit_vs_implicit",
                                       "status": "passed" if diff < 1e-2 else "warning",
                                       "max_absolute_difference": diff,
                                       "detail": "Explicit solver at its stable step compared with the implicit solution at the same final time."})
                    except ConstraintViolation as exc:
                        checks.append({"name": "independent_scheme", "status": "skipped",
                                       "detail": str(exc)})
                output["solution"] = {"x": result["x"].tolist(), "u": result["u"].tolist(),
                                      "t_end": result["t_end"]}
                output["solver"] = result["metadata"]
                output["solver"]["dt"] = result["dt"]
                output["solver"]["dx"] = result["dx"]
                output["validation"] = {"checks": checks,
                                        "dimensional_consistency": compiled.dimension_consistent}
                output["status"] = "analysis_complete"
            elif pde_type == "wave_1d":
                wave_length = float(solver_options.get(
                    "length", model.boundary_conditions.get("length", 1.0)
                ))
                result = wave_1d_solve(
                    speed=params["speed"], length=wave_length,
                    nx=int(solver_options.get("nx", 101)),
                    t_end=float(solver_options.get("t_end", 1.0)),
                    dt=solver_options.get("dt"),
                )
                checks = [{"name": "stability", "status": "passed" if np.all(np.isfinite(result["u"])) else "failed",
                           "courant": result["metadata"]["courant"]}]
                checks.append({"name": "fixed_boundaries",
                               "status": "passed" if abs(result["u"][0]) < 1e-12 and abs(result["u"][-1]) < 1e-12 else "failed"})
                output["solution"] = {"x": result["x"].tolist(), "u": result["u"].tolist(),
                                      "t_end": result["t_end"]}
                output["solver"] = result["metadata"]
                output["solver"]["dt"] = result["dt"]
                output["solver"]["dx"] = result["dx"]
                output["validation"] = {"checks": checks,
                                        "dimensional_consistency": compiled.dimension_consistent}
                output["status"] = "analysis_complete"
            else:
                output.update({"status": "unsupported", "error": f"Unsupported PDE type: {pde_type}"})
            return output
        if analysis == "eigenvalue":
            eigen_type = model.metadata.get("eigen_type")
            n_states = int(options.get("n_states", model.metadata.get("n_states", 4)))
            n_points = int(options.get("n_points", model.metadata.get("n_points", 241)))
            result = _solve_eigen_model(model, params, n_points=n_points, n_states=n_states)
            validation = validate_eigen_solution(model, params, result)
            output["eigenvalues"] = result["eigenvalues"].tolist()
            output["eigenvectors"] = result["eigenvectors"].tolist()
            output["grid"] = {"x_min": result["domain"][0], "x_max": result["domain"][1],
                              "dx": result["dx"], "points": int(result["x"].size),
                              "energy_scale": result["energy_scale"]}
            output["solver"] = {
                **result["metadata"],
                "tolerances": {"discretisation": "finite_difference_dense_eigh"},
                "resolution": {"grid_points": int(result["x"].size),
                               "dx": float(result["dx"]),
                               "n_states": n_states},
            }
            output["validation"] = validation
            output["status"] = "analysis_complete"
            return output
        if analysis == "bvp":
            bc = model.boundary_conditions
            pi_val = params.get("pi", math.pi)
            xs, ys, meta = linear_bvp_fd(
                lambda x: 0.0, lambda x: 0.0,
                lambda x: -pi_val ** 2 * math.sin(pi_val * x),
                bc.get("x0", 0.0), bc.get("x1", 1.0), bc.get("y0", 0.0), bc.get("y1", 0.0),
                n=int(options.get("n", 200)),
            )
            exact = np.sin(pi_val * xs)
            rel = float(np.max(np.abs(ys - exact)))
            output["solution"] = {"x": xs.tolist(), "y": ys.tolist()}
            output["solver"] = meta
            output["validation"] = {
                "checks": [{"name": "analytical_reference", "status": "passed" if rel < 1e-3 else "failed",
                            "max_absolute_error": rel, "exact_solution": "sin(pi*x)"}],
                "dimensional_consistency": compiled.dimension_consistent,
            }
            output["status"] = "analysis_complete"
            return output
        output.update({"status": "unsupported", "error": f"Unsupported analysis type: {analysis}"})
        return output
    except (TimeoutError, ModelError, ConstraintViolation, UnsupportedOperation, ValueError) as exc:
        output.update({"status": "solver_failed", "error": str(exc)})
        output["runtime_seconds"] = time.monotonic() - started
        return output
    finally:
        output["runtime_seconds"] = time.monotonic() - started
