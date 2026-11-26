"""Safe, vectorised expression language.

Expressions are parsed with :mod:`ast`, checked against a whitelist and compiled ONCE into a tree of Python
closures over numpy arrays. Raw strings are never passed to ``eval``.

A compiled expression is called with an *environment*: a mapping from name to a Python scalar or a numpy array.
Categorical nodes are stored as integer codes; ``attention == 'drifting'`` compiles to an integer comparison
against the code of ``'drifting'``.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

Env = Mapping[str, object]
Fn = Callable[[Env], object]


class ExprError(ValueError):
    """An expression could not be compiled. ``path`` is filled in by the caller (YAML location)."""

    def __init__(self, message: str, path: str = ""):
        super().__init__(message)
        self.message = message
        self.path = path

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.path}: {self.message}" if self.path else self.message


def _num(x):
    """Booleans act as 0/1 in arithmetic."""
    if isinstance(x, np.ndarray):
        return x.astype(np.float32) if x.dtype == np.bool_ else x
    if isinstance(x, (bool, np.bool_)):
        return float(x)
    return x


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-_num(x)))


# name -> (callable, min args, max args or None)
FUNCTIONS: dict[str, tuple[Callable, int, int | None]] = {
    "where": (lambda c, a, b: np.where(c, _num(a), _num(b)), 3, 3),
    "clip": (lambda x, lo, hi: np.clip(_num(x), lo, hi), 3, 3),
    "exp": (lambda x: np.exp(_num(x)), 1, 1),
    "log": (lambda x: np.log(_num(x)), 1, 1),
    "log1p": (lambda x: np.log1p(_num(x)), 1, 1),
    "sqrt": (lambda x: np.sqrt(_num(x)), 1, 1),
    "abs": (lambda x: np.abs(_num(x)), 1, 1),
    "minimum": (lambda a, b: np.minimum(_num(a), _num(b)), 2, 2),
    "maximum": (lambda a, b: np.maximum(_num(a), _num(b)), 2, 2),
    "sigmoid": (_sigmoid, 1, 1),
}
SPECIAL_FUNCTIONS = {"isin"}  # needs a categorical node and state names; compiled specially

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_CMPOPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


@dataclass
class Expr:
    """A compiled expression."""

    source: str
    names: frozenset[str]
    _fn: Fn = field(repr=False)
    constant: float | None = None  # set when the expression is a plain number

    def __call__(self, env: Env):
        with np.errstate(all="ignore"):
            return self._fn(env)

    @property
    def is_constant(self) -> bool:
        return self.constant is not None


def referenced_names(source: str | float | int) -> frozenset[str]:
    """Names used in an expression, without compiling it fully (used for dependency extraction)."""
    if isinstance(source, (int, float)):
        return frozenset()
    tree = _parse(str(source))
    funcs = {n.func for n in ast.walk(tree) if isinstance(n, ast.Call)}
    return frozenset(n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n not in funcs)


def _parse(source: str) -> ast.Expression:
    try:
        return ast.parse(source.strip(), mode="eval")
    except SyntaxError as e:
        raise ExprError(f"syntax error in expression {source!r}: {e.msg}") from None


def compile_expr(
    source: str | float | int,
    known: set[str] | frozenset[str] | None = None,
    categories: Mapping[str, list[str]] | None = None,
) -> Expr:
    """Compile ``source`` into an :class:`Expr`.

    Parameters
    ----------
    known:
        Names that may be referenced. ``None`` disables the check (used in tests).
    categories:
        Categorical node name -> ordered state names. Used to turn ``node == 'state'`` into a code comparison.
    """
    if isinstance(source, bool):
        source = float(source)
    if isinstance(source, (int, float)):
        val = float(source)
        return Expr(str(source), frozenset(), lambda env: val, constant=val)
    if not isinstance(source, str):
        raise ExprError(f"expected a number or an expression string, got {type(source).__name__}")
    categories = categories or {}
    tree = _parse(source)
    names: set[str] = set()
    c = _Compiler(known, categories, names, source)
    fn = c.compile(tree.body)
    const = None
    if isinstance(tree.body, ast.Constant) and isinstance(tree.body.value, (int, float)):
        const = float(tree.body.value)
    elif (
        isinstance(tree.body, ast.UnaryOp)
        and isinstance(tree.body.op, ast.USub)
        and isinstance(tree.body.operand, ast.Constant)
        and isinstance(tree.body.operand.value, (int, float))
    ):
        const = -float(tree.body.operand.value)
    return Expr(source, frozenset(names), fn, constant=const)


class _Compiler:
    def __init__(self, known, categories, names, source):
        self.known = known
        self.categories = categories
        self.names = names
        self.source = source

    def err(self, msg: str) -> ExprError:
        return ExprError(f"{msg} (in {self.source.strip()!r})")

    # ---- entry -------------------------------------------------------------------------------------------
    def compile(self, node: ast.AST) -> Fn:
        meth = getattr(self, f"c_{type(node).__name__}", None)
        if meth is None:
            raise self.err(f"syntax not allowed: {type(node).__name__}")
        return meth(node)

    # ---- leaves ------------------------------------------------------------------------------------------
    def c_Constant(self, node: ast.Constant) -> Fn:
        v = node.value
        if isinstance(v, bool):
            fv = float(v)
            return lambda env: fv
        if isinstance(v, (int, float)):
            fv = float(v)
            return lambda env: fv
        if isinstance(v, str):
            raise self.err(
                f"string {v!r} is only allowed in a comparison with a categorical node, e.g. node == {v!r}"
            )
        raise self.err(f"constant of type {type(v).__name__} not allowed")

    def c_Name(self, node: ast.Name) -> Fn:
        name = node.id
        if name in FUNCTIONS or name in SPECIAL_FUNCTIONS:
            raise self.err(f"function {name!r} must be called, e.g. {name}(...)")
        if self.known is not None and name not in self.known:
            raise self.err(f"unknown name {name!r}")
        self.names.add(name)
        return lambda env: env[name]

    # ---- operators ---------------------------------------------------------------------------------------
    def c_BinOp(self, node: ast.BinOp) -> Fn:
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise self.err(f"operator {type(node.op).__name__} not allowed")
        a, b = self.compile(node.left), self.compile(node.right)
        return lambda env: op(_num(a(env)), _num(b(env)))

    def c_UnaryOp(self, node: ast.UnaryOp) -> Fn:
        a = self.compile(node.operand)
        if isinstance(node.op, ast.USub):
            return lambda env: -_num(a(env))
        if isinstance(node.op, ast.UAdd):
            return lambda env: _num(a(env))
        if isinstance(node.op, ast.Not):
            return lambda env: np.logical_not(a(env))
        raise self.err(f"operator {type(node.op).__name__} not allowed")

    def c_BoolOp(self, node: ast.BoolOp) -> Fn:
        parts = [self.compile(v) for v in node.values]
        f = np.logical_and if isinstance(node.op, ast.And) else np.logical_or

        def run(env):
            out = parts[0](env)
            for p in parts[1:]:
                out = f(out, p(env))
            return out

        return run

    def _cmp_operand(self, node: ast.AST, other: ast.AST) -> Fn:
        """Compile one side of a comparison; a string literal is turned into the state code of ``other``."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if not (isinstance(other, ast.Name) and other.id in self.categories):
                raise self.err(
                    f"string {node.value!r} can only be compared with a categorical node "
                    f"(markov node or random node with a 'choice' distribution)"
                )
            states = self.categories[other.id]
            if node.value not in states:
                raise self.err(
                    f"unknown state {node.value!r} for node {other.id!r} (valid: {', '.join(states)})"
                )
            code = states.index(node.value)
            return lambda env: code
        return self.compile(node)

    def c_Compare(self, node: ast.Compare) -> Fn:
        operands = [node.left, *node.comparators]
        fns = []
        for i, opnd in enumerate(operands):
            neighbour = operands[i + 1] if i + 1 < len(operands) else operands[i - 1]
            if isinstance(opnd, ast.Constant) and isinstance(opnd.value, str):
                # a string's neighbour is the categorical node it is compared with
                left = operands[i - 1] if i > 0 else None
                right = operands[i + 1] if i + 1 < len(operands) else None
                neighbour = left if isinstance(left, ast.Name) else right
            fns.append(self._cmp_operand(opnd, neighbour))
        ops = []
        for o in node.ops:
            f = _CMPOPS.get(type(o))
            if f is None:
                raise self.err(f"comparison {type(o).__name__} not allowed")
            ops.append(f)

        def run(env):
            vals = [f(env) for f in fns]
            out = ops[0](vals[0], vals[1])
            for k in range(1, len(ops)):
                out = np.logical_and(out, ops[k](vals[k], vals[k + 1]))
            return out

        return run

    # ---- calls -------------------------------------------------------------------------------------------
    def c_Call(self, node: ast.Call) -> Fn:
        if not isinstance(node.func, ast.Name):
            raise self.err("only plain function calls are allowed, e.g. exp(x)")
        fname = node.func.id
        if node.keywords:
            raise self.err(f"keyword arguments are not allowed in {fname}(...)")
        if any(isinstance(a, ast.Starred) for a in node.args):
            raise self.err("*args are not allowed")
        if fname == "isin":
            return self._isin(node)
        if fname not in FUNCTIONS:
            allowed = ", ".join(sorted([*FUNCTIONS, *SPECIAL_FUNCTIONS]))
            raise self.err(f"unknown function {fname!r} (allowed: {allowed})")
        fn, lo, hi = FUNCTIONS[fname]
        n = len(node.args)
        if n < lo or (hi is not None and n > hi):
            raise self.err(f"{fname}() takes {lo} argument(s), got {n}")
        args = [self.compile(a) for a in node.args]
        if len(args) == 1:
            a0 = args[0]
            return lambda env: fn(a0(env))
        return lambda env: fn(*[a(env) for a in args])

    def _isin(self, node: ast.Call) -> Fn:
        if len(node.args) < 2:
            raise self.err("isin() needs a categorical node and at least one state name")
        first = node.args[0]
        if not (isinstance(first, ast.Name) and first.id in self.categories):
            raise self.err("isin(): first argument must be a categorical node")
        states = self.categories[first.id]
        codes = []
        for a in node.args[1:]:
            if not (isinstance(a, ast.Constant) and isinstance(a.value, str)):
                raise self.err("isin(): state names must be string literals")
            if a.value not in states:
                raise self.err(f"unknown state {a.value!r} for node {first.id!r} (valid: {', '.join(states)})")
            codes.append(states.index(a.value))
        get = self.c_Name(first)
        codes_arr = np.array(codes)
        return lambda env: np.isin(get(env), codes_arr)
