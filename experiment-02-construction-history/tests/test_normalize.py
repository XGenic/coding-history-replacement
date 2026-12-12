import ast

import pytest

from exp02.normalize import normalize


def test_comments_docstrings_and_formatting_are_canonical():
    raw = '''# leading comment
"""module documentation"""
class Solution :
    """class documentation"""
    def solve( self , x ) :
        """method documentation"""
        # implementation comment
        return x+1 # trailing comment
'''
    assert normalize(raw) == "class Solution:\n\n    def solve(self, x):\n        return x + 1"


@pytest.mark.parametrize("source", [
    '"module only"',
    'class Empty:\n    "class only"',
    'def empty():\n    "function only"',
    'async def empty():\n    "async only"',
    '"first"\n"second"\nclass Empty:\n    "first"\n    "second"',
    "# comments only\n",
])
def test_empty_bodies_remain_parseable_and_idempotent(source):
    result = normalize(source)
    ast.parse(result)
    assert normalize(result) == result
    assert "pass" in result


@pytest.mark.parametrize(("source", "expression", "expected"), [
    ('"module doc"\ndef f(x):\n    "function doc"\n    return [i * i for i in range(x)]', "f(4)", [0, 1, 4, 9]),
    ('class C:\n    "class doc"\n    def f(self, x):\n        "method doc"\n        return x if x > 0 else -x', "C().f(-7)", 7),
    ('def f():\n    x = "kept string"\n    "not leading"\n    return x', "f()", "kept string"),
])
def test_normalization_preserves_executable_behavior(source, expression, expected):
    # Only trusted snippets from this test module execute in the test process.
    before, after = {}, {}
    exec(source, before)
    code = normalize(source)
    exec(code, after)
    assert eval(expression, before) == eval(expression, after) == expected
    assert normalize(code) == code


def test_nonleading_strings_are_not_docstrings():
    assert "'not leading'" in normalize('x = 1\n"not leading"')


@pytest.mark.parametrize("source", ["def broken(:", "class C:\n", "return )"])
def test_invalid_code_raises_syntax_error(source):
    with pytest.raises(SyntaxError):
        normalize(source)
