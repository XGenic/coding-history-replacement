"""One canonical, comment- and docstring-free representation for every listing."""

import ast


class _DropDocstrings(ast.NodeTransformer):
    def _body(self, node):
        self.generic_visit(node)
        while (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            del node.body[0]
        if not node.body:
            node.body.append(ast.Pass())
        return node

    visit_Module = _body
    visit_ClassDef = _body
    visit_FunctionDef = _body
    visit_AsyncFunctionDef = _body


def normalize(code: str) -> str:
    """Parse, remove leading docstrings, and unparse; invalid Python raises SyntaxError.

    Empty docstring-only bodies get ``pass`` so the result remains valid Python.
    String expressions after a non-string statement remain untouched.
    """
    tree = _DropDocstrings().visit(ast.parse(code))
    return ast.unparse(ast.fix_missing_locations(tree))
