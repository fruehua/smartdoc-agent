"""工具函数：安全计算器（供 Agent 的工具调用分支使用）。"""
# 计算器
import ast
import operator

# 只允许这些安全的数学运算，杜绝任意代码执行
_ALLOWED_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}

def _safe_eval(node):
    """递归地对 AST 求值，只放行白名单里的运算"""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("不支持的表达式")

def calculater(expression: str):
    """
    安全计算数学表达式，如 "2 * 1024"、"2 ** 10"。
    用 ast 解析而不是 eval()，避免执行任意 Python 代码。
    """
    try:
        tree = ast.parse(expression, mode="eval")
        return _safe_eval(tree.body)
    except Exception as e:
        return f"计算错误：{str(e)}"


