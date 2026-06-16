from knowledge.vectorstore import VectorStore

# 全局变量，存储向量数据库实例
_vectorstore = None

# 获取向量数据库实例的函数
def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = VectorStore()
    return _vectorstore

def knowledge_search(query:str) -> str:
    """根据查询语句,返回最相关的文本块"""
    vs = get_vectorstore()
    results = vs.search(query, top_k=5)
    context = ""
    if not results:
        return context
    for i, doc in enumerate(results):
        # 修正：score 是相似度距离，来源应取 source 字段
        context += f"\n[资料{i+1}]（来源：{doc['source']}，距离：{doc['score']:.4f}）\n{doc['content']}\n"
    return context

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


