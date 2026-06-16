"""
重排（Rerank）模块。

向量检索是"双塔"模型：query 和文档各自独立编码再算相似度，快但偏粗。
重排用的是 cross-encoder：把 (query, 文档) 拼在一起送进模型精算相关度，
慢但准。两者配合：向量检索保召回，重排保精确。
"""
from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, model_name="BAAI/bge-reranker-base"):
        self.model_name = model_name
        self._model = None  # 懒加载：第一次用到时才加载，避免不用重排时也占资源

    def _load(self):
        if self._model is None:
            print(f"加载重排模型 {self.model_name} ...")
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query, docs, top_k=5):
        """
        对候选片段重排，返回相关度最高的 top_k。
        docs: [{'content':..., 'source':..., 'score':...}, ...]
        """
        if not docs:
            return []
        model = self._load()
        # 把 query 和每个候选片段配对，让模型逐对打分
        pairs = [(query, d["content"]) for d in docs]
        scores = model.predict(pairs)
        for d, s in zip(docs, scores):
            d["rerank_score"] = float(s)
        # 按重排分数从高到低排序，取前 top_k
        ranked = sorted(docs, key=lambda d: d["rerank_score"], reverse=True)
        return ranked[:top_k]
