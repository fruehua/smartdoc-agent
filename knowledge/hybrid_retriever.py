"""
混合检索（Hybrid Search）模块。

向量检索是"双塔"语义匹配，对同义词、近义表达好，但对专有名词、精确字面匹配弱；
BM25 稀疏检索基于词频统计，对精确关键词匹配好，但语义泛化能力弱。
两者互补，用 RRF（Reciprocal Rank Fusion）融合排序。

使用方式：
    hybrid_retriever = HybridRetriever(vector_store)
    results = hybrid_retriever.hybrid_search(query, top_k=5)
"""
import jieba
from rank_bm25 import BM25Okapi
from knowledge.vectorstore import VectorStore


class HybridRetriever:
    """向量 + BM25 混合检索器，内部用 RRF 融合"""

    def __init__(self, vector_store: VectorStore, rrf_k: int = 60):
        """
        Args:
            vector_store: VectorStore 实例（通过它获取语料和做向量检索）
            rrf_k: RRF 融合参数，score = Σ 1/(k + rank)，默认 60
        """
        self.vector_store = vector_store
        self.rrf_k = rrf_k
        self._bm25 = None              # BM25Okapi 实例，懒加载
        self._bm25_docs: list[dict] = []   # [{"content":..., "source":...}, ...]
        self._doc_count = -1            # 上次构建时的文档数，用于检测变化
        # 预加载 jieba 词典（第一次 cut 会有加载耗时，提前加载避免首次检索卡顿）
        jieba.initialize()

    def _ensure_bm25_index(self):
        """
        确保 BM25 索引已构建。
        检测到 ChromaDB 中文档数变化时自动重建（增量添加文档后可无缝更新）。
        """
        count = self.vector_store.collection.count()
        if self._bm25 is not None and count == self._doc_count:
            return  # 索引已是最新

        # 从 ChromaDB 拉取全部切片文本和元数据
        all_data = self.vector_store.collection.get(
            include=["documents", "metadatas"]
        )
        if not all_data or not all_data.get("documents"):
            self._bm25 = None
            self._bm25_docs = []
            self._doc_count = 0
            return

        docs = all_data["documents"]
        metas = all_data["metadatas"]

        # jieba 中文分词后构建 BM25 索引
        tokenized_corpus = [list(jieba.cut(d)) for d in docs]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._bm25_docs = [
            {"content": d, "source": m["source"]}
            for d, m in zip(docs, metas)
        ]
        self._doc_count = count

    def hybrid_search(
        self, query: str, top_k: int = 5, vector_top_k: int = 20
    ) -> list[dict]:
        """
        混合检索主方法：向量检索 + BM25 → RRF 融合 → 取 top_k。

        Args:
            query: 用户查询
            top_k: 最终返回的结果数
            vector_top_k: 向量检索和 BM25 各自先取多少候选参与融合

        Returns:
            [{"content":..., "source":..., "score": RRF融合分}, ...]
            score 是 RRF 融合分（越大越相关），与 VectorStore.search 的
            余弦距离（越小越相关）含义不同，但 rag_context 只用到 content/source。
        """
        self._ensure_bm25_index()

        # ---- 向量检索 ----
        vec_results = self.vector_store.search(
            query, top_k=vector_top_k, max_distance=1.0
        )

        # ---- BM25 检索 ----
        bm25_results = []
        if self._bm25 is not None and self._bm25_docs:
            token_q = list(jieba.cut(query))
            scores = self._bm25.get_scores(token_q)
            # 过滤掉零分词，按 BM25 分数降序取前 vector_top_k
            scored = [
                (idx, float(scores[idx]))
                for idx in range(len(scores))
                if scores[idx] > 0
            ]
            scored.sort(key=lambda x: x[1], reverse=True)
            bm25_results = [
                {
                    "content": self._bm25_docs[idx]["content"],
                    "source": self._bm25_docs[idx]["source"],
                    "bm25_score": s,
                }
                for idx, s in scored[:vector_top_k]
            ]

        # ---- RRF 融合 ----
        # 如果只有一种结果有数据，直接返回那种结果的前 top_k
        if not vec_results and not bm25_results:
            return []
        if not bm25_results:
            return vec_results[:top_k]
        if not vec_results:
            return [
                {"content": r["content"], "source": r["source"], "score": 0}
                for r in bm25_results[:top_k]
            ]

        # 两边都有结果 → RRF 融合
        rrf_scores: dict[str, float] = {}
        for rank, r in enumerate(vec_results):
            rrf_scores[r["content"]] = (
                rrf_scores.get(r["content"], 0) + 1.0 / (self.rrf_k + rank + 1)
            )
        for rank, r in enumerate(bm25_results):
            rrf_scores[r["content"]] = (
                rrf_scores.get(r["content"], 0) + 1.0 / (self.rrf_k + rank + 1)
            )

        # 按 RRF 分降序取 top_k
        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        content_to_item = {r["content"]: r for r in vec_results}
        for r in bm25_results:
            content_to_item[r["content"]] = r

        return [
            {
                "content": content,
                "source": content_to_item[content]["source"],
                "score": round(score, 6),
            }
            for content, score in ranked
        ]

    def rebuild_index(self):
        """强制重建 BM25 索引（批量灌库后手动调用）。"""
        self._bm25 = None
        self._doc_count = -1
        self._ensure_bm25_index()
