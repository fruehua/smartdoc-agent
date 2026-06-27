"""
检索召回命中率评测(重排前 vs 重排后)——用权威数据集 CMRC2018(哈工大讯飞官方)。
不依赖 datasets 库、不依赖 ragas、不调用大模型，本地读官方 JSON，快且免费。

准备数据(只需一次)：
  下载官方 dev 集 JSON，放到本项目根目录，命名为 cmrc2018_dev.json
  下载地址(开 Clash 代理后浏览器打开，右键另存为)：
    https://raw.githubusercontent.com/ymcui/cmrc2018/master/squad-style-data/cmrc2018_dev.json

方法：
  - 把数据集里的所有段落灌进向量库(段落即"正确来源 gold")；
  - 取前 N 个问题，每个问题有它对应的 gold 段落；
  - 基线：向量 top-5；重排：向量 top-20 → bge-reranker top-5；
  - 看 gold 段落有没有进 top-5(命中)，统计命中率，对比重排提升。

运行(smartdoc 环境、关代理、已 init 过)：
  python evaluation/eval_retrieval.py     # EVAL_N 控制题数(默认 50)
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from knowledge.vectorstore import VectorStore
from knowledge.loader import split_text
from knowledge.reranker import Reranker
from knowledge.hybrid_retriever import HybridRetriever

N = int(os.getenv("EVAL_N", "50"))


def find_json():
    here = os.path.dirname(__file__)
    for p in ["cmrc2018_dev.json",
              os.path.join("..", "cmrc2018_dev.json"),
              os.path.join(here, "cmrc2018_dev.json"),
              os.path.join(here, "..", "cmrc2018_dev.json")]:
        if os.path.exists(p):
            return p
    return None


def load_cmrc(path, n):
    data = json.load(open(path, encoding="utf-8"))["data"]
    contexts, ctx_index, samples = [], {}, []
    for article in data:
        for para in article["paragraphs"]:
            ctx = para["context"]
            if ctx not in ctx_index:
                ctx_index[ctx] = len(contexts); contexts.append(ctx)
            gold = f"cmrc_{ctx_index[ctx]}"
            for qa in para["qas"]:
                samples.append({"question": qa["question"], "gold_source": gold})
    return samples[:n], contexts


def main():
    path = find_json()
    if not path:
        print("未找到 cmrc2018_dev.json！请先下载官方 JSON 放到项目根目录：")
        print("  https://raw.githubusercontent.com/ymcui/cmrc2018/master/squad-style-data/cmrc2018_dev.json")
        return

    print(f"读取 {path} ...")
    samples, contexts = load_cmrc(path, N)
    print(f"测试题数 {len(samples)}，知识库段落 {len(contexts)}，建库中(嵌入较多段落，稍等)...")

    vs = VectorStore(persist_dir="./chroma_cmrc")
    for i, ctx in enumerate(contexts):
        chunks = split_text(ctx)
        if chunks:
            vs.add_documents(chunks, source_name=f"cmrc_{i}")

    reranker = Reranker()
    hybrid_retriever = HybridRetriever(vs)
    base_hits = 0
    rerank_hits = 0
    hybrid_hits = 0
    hybrid_rerank_hits = 0
    for k, s in enumerate(samples, 1):
        q, gold = s["question"], s["gold_source"]

        # 维度1: 纯向量（基线）
        if any(r["source"] == gold for r in vs.search(q, top_k=5)):
            base_hits += 1

        # 维度2: 纯向量 + 重排
        cands = vs.search(q, top_k=20)
        if any(r["source"] == gold for r in reranker.rerank(q, cands, top_k=5)):
            rerank_hits += 1

        # 维度3: 混合检索（向量 + BM25 RRF）
        if any(r["source"] == gold for r in hybrid_retriever.hybrid_search(q, top_k=5)):
            hybrid_hits += 1

        # 维度4: 混合检索 + 重排
        hybrid_cands = hybrid_retriever.hybrid_search(q, top_k=20)
        if any(r["source"] == gold for r in reranker.rerank(q, hybrid_cands, top_k=5)):
            hybrid_rerank_hits += 1

        if k % 10 == 0:
            print(f"  已测 {k}/{len(samples)} ...")

    n = len(samples) or 1
    b = base_hits / n
    r = rerank_hits / n
    h = hybrid_hits / n
    hr = hybrid_rerank_hits / n
    print("\n===== CMRC2018 检索召回命中率@5 (N=%d) =====" % n)
    print(f"① 纯向量(基线)             : {b:.1%}  ({base_hits}/{n})")
    print(f"② 纯向量 + 重排            : {r:.1%}  ({rerank_hits}/{n})")
    print(f"③ 混合检索                 : {h:.1%}  ({hybrid_hits}/{n})")
    print(f"④ 混合检索 + 重排          : {hr:.1%}  ({hybrid_rerank_hits}/{n})")
    print(f"提升(④ vs ①)              : {hr - b:+.1%}")
    print(f"提升(③ vs ①)              : {h - b:+.1%}")


if __name__ == "__main__":
    main()
