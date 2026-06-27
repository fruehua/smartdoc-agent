"""
检索消融评测（Ablation Study）—— 用 CMRC2018 权威数据集，分别量化
①重排(rerank) ②混合检索(hybrid) ③查询改写(query rewrite) 三项技术对检索质量的独立贡献。

运行：
  python evaluation/eval_ablation.py                    # 默认 50 题
  EVAL_N=200 python evaluation/eval_ablation.py        # 更多题，更可靠

依赖：cmrc2018_dev.json 在项目根目录（已提供）。
C3 / C4 配置需调 DeepSeek API（查询改写），注意网络连通和额度。
"""
import sys, os, json, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from knowledge.vectorstore import VectorStore
from knowledge.loader import split_text
from agent.workflow import AgentWorkflow

N = int(os.getenv("EVAL_N", "50"))

# 消融配置：(标签, hybrid, rerank, rewrite)
ABLATION_CONFIGS = [
    ("C0 基线(纯向量)",      False, False, False),
    ("C1 +混合检索",         True,  False, False),
    ("C2 +重排",            False, True,  False),
    ("C3 +查询改写",         False, False, True),
    ("C4 全开",              True,  True,  True),
]


def find_json():
    """在项目根目录附近找 cmrc2018_dev.json"""
    here = os.path.dirname(__file__)
    for p in [
        "cmrc2018_dev.json",
        os.path.join("..", "cmrc2018_dev.json"),
        os.path.join(here, "cmrc2018_dev.json"),
        os.path.join(here, "..", "cmrc2018_dev.json"),
    ]:
        if os.path.exists(p):
            return p
    return None


def load_cmrc(path, n):
    """
    读取 CMRC2018 验证集（SQuAD 格式），提取 test cases 和去重段落。

    Returns:
        samples:  [{"question": str, "gold_source": str}, ...]  最多 n 条
        contexts: [str, ...]  去重后的段落列表
    """
    data = json.load(open(path, encoding="utf-8"))["data"]
    contexts, ctx_index, samples = [], {}, []
    for article in data:
        for para in article["paragraphs"]:
            ctx = para["context"]
            if ctx not in ctx_index:
                ctx_index[ctx] = len(contexts)
                contexts.append(ctx)
            gold = f"cmrc_{ctx_index[ctx]}"
            for qa in para["qas"]:
                samples.append({"question": qa["question"], "gold_source": gold})
    return samples[:n], contexts


def build_kb(contexts, persist_dir="./chroma_cmrc"):
    """
    灌入段落构建独立的知识库（与正常的 chroma_db 隔离）。

    段落被句子感知切片后入库，每个切片 source 为 f"cmrc_{索引}"，
    与 gold_source 的格式一致，后续可直接用 source 字符串匹配。
    """
    # 重建：删掉旧库重来，保证评测可重复
    if os.path.exists(persist_dir):
        import shutil
        shutil.rmtree(persist_dir)

    vs = VectorStore(persist_dir=persist_dir)
    for i, ctx in enumerate(contexts):
        chunks = split_text(ctx)
        if chunks:
            vs.add_documents(chunks, source_name=f"cmrc_{i}")
    return vs


def compute_metrics(results, gold_source):
    """
    计算单条结果的指标。

    Args:
        results: retrieve() 返回的有序列表，含 "source" 字段
        gold_source: 正确来源名，如 "cmrc_42"

    Returns:
        (hit@5, MRR@5)
        hit@5: 1.0 如果 gold 在 top-5，否则 0.0
        MRR@5: 如果命中在 rank r，返回 1/r，否则 0.0
    """
    for rank, doc in enumerate(results, start=1):
        if doc["source"] == gold_source:
            return 1.0, 1.0 / rank
    return 0.0, 0.0


def save_csv(results, path="evaluation/ablation_results.csv"):
    """保存消融结果到 CSV（UTF-8 BOM 编码，Excel 可直接打开）。"""
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["配置", "命中数@5", "Hit@5", "MRR@5", "ΔHit@5", "ΔMRR@5"])
        for r in results:
            writer.writerow([
                r["label"],
                r["hits"],
                f'{r["hit_rate"]:.4f}',
                f'{r["mrr"]:.4f}',
                r["delta_hit"],
                r["delta_mrr"],
            ])
    print(f"\n已保存: {path}")


def main():
    # ---- 1. 加载数据集 ----
    path = find_json()
    if not path:
        print("未找到 cmrc2018_dev.json！")
        print("请从 https://raw.githubusercontent.com/ymcui/cmrc2018/master/squad-style-data/cmrc2018_dev.json")
        print("下载后放到项目根目录，重命名为 cmrc2018_dev.json")
        return

    print(f"读取 {path} ...")
    samples, contexts = load_cmrc(path, N)
    print(f"测试题数: {len(samples)}，知识库段落: {len(contexts)}")

    # ---- 2. 建知识库 ----
    print("构建评测知识库(嵌入段落，首次较慢)...")
    vs = build_kb(contexts)

    # ---- 3. 创建 Agent（共享同一个 VectorStore 和 HybridRetriever） ----
    agent = AgentWorkflow(vector_store=vs)

    # ---- 4. 逐配置跑评测 ----
    all_results = []
    baseline_hit = None
    baseline_mrr = None

    for label, use_hybrid, use_rerank, use_query_rewrite in ABLATION_CONFIGS:
        print(f"\n{'='*60}")
        print(f"运行 {label} ...")
        print(f"  hybrid={use_hybrid}, rerank={use_rerank}, rewrite={use_query_rewrite}")

        total_hits = 0
        total_mrr = 0.0

        for k, s in enumerate(samples, 1):
            q, gold = s["question"], s["gold_source"]

            results = agent.retrieve(
                q,
                top_k=5,
                use_hybrid=use_hybrid,
                use_rerank=use_rerank,
                use_query_rewrite=use_query_rewrite,
            )

            hit, mrr = compute_metrics(results, gold)
            total_hits += hit
            total_mrr += mrr

            if k % 10 == 0:
                print(f"  已测 {k}/{len(samples)} ...")

        n = len(samples)
        hit_rate = total_hits / n
        avg_mrr = total_mrr / n

        if baseline_hit is None:
            baseline_hit = hit_rate
            baseline_mrr = avg_mrr
            delta_hit = "—"
            delta_mrr = "—"
        else:
            delta_hit = f"+{(hit_rate - baseline_hit) * 100:.2f}pp"
            delta_mrr = f"+{avg_mrr - baseline_mrr:.4f}"

        all_results.append({
            "label": label,
            "hits": total_hits,
            "hit_rate": hit_rate,
            "mrr": avg_mrr,
            "delta_hit": delta_hit,
            "delta_mrr": delta_mrr,
        })

    # ---- 5. 输出汇总表 ----
    print(f"\n{'='*60}")
    print(f"===== 检索消融评测结果 (N={len(samples)}) =====")
    print(f"{'配置':<20} {'Hit@5':<10} {'MRR@5':<10} {'ΔHit@5':<12} {'ΔMRR@5':<10}")
    print(f"{'─'*62}")
    for r in all_results:
        print(f"{r['label']:<20} {r['hit_rate']:<8.2%}  {r['mrr']:<8.4f}  {str(r['delta_hit']):<12} {str(r['delta_mrr']):<10}")

    save_csv(all_results)


if __name__ == "__main__":
    main()
