"""
SmartDoc Agent 统一评测脚本，分两段：

  Part 1 检索消融实验（Retrieval Ablation）
    用 LongBench 中文段落检索子集(passage_retrieval_zh)，对比 5 种配置(C0-C4)，
    分别量化 ①混合检索 ②重排 ③查询改写 三项技术对检索质量的独立贡献。
    任务形式：每条样本给一段摘要(query) + 一篇含 30 个编号段落的长文，标注
    摘要改写自哪个段落(如"段落27")。把所有样本的段落汇入同一个库（按
    s{样本}_p{段落号} 命名以隔离），用摘要检索，看正确段落能否进 top-5。
    指标：Hit@5 / MRR@5（命中判定 = 精确段落号匹配，不依赖 LLM 打分，
          客观可复现）。
    相比 CMRC2018，目标段落要在本文 30 个段落 + 跨样本上千个段落的干扰中
    被精准定位，更贴近真实 RAG 场景、评分不再虚高。

  Part 2 答案质量评测（Ragas）
    用 LongBench 中文问答子集(multifieldqa_zh, 真实问答+参考答案)全量评测：
    把文档切片建库 → Agent 逐题作答 → Ragas 标准四指标判分，并做"基线(全关)
    vs 全开管线"A/B 对比，呼应 Part 1 的 C0/C4，回答"整套优化方案对最终答案
    质量的整体提升有多大"。样本数同样受 EVAL_N 控制（默认 50，全量 200）。
    指标：faithfulness（忠实度）/ answer_relevancy（答案相关性）/
          context_precision（上下文精确率）/ context_recall（上下文召回率）
    裁判模型用 DeepSeek，向量用 bge（不依赖 OpenAI）。

运行：
  python evaluation/eval.py                  # 两段都跑
  python evaluation/eval.py --retrieval-only  # 只跑检索消融
  python evaluation/eval.py --ragas-only      # 只跑 Ragas 答案质量
  EVAL_N=200 python evaluation/eval.py        # 检索消融用更多题，更可靠

依赖：longbench_passage_retrieval_zh.jsonl 在项目根目录（已提供，取自 THUDM/LongBench）。
Part 2 / C3,C4 配置需调 DeepSeek API（查询改写、生成答案），注意网络连通和额度。
"""
import sys, os, re, json, csv, argparse
from contextlib import redirect_stdout

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from knowledge.vectorstore import VectorStore
from agent.workflow import AgentWorkflow
from config import DEEPSEEK_API_KEY, DEEPSEEK_MODEL, DEEPSEEK_BASE_URL

N = int(os.getenv("EVAL_N", "50"))

# 消融配置：(标签, hybrid, rerank, rewrite)
ABLATION_CONFIGS = [
    ("C0 基线(纯向量)", False, False, False),
    ("C1 +混合检索", True, False, False),
    ("C2 +重排", False, True, False),
    ("C3 +查询改写", False, False, True),
    ("C4 全开", True, True, True),
]

# Ragas 答案质量评测的数据集（LongBench multifieldqa_zh：真实问答 + 参考答案）
RAGAS_DATASET_FILE = "longbench_multifieldqa_zh.jsonl"


# ============================================================
# Part 1: 检索消融实验
# ============================================================

def find_longbench_jsonl():
    """在项目根目录附近找 longbench_passage_retrieval_zh.jsonl"""
    here = os.path.dirname(__file__)
    fname = "longbench_passage_retrieval_zh.jsonl"
    for p in [
        fname,
        os.path.join("..", fname),
        os.path.join(here, fname),
        os.path.join(here, "..", fname),
    ]:
        if os.path.exists(p):
            return p
    return None


def parse_paragraphs(context):
    """
    把 passage_retrieval 的长文按"段落N："标记切成 {段落号: 正文} 字典。
    例："段落1：xxx 段落2：yyy" → {"1": "xxx", "2": "yyy"}。
    """
    parts = re.split(r"段落(\d+)\s*[：:]\s*", context)
    paras = {}
    # parts = [前言, '1', 正文1, '2', 正文2, ...]，奇数位是段落号、偶数位是正文
    for i in range(1, len(parts) - 1, 2):
        num, text = parts[i], parts[i + 1].strip()
        if text:
            paras[num] = text
    return paras


def load_longbench(path, n):
    """
    读取 LongBench 段落检索子集(passage_retrieval_zh, jsonl)的前 n 条样本。

    每条原始记录含 input(摘要查询) / context(含 30 个"段落N"的长文) /
    answers(标准段落，如 ["段落27"])。

    Returns:
        samples:  [{"query": str, "gold_source": str}, ...]
                  gold_source 形如 "s3_p27"（第3条样本的段落27）
        units:    [(source_name, text), ...]  所有样本的全部段落，待灌库
                  source_name 形如 "s3_p27"，与 gold_source 对应
    """
    samples, units = [], []
    with open(path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= n:
                break
            ex = json.loads(line)
            paras = parse_paragraphs(ex["context"])
            gold_num = re.search(r"\d+", ex["answers"][0]).group()
            for num, text in paras.items():
                units.append((f"s{idx}_p{num}", text))
            samples.append({
                "query": ex["input"],
                "gold_source": f"s{idx}_p{gold_num}",
            })
    return samples, units


def build_longbench_kb(units, persist_dir="./chroma_longbench"):
    """
    把所有样本的段落灌入独立知识库（与正常的 chroma_db 隔离）。

    每个段落作为一个独立检索单元入库，source 为 f"s{样本}_p{段落号}"，
    与样本的 gold_source 对应。所有段落汇入同一个库，形成跨样本干扰，
    使检索更接近真实大规模语料场景。
    """
    # 重建：删掉旧库重来，保证评测可重复
    if os.path.exists(persist_dir):
        import shutil
        shutil.rmtree(persist_dir)

    vs = VectorStore(persist_dir=persist_dir)
    # 每个段落 source 各异，需逐条入库；用 redirect_stdout 静音逐条入库日志
    with open(os.devnull, "w") as devnull, redirect_stdout(devnull):
        for source, text in units:
            vs.add_documents([text], source_name=source)
    return vs


def compute_retrieval_metrics(results, gold_source):
    """
    计算单条结果的指标（精确段落号匹配）。

    Args:
        results: retrieve() 返回的有序列表，含 "source" 字段
        gold_source: 正确段落来源名，如 "s3_p27"

    Returns:
        (hit@5, MRR@5)
        hit@5: 1.0 如果 gold 段落在 top-5，否则 0.0
        MRR@5: 如果命中在 rank r，返回 1/r，否则 0.0
    """
    for rank, doc in enumerate(results, start=1):
        if doc["source"] == gold_source:
            return 1.0, 1.0 / rank
    return 0.0, 0.0


def save_ablation_csv(results, path="evaluation/ablation_results.csv"):
    """保存消融结果到 CSV（UTF-8 BOM 编码，Excel 可直接打开）。"""
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["配置", "命中数@5", "Hit@5", "MRR@5", "ΔHit@5", "ΔMRR@5"])
        for r in results:
            writer.writerow([
                r["label"], r["hits"],
                f'{r["hit_rate"]:.4f}', f'{r["mrr"]:.4f}',
                r["delta_hit"], r["delta_mrr"],
            ])
    print(f"\n已保存: {path}")


def run_retrieval_ablation():
    """跑 C0-C4 检索消融实验，打印汇总表并保存 CSV。"""
    path = find_longbench_jsonl()
    if not path:
        print("未找到 longbench_passage_retrieval_zh.jsonl！")
        print("请从 https://huggingface.co/datasets/THUDM/LongBench 下载 data.zip，")
        print("解压取出 data/passage_retrieval_zh.jsonl，放到项目根目录并重命名为")
        print("longbench_passage_retrieval_zh.jsonl")
        return

    print(f"读取 {path} ...")
    samples, units = load_longbench(path, N)
    print(f"测试样本数: {len(samples)}，待检索段落总数: {len(units)}")

    print("构建评测知识库(段落嵌入，首次较慢)...")
    vs = build_longbench_kb(units)

    agent = AgentWorkflow(vector_store=vs)

    all_results = []
    baseline_hit = baseline_mrr = None

    for label, use_hybrid, use_rerank, use_query_rewrite in ABLATION_CONFIGS:
        print(f"\n{'=' * 60}")
        print(f"运行 {label} ...")
        print(f"  hybrid={use_hybrid}, rerank={use_rerank}, rewrite={use_query_rewrite}")

        total_hits, total_mrr = 0, 0.0
        for k, s in enumerate(samples, 1):
            results = agent.retrieve(
                s["query"], top_k=5,
                use_hybrid=use_hybrid, use_rerank=use_rerank,
                use_query_rewrite=use_query_rewrite,
            )
            hit, mrr = compute_retrieval_metrics(results, s["gold_source"])
            total_hits += hit
            total_mrr += mrr
            if k % 10 == 0:
                print(f"  已测 {k}/{len(samples)} ...")

        n = len(samples)
        hit_rate, avg_mrr = total_hits / n, total_mrr / n

        if baseline_hit is None:
            baseline_hit, baseline_mrr = hit_rate, avg_mrr
            delta_hit, delta_mrr = "—", "—"
        else:
            delta_hit = f"+{(hit_rate - baseline_hit) * 100:.2f}pp"
            delta_mrr = f"+{avg_mrr - baseline_mrr:.4f}"

        all_results.append({
            "label": label, "hits": total_hits, "hit_rate": hit_rate, "mrr": avg_mrr,
            "delta_hit": delta_hit, "delta_mrr": delta_mrr,
        })

    print(f"\n{'=' * 60}")
    print(f"===== 检索消融评测结果 (N={len(samples)}) =====")
    print(f"{'配置':<20} {'Hit@5':<10} {'MRR@5':<10} {'ΔHit@5':<12} {'ΔMRR@5':<10}")
    print(f"{'─' * 62}")
    for r in all_results:
        print(f"{r['label']:<20} {r['hit_rate']:<8.2%}  {r['mrr']:<8.4f}  {str(r['delta_hit']):<12} {str(r['delta_mrr']):<10}")

    save_ablation_csv(all_results)


# ============================================================
# Part 2: Ragas 答案质量评测
# ============================================================

def find_multifieldqa_jsonl():
    """在项目根目录附近找 longbench_multifieldqa_zh.jsonl"""
    here = os.path.dirname(__file__)
    for p in [
        RAGAS_DATASET_FILE,
        os.path.join("..", RAGAS_DATASET_FILE),
        os.path.join(here, RAGAS_DATASET_FILE),
        os.path.join(here, "..", RAGAS_DATASET_FILE),
    ]:
        if os.path.exists(p):
            return p
    return None


def load_multifieldqa(path, n):
    """
    读取 LongBench multifieldqa_zh（真实问答子集）的前 n 条。

    每条原始记录含 input(问题) / context(长文档) / answers(参考答案列表)。
    多条问题可能共享同一篇文档，故对 context 去重。

    Returns:
        samples: [{"question": str, "reference": str}, ...]
        docs:    [str, ...]  去重后的长文档列表（建知识库用）
    """
    samples, docs, ctx_index = [], [], {}
    with open(path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= n:
                break
            ex = json.loads(line)
            ctx = ex["context"]
            if ctx not in ctx_index:
                ctx_index[ctx] = len(docs)
                docs.append(ctx)
            samples.append({
                "question": ex["input"],
                "reference": ex["answers"][0] if ex["answers"] else "",
            })
    return samples, docs


def build_qa_kb(docs, persist_dir="./chroma_multifieldqa"):
    """
    把 multifieldqa 的长文档切片后灌入独立知识库（与正常 chroma_db 隔离）。
    所有文档切片汇入同一库，Agent 需在全部文档中检索到正确内容来回答。
    """
    from knowledge.loader import split_text

    if os.path.exists(persist_dir):
        import shutil
        shutil.rmtree(persist_dir)

    vs = VectorStore(persist_dir=persist_dir)
    with open(os.devnull, "w") as devnull, redirect_stdout(devnull):
        for i, ctx in enumerate(docs):
            chunks = split_text(ctx)
            if chunks:
                vs.add_documents(chunks, source_name=f"mfqa_{i}")
    return vs


def build_ragas_dataset(agent, samples, use_hybrid, use_rerank, use_query_rewrite):
    """跑 Agent 逐题作答，收集 问题/检索内容/答案/参考答案，组装成 Ragas 数据集"""
    from ragas import EvaluationDataset

    rows = []
    for k, s in enumerate(samples, 1):
        result = agent.run(
            s["question"], session_id="eval",
            use_hybrid=use_hybrid, use_rerank=use_rerank, use_query_rewrite=use_query_rewrite,
        )
        contexts = [c["content"] for c in result.get("rag_context", [])]
        if not contexts:
            contexts = [c["content"] for c in agent.vector_store.search(s["question"], top_k=5)]
        rows.append({
            "user_input": s["question"],
            "retrieved_contexts": contexts or ["(未检索到内容)"],
            "response": result.get("answer", ""),
            "reference": s["reference"] or "(无参考答案)",
        })
        if k % 20 == 0:
            print(f"  已作答 {k}/{len(samples)} ...")
    return EvaluationDataset.from_list(rows)


def _patch_asyncio_wait_for_py314():
    """
    Python 3.14 兼容补丁：3.14 重写了 asyncio.wait_for，内部改用 asyncio.timeout()，
    要求必须在 task 上下文中运行，与 ragas 0.2.x 的异步执行器冲突，导致每个评测
    job 抛 "Timeout should be used inside a task" → 指标全为 NaN。

    这里在本进程内把 wait_for 替换为"直接 await（忽略 asyncio 层超时）"。
    DeepSeek 的 HTTP 客户端自带超时，去掉这层不会造成卡死。仅影响本次评测进程。
    """
    import asyncio

    async def _await_no_timeout(aw, timeout=None):
        return await aw

    asyncio.wait_for = _await_no_timeout


def run_ragas_eval():
    """用 Ragas 四指标评测答案质量，并做"基线(全关) vs 全开管线"A/B 对比。"""
    _patch_asyncio_wait_for_py314()

    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_deepseek import ChatDeepSeek
    from langchain_huggingface import HuggingFaceEmbeddings

    # 加载 multifieldqa_zh（真实问答全量）并构建独立知识库
    path = find_multifieldqa_jsonl()
    if not path:
        print(f"未找到 {RAGAS_DATASET_FILE}！")
        print("请从 https://huggingface.co/datasets/THUDM/LongBench 下载 data.zip，")
        print("解压取出 data/multifieldqa_zh.jsonl 放到项目根目录并重命名。")
        return

    print(f"读取 {path} ...")
    samples, docs = load_multifieldqa(path, N)
    print(f"Ragas 测试样本: {len(samples)}，知识库文档: {len(docs)}")

    print("构建评测知识库(文档切片后嵌入，首次较慢)...")
    vs = build_qa_kb(docs)

    print("初始化 Agent ...")
    agent = AgentWorkflow(vector_store=vs)

    # 把裁判模型配成 DeepSeek + bge（默认 Ragas 用 OpenAI，这里换掉）
    judge_llm = LangchainLLMWrapper(
        ChatDeepSeek(model=DEEPSEEK_MODEL, api_key=DEEPSEEK_API_KEY,
                     base_url=DEEPSEEK_BASE_URL, temperature=0)
    )
    judge_emb = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
    )
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    def run_one(use_hybrid, use_rerank, use_query_rewrite, tag):
        print(f"\n[{tag}] collecting answers ({len(samples)} 题) ...")
        dataset = build_ragas_dataset(agent, samples, use_hybrid, use_rerank, use_query_rewrite)
        print(f"[{tag}] running Ragas (calls LLM, please wait) ...")
        result = evaluate(dataset=dataset, metrics=metrics, llm=judge_llm, embeddings=judge_emb)
        result.to_pandas().to_csv(f"evaluation/ragas_{tag}.csv", index=False, encoding="utf-8-sig")
        return result

    # A/B 对比：基线(纯向量，全关) vs 全开管线(混合检索+重排+查询改写)
    # 与检索消融的 C0/C4 对应，回答"整套优化方案对最终答案质量的整体提升"
    baseline = run_one(use_hybrid=False, use_rerank=False, use_query_rewrite=False, tag="baseline")
    full = run_one(use_hybrid=True, use_rerank=True, use_query_rewrite=True, tag="full")

    print("\n===== Ragas A/B comparison (baseline -> full pipeline) =====")
    print("baseline:", baseline)
    print("full    :", full)
    print("\n已保存: evaluation/ragas_baseline.csv, evaluation/ragas_full.csv")


# ============================================================
# 入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="SmartDoc Agent 统一评测脚本")
    parser.add_argument("--retrieval-only", action="store_true", help="只跑检索消融实验")
    parser.add_argument("--ragas-only", action="store_true", help="只跑 Ragas 答案质量评测")
    args = parser.parse_args()

    run_retrieval = not args.ragas_only
    run_ragas = not args.retrieval_only

    if run_retrieval:
        print("\n" + "#" * 60)
        print("# Part 1: 检索消融实验 (Hit@5 / MRR@5)")
        print("#" * 60)
        run_retrieval_ablation()

    if run_ragas:
        print("\n" + "#" * 60)
        print("# Part 2: Ragas 答案质量评测 (faithfulness / relevancy / precision / recall)")
        print("#" * 60)
        run_ragas_eval()


if __name__ == "__main__":
    main()
