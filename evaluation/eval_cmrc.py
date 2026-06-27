"""
用公开权威数据集 CMRC2018(哈工大讯飞中文阅读理解)做真实 RAG 评测。
流程：
  1. 从 HuggingFace 拉 CMRC2018 验证集，取前 N 条；
  2. 把这些段落(context)灌进一个独立的向量库当知识库；
  3. 对每个 question 跑 Agent(RAG)，收集 答案/检索内容/标准答案；
  4. 用 Ragas 做"重排前(基线) vs 重排后"的 A/B 评测，得到可写进简历的真实数字。

运行：
  # 国内提速(强烈建议)：先设 HuggingFace 镜像
  #   PowerShell:  $env:HF_ENDPOINT="https://hf-mirror.com"
  python evaluation/eval_cmrc.py
可调：环境变量 EVAL_N 控制题数(默认 50)。
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datasets import load_dataset
from agent.workflow import AgentWorkflow
from knowledge.vectorstore import VectorStore
from knowledge.loader import split_text
from config import DEEPSEEK_API_KEY, DEEPSEEK_MODEL, DEEPSEEK_BASE_URL

from ragas import evaluate, EvaluationDataset
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_deepseek import ChatDeepSeek
from langchain_huggingface import HuggingFaceEmbeddings

N = int(os.getenv("EVAL_N", "50"))


def load_cmrc(n):
    """取 CMRC2018 验证集前 n 条，返回 (测试题列表, 去重后的段落列表)"""
    ds, errs = None, []
    for spec in ["hfl/cmrc2018", "cmrc2018"]:
        try:
            ds = load_dataset(spec, split="validation"); break
        except Exception as e:
            errs.append(f"{spec}: {e}")
    if ds is None:
        try:
            ds = load_dataset("cmrc2018", split="validation", trust_remote_code=True)
        except Exception as e:
            raise RuntimeError("无法加载 CMRC2018，请确认已设 HF 镜像并联网。错误:\n" + "\n".join(errs + [str(e)]))
    cases, contexts, seen = [], [], set()
    for row in ds.select(range(min(n, len(ds)))):
        ans = row["answers"]["text"][0] if row["answers"]["text"] else ""
        cases.append({"question": row["question"], "ground_truth": ans})
        ctx = row["context"]
        if ctx not in seen:
            seen.add(ctx)
            contexts.append(ctx)
    return cases, contexts


def build_kb(contexts):
    """把段落灌进一个独立向量库(不污染你平时的 chroma_db)"""
    vs = VectorStore(persist_dir="./chroma_cmrc")
    for i, ctx in enumerate(contexts):
        chunks = split_text(ctx)
        if chunks:
            vs.add_documents(chunks, source_name=f"cmrc_{i}")
    return vs


def build_dataset(agent, cases, use_rerank):
    samples = []
    for c in cases:
        result = agent.run(c["question"], session_id="cmrc", use_rerank=use_rerank)
        ctxs = [x["content"] for x in result.get("rag_context", [])]
        if not ctxs:
            ctxs = [x["content"] for x in agent.vector_store.search(c["question"], top_k=5)]
        samples.append({
            "user_input": c["question"],
            "retrieved_contexts": ctxs or ["(未检索到内容)"],
            "response": result.get("answer", ""),
            "reference": c["ground_truth"] or "(无)",
        })
    return EvaluationDataset.from_list(samples)


def main():
    print(f"加载 CMRC2018 前 {N} 条 ...")
    cases, contexts = load_cmrc(N)
    print(f"题数 {len(cases)}，去重段落 {len(contexts)}，正在建知识库 ...")
    vs = build_kb(contexts)

    agent = AgentWorkflow(vector_store=vs)   # 复用共享向量库
    judge_llm = LangchainLLMWrapper(
        ChatDeepSeek(model=DEEPSEEK_MODEL, api_key=DEEPSEEK_API_KEY,
                     base_url=DEEPSEEK_BASE_URL, temperature=0))
    judge_emb = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5"))
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    def run_eval(use_rerank, tag):
        print(f"\n[{tag}] 跑 Agent 收集回答 ...")
        dataset = build_dataset(agent, cases, use_rerank)
        print(f"[{tag}] Ragas 评测中(会调用大模型，请耐心)...")
        result = evaluate(dataset=dataset, metrics=metrics, llm=judge_llm, embeddings=judge_emb)
        result.to_pandas().to_csv(f"cmrc_{tag}.csv", index=False, encoding="utf-8-sig")
        return result

    baseline = run_eval(False, "baseline")
    reranked = run_eval(True, "rerank")
    print("\n===== CMRC2018 上 重排前 vs 重排后 =====")
    print("基线(无重排):", baseline)
    print("重排后      :", reranked)
    print(f"\n样本数 N={len(cases)}；明细见 cmrc_baseline.csv / cmrc_rerank.csv")


if __name__ == "__main__":
    main()
