"""
基于 Ragas 的 RAG 评测：建立质量基线，并对比"重排前/后"的提升。

评测四个标准指标：
  - faithfulness        忠实度（答案是否忠于检索内容，量化防幻觉）
  - answer_relevancy    答案相关性（是否切题）
  - context_precision   上下文精确率（相关片段是否排在前面）
  - context_recall      上下文召回率（该检索到的是否都检索到了）

说明：
  - 裁判模型用 DeepSeek，向量用 bge（不依赖 OpenAI）。
  - 需要先初始化知识库：python scripts/init_knowledge.py
  - 评测会真实调用大模型，消耗少量额度。
  - Ragas 各版本 API 略有差异，本脚本面向 ragas>=0.2。
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.workflow import AgentWorkflow
from config import DEEPSEEK_API_KEY, DEEPSEEK_MODEL, DEEPSEEK_BASE_URL

from ragas import evaluate, EvaluationDataset
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_deepseek import ChatDeepSeek
from langchain_huggingface import HuggingFaceEmbeddings


# 测试集：question + ground_truth（参考答案，供召回/精确率对照）
TEST_CASES = [
    {
        "question": "LangChain 的核心概念有哪些？",
        "ground_truth": "LangChain 的核心概念包括 Models、Prompts、Chains、Agents、Memory、Indexes 等。",
    },
    {
        "question": "LangGraph 和 LangChain 是什么关系？",
        "ground_truth": "LangGraph 是 LangChain 生态的一部分，用状态图来编排带分支和循环的 Agent 工作流。",
    },
    {
        "question": "什么是 RAG？",
        "ground_truth": "RAG 即检索增强生成，先从知识库检索相关内容，再交给大模型生成答案，以减少幻觉。",
    },
    {
        "question": "什么是 AGI？",
        "ground_truth": "AGI 指通用人工智能，具备像人一样在各种任务上学习和推理的能力。",
    },
]


def build_dataset(agent, use_rerank):
    """跑 Agent，收集 问题/检索内容/答案/参考答案，组装成 Ragas 数据集"""
    samples = []
    for case in TEST_CASES:
        result = agent.run(case["question"], session_id="eval", use_rerank=use_rerank)
        contexts = [c["content"] for c in result.get("rag_context", [])]
        if not contexts:
            contexts = [c["content"] for c in agent.vector_store.search(case["question"], top_k=5)]
        samples.append({
            "user_input": case["question"],
            "retrieved_contexts": contexts or ["(未检索到内容)"],
            "response": result.get("answer", ""),
            "reference": case["ground_truth"],
        })
    return EvaluationDataset.from_list(samples)


def main():
    print("初始化 Agent ...")
    agent = AgentWorkflow()

    # 把裁判模型配成 DeepSeek + bge（默认 Ragas 用 OpenAI，这里换掉）
    judge_llm = LangchainLLMWrapper(
        ChatDeepSeek(model=DEEPSEEK_MODEL, api_key=DEEPSEEK_API_KEY,
                     base_url=DEEPSEEK_BASE_URL, temperature=0)
    )
    judge_emb = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
    )

    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    def run_eval(use_rerank, tag):
        print("\n[%s] collecting answers ..." % tag)
        dataset = build_dataset(agent, use_rerank=use_rerank)
        print("[%s] running Ragas (calls LLM, please wait) ..." % tag)
        result = evaluate(dataset=dataset, metrics=metrics, llm=judge_llm, embeddings=judge_emb)
        result.to_pandas().to_csv("ragas_%s.csv" % tag, index=False, encoding="utf-8-sig")
        return result

    # A/B 对比：关闭重排（基线） vs 开启重排
    baseline = run_eval(use_rerank=False, tag="baseline")
    reranked = run_eval(use_rerank=True, tag="rerank")

    print("\n===== A/B comparison (baseline -> rerank) =====")
    print("baseline:", baseline)
    print("rerank  :", reranked)
    print("\nSaved: ragas_baseline.csv and ragas_rerank.csv")


if __name__ == "__main__":
    main()
