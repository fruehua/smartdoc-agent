"""
Agent 评估模块
用于测试和评估 Agent 的问答质量
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_deepseek import ChatDeepSeek
from config import DEEPSEEK_API_KEY, DEEPSEEK_MODEL


EVALUATION_PROMPT = """
你是一个专业的 AI 助手评估专家。请对以下问答进行质量评估。

【问题】
{question}

【回答】
{answer}

【参考答案】（如果有）
{reference}

请从以下维度进行评估：
1. **相关性** (1-5分)：回答是否针对问题
2. **准确性** (1-5分)：回答内容是否正确
3. **完整性** (1-5分)：回答是否完整覆盖问题
4. **流畅性** (1-5分)：语言是否流畅自然

请以以下 JSON 格式返回评估结果：
{{
    "relevance": 分数,
    "accuracy": 分数,
    "completeness": 分数,
    "fluency": 分数,
    "total_score": 总分,
    "summary": "简要评语"
}}
"""


class AgentEvaluator:
    def __init__(self):
        self.llm = ChatDeepSeek(
            model=DEEPSEEK_MODEL,
            api_key=DEEPSEEK_API_KEY,
            temperature=0.3
        )
    
    def evaluate_single(self, question: str, answer: str, reference: str = "") -> dict:
        prompt = EVALUATION_PROMPT.format(
            question=question,
            answer=answer,
            reference=reference or "无"
        )
        
        response = self.llm.invoke(prompt)
        content = response.content.strip()
        
        try:
            import json
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            result = json.loads(content)
            return result
        except json.JSONDecodeError:
            return {
                "relevance": 0, "accuracy": 0, "completeness": 0,
                "fluency": 0, "total_score": 0, "summary": "评估失败"
            }
    
    def batch_evaluate(self, qa_pairs: list) -> dict:
        results = []
        for qa in qa_pairs:
            result = self.evaluate_single(
                question=qa.get("question", ""),
                answer=qa.get("answer", ""),
                reference=qa.get("reference", "")
            )
            results.append({"question": qa.get("question", ""), "evaluation": result})
        
        avg = {"relevance": 0, "accuracy": 0, "completeness": 0, "fluency": 0, "total_score": 0}
        for r in results:
            ev = r["evaluation"]
            for k in avg:
                avg[k] += ev.get(k, 0)
        
        count = len(results) or 1
        for k in avg:
            avg[k] = round(avg[k] / count, 2)
        
        return {"results": results, "average_scores": avg, "total_questions": len(results)}


if __name__ == "__main__":
    evaluator = AgentEvaluator()
    test = evaluator.evaluate_single(
        question="LangChain 是什么？",
        answer="LangChain 是一个用于开发由语言模型驱动的应用程序的框架。",
        reference="LangChain 是一个开发 LLM 应用的框架"
    )
    print(test)
