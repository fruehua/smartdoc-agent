#!/usr/bin/env python3
"""
Agent 自动测试脚本
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
from datetime import datetime
from agent.workflow import AgentWorkflow
from evaluation.evaluator import AgentEvaluator


TEST_CASES = [
    {"question": "LangChain 的核心概念有哪些？", "reference": "包括 Models、Prompts、Chains、Agents、Memory 等", "category": "langchain"},
    {"question": "如何使用 LangChain 调用 DeepSeek？", "reference": "通过 langchain_deepseek 包", "category": "langchain"},
    {"question": "Python 中如何定义装饰器？", "reference": "装饰器是返回函数的高阶函数", "category": "python"},
    {"question": "什么是 AGI？", "reference": "AGI 是通用人工智能", "category": "agi"},
    {"question": "LangGraph 和 LangChain 的区别？", "reference": "LangGraph 是 LangChain 的扩展，专注工作流", "category": "langchain"},
]


def run_tests(agent, test_cases):
    results = []
    for i, case in enumerate(test_cases):
        print(f"[测试 {i+1}/{len(test_cases)}] {case['question']}")
        try:
            result = agent.run(case["question"])
            answer = result.get("answer", "")
            results.append({
                "question": case["question"],
                "answer": answer,
                "reference": case.get("reference", ""),
                "success": True
            })
        except Exception as e:
            print(f"  错误: {e}")
            results.append({"question": case["question"], "answer": "", "success": False, "error": str(e)})
    return results


def main():
    print("="*60)
    print("SmartDoc Agent 测试")
    print("="*60)
    
    print("\n[1/2] 初始化 Agent...")
    agent = AgentWorkflow()
    
    print("\n[2/2] 运行测试...")
    results = run_tests(agent, TEST_CASES)
    
    success = sum(1 for r in results if r["success"])
    print(f"\n完成: {success}/{len(results)} 成功")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(f"test_results_{timestamp}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n结果已保存: test_results_{timestamp}.json")
    
    print("\n[评估中...]")
    evaluator = AgentEvaluator()
    successful = [r for r in results if r["success"]]
    if successful:
        eval_result = evaluator.batch_evaluate(successful)
        avg = eval_result["average_scores"]
        print(f"\n评估得分:")
        print(f"  相关性: {avg['relevance']:.2f}/5")
        print(f"  准确性: {avg['accuracy']:.2f}/5")
        print(f"  完整性: {avg['completeness']:.2f}/5")
        print(f"  流畅性: {avg['fluency']:.2f}/5")
        print(f"  总分: {avg['total_score']:.2f}/20")
    
    print("\n完成!")


if __name__ == "__main__":
    main()
