import sys, os, re
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_deepseek import ChatDeepSeek
from langgraph.graph import StateGraph, END
from typing import TypedDict, Dict, Any

from agent.tools import calculater
from agent.memory import ConversationMemory
from config import DEEPSEEK_API_KEY, DEEPSEEK_MODEL
from knowledge.vectorstore import VectorStore
from knowledge.reranker import Reranker
from knowledge.hybrid_retriever import HybridRetriever
from agent.prompts import (
    INTENT_RECOGNITION_PROMPT,
    RAG_ANSWER_PROMPT,
    GENERAL_ANSWER_PROMPT,
    FINAL_ANSWER_PROMPT,
    TOOL_USE_PROMPT,
    PROACTIVE_QUESTION_PROMPT,
    QUERY_REWRITE_PROMPT,
    SUMMARY_PROMPT,
)


class AgentState(TypedDict):
    session_id: str          # 标识是哪个会话/用户，用于隔离记忆
    use_rerank: bool         # 是否启用重排（便于做开/关对比评测）
    use_query_rewrite: bool  # 是否启用查询改写 + 多查询
    use_hybrid: bool         # 是否启用混合检索（向量+BM25 RRF）
    question: str
    chat_history: list
    intent: str
    general_answer_content: str
    rag_context: list
    summary_context: str
    summary_note: str
    tool_result: str
    final_prompt: str
    answer: str
    proactive_question: str


class AgentWorkflow:
    """Agent 工作流类"""
    
    def __init__(self, vector_store=None):
        self.llm = ChatDeepSeek(
            model=DEEPSEEK_MODEL,
            api_key=DEEPSEEK_API_KEY,
            temperature=0.7
        )
        # 意图识别是分类任务，用低温度让结果更稳定、可复现
        self.intent_llm = ChatDeepSeek(
            model=DEEPSEEK_MODEL,
            api_key=DEEPSEEK_API_KEY,
            temperature=0
        )
        # 可传入共享的 VectorStore；不传则自建（保证只创建一份、避免重复加载模型）
        self.vector_store = vector_store if vector_store is not None else VectorStore()
        # 多用户：按 session_id 隔离记忆，而不是所有人共用一份
        # 生产环境可换成 Redis 等带过期时间的存储，这里用内存字典演示
        self.memory_store: Dict[str, ConversationMemory] = {}
        self.reranker = Reranker()   # 懒加载，第一次重排时才真正加载模型
        self.hybrid_retriever = HybridRetriever(self.vector_store)  # 混合检索器
        self.graph = self._build_graph()

    def _get_memory(self, session_id: str) -> ConversationMemory:
        """取出该会话的记忆，没有就新建一份（按需创建）"""
        if session_id not in self.memory_store:
            self.memory_store[session_id] = ConversationMemory()
        return self.memory_store[session_id]
    
    def _build_graph(self):
        workflow = StateGraph(AgentState)
        
        workflow.add_node("load_history", self.load_history_node)
        workflow.add_node("recognize_intent", self.recognize_intent_node)
        workflow.add_node("general_qa", self.general_qa_node)
        workflow.add_node("rag_qa", self.rag_qa_node)
        workflow.add_node("summarize_doc", self.summarize_doc_node)
        workflow.add_node("tool_use", self.tool_use_node)
        workflow.add_node("build_prompt", self.build_prompt_node)
        workflow.add_node("generate_answer", self.generate_answer_node)
        workflow.add_node("proactive_question", self.proactive_question_node)
        workflow.add_node("save_history", self.save_history_node)
        
        workflow.set_entry_point("load_history")
        workflow.add_edge("load_history", "recognize_intent")
        
        workflow.add_conditional_edges(
            "recognize_intent",
            self._route_by_intent,
            {
                "普通问答": "general_qa",
                "知识库RAG问答": "rag_qa",
                "文档总结": "summarize_doc",
                "工具调用": "tool_use"
            }
        )

        workflow.add_edge("general_qa", "build_prompt")
        workflow.add_edge("rag_qa", "build_prompt")
        workflow.add_edge("summarize_doc", "build_prompt")
        workflow.add_edge("tool_use", "build_prompt")
        workflow.add_edge("build_prompt", "generate_answer")
        workflow.add_edge("generate_answer", "proactive_question")
        workflow.add_edge("proactive_question", "save_history")
        workflow.add_edge("save_history", END)
        
        return workflow.compile()
    
    def _route_by_intent(self, state: AgentState) -> str:
        return state["intent"]
    
    def load_history_node(self, state: AgentState) -> Dict[str, Any]:
        # 按当前会话取历史，而不是全局共享
        chat_history = self._get_memory(state["session_id"]).get_history()
        return {"chat_history": chat_history}
    
    def recognize_intent_node(self, state: AgentState) -> Dict[str, Any]:
        prompt = INTENT_RECOGNITION_PROMPT.format(question=state["question"])
        response = self.intent_llm.invoke(prompt)
        raw = response.content.strip()

        # 鲁棒解析：即使模型多返回了额外文字，也能从中识别出意图
        # （顺序很重要：更具体的类别放前面）
        intent = "普通问答"
        for candidate in ["工具调用", "文档总结", "知识库RAG问答", "普通问答"]:
            if candidate in raw:
                intent = candidate
                break

        return {"intent": intent}
    
    def general_qa_node(self, state: AgentState) -> Dict[str, Any]:
        history_text = ConversationMemory.format_history(state["chat_history"])
        content = f"对话历史:\n{history_text}\n\n当前问题: {state['question']}"
        return {"general_answer_content": content}
    
    def rag_qa_node(self, state: AgentState) -> Dict[str, Any]:
        """
        RAG 检索节点。
        完整管线：查询改写(可选) → 多查询检索(可选混合检索) → 合并去重 → 重排(可选) → top5
        与 retrieve() 共享同一套管线实现。
        """
        results = self.retrieve(
            state["question"],
            top_k=5,
            use_hybrid=state.get("use_hybrid", True),
            use_rerank=state.get("use_rerank", True),
            use_query_rewrite=state.get("use_query_rewrite", True),
        )
        return {"rag_context": results}

    def _rewrite_query(self, question: str) -> list[str]:
        """
        调用 LLM 改写查询，生成更适合检索的表达 + 1 个补充查询。
        返回 [原问题, 改写版, 补充版] 去重后最多 3 个。
        """
        try:
            prompt = QUERY_REWRITE_PROMPT.format(question=question)
            response = self.llm.invoke(prompt)
            lines = [
                line.strip() for line in response.content.strip().split("\n")
                if line.strip()
            ]
            # 原问题放最前面，LLM 输出接在后面，去重
            all_queries = [question] + lines
            seen = set()
            result = []
            for q in all_queries:
                if q not in seen:
                    seen.add(q)
                    result.append(q)
            return result[:3]
        except Exception:
            # 任何异常（API 超时、解析失败等）回退到原问题
            return [question]

    @staticmethod
    def _merge_candidates(candidates_list: list[list[dict]]) -> list[dict]:
        """
        合并多查询的候选结果，按 content 去重（保留第一个出现的版本，
        即主问题的结果优先）。
        """
        seen = set()
        merged = []
        for candidates in candidates_list:
            for c in candidates:
                key = c["content"]
                if key not in seen:
                    seen.add(key)
                    merged.append(c)
        return merged

    def retrieve(self, query: str, top_k: int = 5,
                 use_hybrid: bool = False,
                 use_rerank: bool = False,
                 use_query_rewrite: bool = False) -> list[dict]:
        """
        运行完整的 RAG 检索管线（改写→检索→合并→重排），不调用 LLM 生成答案。
        被 rag_qa_node 和消融评测共用，保证测的是同一条真实管线。

        Args:
            query: 用户查询
            top_k: 返回结果数
            use_hybrid: 是否启用混合检索（向量+BM25 RRF）
            use_rerank: 是否启用 bge-reranker 重排
            use_query_rewrite: 是否启用查询改写+多查询

        Returns:
            [{"content":..., "source":..., "score":...}, ...] 有序的 top_k 结果
        """
        # Step 1: 查询改写 → 多查询
        internat_top_k = max(20, top_k)  # 确保候选充足
        if use_query_rewrite:
            queries = self._rewrite_query(query)
        else:
            queries = [query]

        # Step 2: 每个查询分别检索
        all_candidates_list = []
        for q in queries:
            if use_hybrid:
                candidates = self.hybrid_retriever.hybrid_search(
                    q, top_k=internat_top_k, vector_top_k=internat_top_k
                )
            else:
                candidates = self.vector_store.search(q, top_k=internat_top_k, max_distance=1.0)
            all_candidates_list.append(candidates)

        # Step 3: 合并多查询结果（按 content 去重）
        merged = self._merge_candidates(all_candidates_list)

        # Step 4: 重排（可选，始终用原始 query 配对打分）
        if use_rerank and merged:
            results = self.reranker.rerank(query, merged, top_k=top_k)
        else:
            results = merged[:top_k]

        return results

    # 整篇文档可喂给 LLM 的字符上限（粗略按字符算，留足生成空间，超出则截断）
    SUMMARY_MAX_CHARS = 24000

    def _resolve_target_source(self, question: str) -> str:
        """
        判断用户想总结哪个文档：
        1) 问题里出现完整文件名 → 精确匹配
        2) 问题里出现"像文件名"的词（去扩展名后是某来源的一部分）→ 模糊匹配
           （如用户写"攻略.txt"，库里是"攻略提示.txt"，靠"攻略"也能命中）
        3) 知识库里只有一个文档 → 就是它
        4) 多文档又无法定位 → 返回 None（表示拼接全部文档）
        """
        sources = self.vector_store.list_sources()
        if not sources:
            return ""
        # 1) 精确：完整文件名出现在问题里
        for s in sources:
            if s and s in question:
                return s
        # 2) 模糊：抽取问题里"xxx.txt/pdf/docx/md"的词，去扩展名后部分匹配
        named = re.findall(r"[\w一-鿿]+\.(?:txt|pdf|docx|md)", question, re.I)
        for token in named:
            stem = token.rsplit(".", 1)[0]
            for s in sources:
                if stem and stem in s:
                    return s
        # 3) 只有一个文档：就是它
        if len(sources) == 1:
            return sources[0]
        return None  # 多文档且无法定位

    def summarize_doc_node(self, state: AgentState) -> Dict[str, Any]:
        """
        文档总结节点：取出目标文档的【全部切片】（而非 top-k）拼成全文，
        交给 build_prompt/generate_answer 做整篇概括。这是 RAG top-k 检索
        覆盖不到的"通篇了解"需求。
        """
        question = state["question"]
        sources = self.vector_store.list_sources()
        if not sources:
            return {"summary_context": "（知识库为空，请先上传文档）"}

        target = self._resolve_target_source(question)
        note = ""
        if target:
            label = target
            full = self.vector_store.get_document(target)
        else:
            # 多个文档又无法定位：拼接全部并标注来源，同时明确告知用户
            label = f"知识库全部 {len(sources)} 个文档"
            full = "\n\n".join(
                f"【文档：{s}】\n{self.vector_store.get_document(s)}" for s in sources
            )
            note = (
                f"> ℹ️ 未能从你的问题里定位到具体文档，已对知识库中全部 "
                f"{len(sources)} 个文档做整体概括。如需针对某个文件，请在问题里"
                f"写明完整文件名（如\"员工手册.docx 讲了什么\"）。\n\n"
            )

        # 截断保护：超长内容单次喂不下，先截断；并生成一条对用户透明的提示
        # （完整方案是 Map-Reduce 分段总结，此处按性价比保留单次总结 + 诚实告知）
        orig_len = len(full)
        if orig_len > self.SUMMARY_MAX_CHARS:
            full = full[: self.SUMMARY_MAX_CHARS] + "\n...(后续内容略)"
            pct = round(self.SUMMARY_MAX_CHARS / orig_len * 100)
            note += (
                f"> ⚠️ 内容较长（约 {orig_len} 字），受模型上下文限制，"
                f"本次仅基于前约 {self.SUMMARY_MAX_CHARS} 字（约前 {pct}%）概括。\n\n"
            )

        return {"summary_context": f"【文档：{label}】\n{full}", "summary_note": note}

    def tool_use_node(self, state: AgentState) -> Dict[str, Any]:
        prompt = TOOL_USE_PROMPT.format(question=state["question"])
        response = self.llm.invoke(prompt)
        expression = response.content.strip()
        
        tool_result = f"工具调用结果: {expression} = {calculater(expression)}"
        return {"tool_result": tool_result}
    
    def build_prompt_node(self, state: AgentState) -> Dict[str, Any]:
        question = state["question"]
        intent = state["intent"]
        history_text = ConversationMemory.format_history(state["chat_history"])
        
        if intent == "普通问答":
            final_prompt = GENERAL_ANSWER_PROMPT.format(
                history=history_text,
                question=question
            )
        elif intent == "知识库RAG问答":
            context_str = "\n\n".join([
                f"【文档来源: {item['source']}】\n{item['content']}"
                for item in state["rag_context"]
            ])
            final_prompt = RAG_ANSWER_PROMPT.format(
                history=history_text,
                context=context_str,
                question=question
            )
        elif intent == "文档总结":
            final_prompt = SUMMARY_PROMPT.format(
                history=history_text,
                content=state["summary_context"],
                question=question
            )
        else:
            final_prompt = FINAL_ANSWER_PROMPT.format(
                history=history_text,
                tool_result=state["tool_result"],
                question=question
            )
        
        return {"final_prompt": final_prompt}
    
    def generate_answer_node(self, state: AgentState) -> Dict[str, Any]:
        llm_response = self.llm.invoke(state["final_prompt"])
        answer = llm_response.content
        # 文档总结被截断时，在答案开头加一条对用户透明的提示
        note = state.get("summary_note", "")
        if note:
            answer = note + answer
        return {"answer": answer}
    
    def proactive_question_node(self, state: AgentState) -> Dict[str, Any]:
        if state.get("intent") == "知识库RAG问答" and state.get("question") and state.get("answer"):
            try:
                prompt = PROACTIVE_QUESTION_PROMPT.format(
                    question=state["question"],
                    answer=state["answer"]
                )
                response = self.llm.invoke(prompt)
                proactive_q = response.content.strip()
                return {"proactive_question": proactive_q}
            except Exception:
                pass
        return {"proactive_question": ""}
    
    def save_history_node(self, state: AgentState) -> Dict[str, Any]:
        question = state.get("question", "")
        answer = state.get("answer") or state.get("general_answer_content") or state.get("tool_result") or ""

        # 存进当前会话自己的记忆
        memory = self._get_memory(state["session_id"])
        if question:
            memory.add_message("user", question)
        if answer:
            memory.add_message("assistant", answer)

        memory.trim_history(max_turns=20)
        return state

    def run(self, question: str, session_id: str = "default",
            use_rerank: bool = True,
            use_query_rewrite: bool = True,
            use_hybrid: bool = True) -> Dict[str, Any]:
        initial_state = {
            "session_id": session_id,
            "use_rerank": use_rerank,
            "use_query_rewrite": use_query_rewrite,
            "use_hybrid": use_hybrid,
            "question": question,
            "chat_history": [],
            "intent": "",
            "general_answer_content": "",
            "rag_context": [],
            "summary_context": "",
            "summary_note": "",
            "tool_result": "",
            "final_prompt": "",
            "answer": "",
            "proactive_question": ""
        }

        return self.graph.invoke(initial_state)
