"""
SmartDoc REST API（FastAPI）
把 Agent 能力暴露成 HTTP 接口，供任何前端 / 系统调用。

本地启动：
    uvicorn server:app --reload --port 8000
交互式文档：
    http://127.0.0.1:8000/docs
"""
import os
import tempfile
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent.workflow import AgentWorkflow
from knowledge.loader import load_file, split_text

# 重对象（向量模型、Agent 图）只在启动时加载一次，避免每个请求都重建
_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("正在加载 Agent 与向量库...")
    _state["agent"] = AgentWorkflow()
    _state["vector_store"] = _state["agent"].vector_store
    print("加载完成，API 就绪")
    yield
    _state.clear()


app = FastAPI(title="SmartDoc API", version="1.0.0", lifespan=lifespan)

# 允许跨域，方便前端联调（生产环境应收紧 allow_origins）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- 请求 / 响应模型（Pydantic 自动校验 + 生成文档）----------
class ChatRequest(BaseModel):
    question: str
    session_id: str = "default"   # 不同会话传不同 id，实现多用户隔离


class ChatResponse(BaseModel):
    answer: str
    intent: str
    proactive_question: str = ""
    session_id: str = "default"


# ---------- 接口 ----------
@app.get("/health")
def health():
    """健康检查：部署 / 容器编排用来探活"""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """问答主接口"""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")
    result = _state["agent"].run(req.question, session_id=req.session_id)
    return ChatResponse(
        answer=result.get("answer", ""),
        intent=result.get("intent", ""),
        proactive_question=result.get("proactive_question", "") or "",
        session_id=req.session_id,
    )


@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    """上传文档：解析 → 切片 → 向量化入库"""
    suffix = os.path.splitext(file.filename)[1].lower()
    if suffix not in [".pdf", ".txt", ".docx", ".md"]:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型: {suffix}")

    data = await file.read()
    tmp_path = None
    try:
        if suffix == ".md":
            content = data.decode("utf-8")
        else:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(data)
                tmp_path = tmp.name
            content = load_file(tmp_path)

        chunks = split_text(content)
        if not chunks:
            raise HTTPException(status_code=400, detail="未能从文件中提取到文本")

        _state["vector_store"].add_documents(chunks, source_name=file.filename)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    return {"filename": file.filename, "chunks": len(chunks)}


@app.get("/stats")
def stats():
    """知识库统计"""
    return {"total_chunks": _state["vector_store"].collection.count()}
