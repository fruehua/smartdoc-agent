"""
SmartDoc - 智能文档问答系统
基于 LangChain + DeepSeek + Streamlit
功能：上传文档 → 智能问答 → 多轮对话 → 主动追问
"""
import os
import sys
import tempfile
import subprocess

# 把当前目录加入Python路径（避免导入问题）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
from knowledge.vectorstore import VectorStore
from knowledge.loader import split_text
from agent.workflow import AgentWorkflow

# ============================================================
# 页面配置
# ============================================================
st.set_page_config(
    page_title="SmartDoc - 智能文档问答",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 自定义CSS样式
# ============================================================
st.markdown("""
<style>
    /* 主标题样式 */
    .main-title {
        font-size: 2.2rem !important;
        font-weight: bold;
        color: #2563eb;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        color: #64748b;
        font-size: 0.95rem;
        margin-bottom: 1rem;
    }
    
    /* 聊天消息样式 */
    .user-message {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 18px 18px 4px 18px;
        margin: 0.5rem 0;
        max-width: 85%;
        margin-left: auto;
    }
    
    .ai-message {
        background: linear-gradient(135deg, #f1f5f9 0%, #e2e8f0 100%);
        padding: 1rem 1.5rem;
        border-radius: 18px 18px 18px 4px;
        margin: 0.5rem 0;
        max-width: 85%;
    }
    
    /* 主动提问样式 */
    .proactive-question {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        padding: 0.75rem 1rem;
        border-radius: 12px;
        border-left: 4px solid #f59e0b;
        margin-top: 0.5rem;
        font-size: 0.9rem;
    }
    
    /* 快捷问题按钮 */
    .quick-question {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 20px;
        padding: 0.4rem 1rem;
        margin: 0.25rem;
        cursor: pointer;
        transition: all 0.2s;
        font-size: 0.85rem;
    }
    
    .quick-question:hover {
        background: #e0f2fe;
        border-color: #3b82f6;
    }
    
    /* 模式标签 */
    .mode-tag {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 500;
        margin-left: 0.5rem;
    }
    
    .mode-rag { background: #dbeafe; color: #1d4ed8; }
    .mode-general { background: #dcfce7; color: #15803d; }
    .mode-tool { background: #fce7f3; color: #be185d; }
    
    /* 隐藏Streamlit默认元素 */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* 侧边栏样式 */
    section[data-testid="stSidebar"] {
        background: #f8fafc;
    }
    
    /* 统计卡片 */
    .stat-card {
        background: white;
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 初始化会话状态
# ============================================================
def init_session_state():
    """初始化会话状态"""
    if "session_id" not in st.session_state:
        import uuid
        st.session_state.session_id = uuid.uuid4().hex  # 每个浏览器会话一个独立 id

    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStore()
    
    if "agent" not in st.session_state:
        with st.spinner("🔧 正在初始化 Agent..."):
            # 复用上面的同一个 VectorStore，避免重复创建、上传与检索共用一份
            st.session_state.agent = AgentWorkflow(vector_store=st.session_state.vector_store)
    
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    if "uploaded_files" not in st.session_state:
        st.session_state.uploaded_files = []
    
    if "message_count" not in st.session_state:
        st.session_state.message_count = 0


init_session_state()


# ============================================================
# 左边栏：知识库管理
# ============================================================
with st.sidebar:
    st.markdown('<p class="main-title">📚 知识库</p>', unsafe_allow_html=True)
    
    # 统计信息
    col1, col2 = st.columns(2)
    with col1:
        st.metric("文档数", len(st.session_state.uploaded_files))
    with col2:
        st.metric("对话数", st.session_state.message_count)
    
    st.markdown("---")
    
    # 文件上传
    st.markdown("**📤 上传文档**")
    uploaded_files = st.file_uploader(
        "支持 .txt、.md、.pdf",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )
    
    if uploaded_files:
        for uploaded_file in uploaded_files:
            if uploaded_file.name not in st.session_state.uploaded_files:
                with st.spinner(f"处理中: {uploaded_file.name}"):
                    try:
                        if uploaded_file.type == "application/pdf":
                            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                                tmp_file.write(uploaded_file.getvalue())
                                tmp_file_path = tmp_file.name
                            
                            content = None
                            
                            # 方法1：使用 PyMuPDF 提取文本
                            try:
                                import fitz
                                doc = fitz.open(tmp_file_path)
                                content_parts = []
                                for page_num in range(len(doc)):
                                    page = doc[page_num]
                                    text = page.get_text()
                                    if text and text.strip():
                                        content_parts.append(text)
                                doc.close()
                                if content_parts:
                                    content = "\n".join(content_parts)
                            except ImportError:
                                pass
                            
                            # 方法2：如果 PyMuPDF 没提取到，尝试 PyPDF2
                            if not content:
                                try:
                                    from PyPDF2 import PdfReader
                                    reader = PdfReader(tmp_file_path)
                                    content_parts = []
                                    for page in reader.pages:
                                        text = page.extract_text()
                                        if text and text.strip():
                                            content_parts.append(text)
                                    if content_parts:
                                        content = "\n".join(content_parts)
                                except ImportError:
                                    pass
                            
                            # 方法3：扫描件 OCR（作为备选）
                            if not content or len(content.strip()) < 50:
                                try:
                                    import fitz
                                    import io
                                    from PIL import Image
                                    import pytesseract
                                    
                                    doc = fitz.open(tmp_file_path)
                                    ocr_parts = []
                                    for page_num in range(len(doc)):
                                        page = doc[page_num]
                                        # 将页面转为图片
                                        pix = page.get_pixmap(dpi=200)
                                        img_data = pix.tobytes("png")
                                        img = Image.open(io.BytesIO(img_data))
                                        # OCR 识别
                                        text = pytesseract.image_to_string(img, lang='chi_sim+eng')
                                        if text.strip():
                                            ocr_parts.append(text)
                                    doc.close()
                                    if ocr_parts:
                                        content = "\n".join(ocr_parts)
                                except ImportError:
                                    pass
                            
                            # 最终兜底
                            if not content or len(content.strip()) < 50:
                                content = f"[PDF文档] " + uploaded_file.name
                            
                            os.unlink(tmp_file_path)
                        else:
                            content = uploaded_file.getvalue().decode("utf-8")
                        
                        # 修复：先切片再入库，而不是把整篇文档当成一个片段
                        chunks = split_text(content)
                        st.session_state.vector_store.add_documents(
                            chunks if chunks else [content],
                            source_name=uploaded_file.name
                        )
                        st.session_state.uploaded_files.append(uploaded_file.name)
                        st.success(f"✅ {uploaded_file.name}")
                    except Exception as e:
                        st.error(f"❌ {uploaded_file.name}: {str(e)}")
    
    # 已上传文件列表
    if st.session_state.uploaded_files:
        st.markdown("---")
        st.markdown("**📄 已上传文档**")
        for filename in st.session_state.uploaded_files:
            st.text(f"• {filename}")
        
        if st.button("🗑️ 清空知识库", use_container_width=True):
            st.session_state.uploaded_files = []
            st.rerun()
    
    st.markdown("---")
    st.markdown("""
    **💡 使用提示**
    - 上传文档后，RAG 模式会自动启用
    - 系统会自动判断问答类型
    - 回答后会自动追问引导深入
    """)


# ============================================================
# 主聊天界面
# ============================================================
st.markdown('<p class="main-title">🤖 SmartDoc 智能问答</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">基于知识库的智能问答系统，支持多轮对话与主动追问</p>', unsafe_allow_html=True)

# 欢迎信息
if not st.session_state.chat_history:
    st.markdown("""
    <div style="text-align: center; padding: 2rem; background: #f8fafc; border-radius: 16px; margin: 1rem 0;">
        <h3>👋 欢迎使用 SmartDoc</h3>
        <p style="color: #64748b;">试试这些问题，开始对话吧！</p>
    </div>
    """, unsafe_allow_html=True)
    
    # 快捷问题按钮
    quick_questions = [
        "LangChain 有哪些核心概念？",
        "Python 列表和元组的区别？",
        "什么是 AGI？",
        "LangGraph 和 LangChain 的关系？",
        "如何使用向量数据库？"
    ]
    
    cols = st.columns(3)
    for i, q in enumerate(quick_questions):
        with cols[i % 3]:
            if st.button(q, key=f"quick_{i}", use_container_width=True):
                st.session_state.quick_question = q


# 显示聊天历史
for message in st.session_state.chat_history:
    if message["role"] == "user":
        with st.chat_message("user", avatar="👤"):
            st.markdown(message["content"])
    else:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(message["content"])
            
            # 显示主动提问
            if message.get("proactive_question"):
                st.markdown(f"""
                <div class="proactive-question">
                    💬 <strong>您可能还想了解：</strong> {message['proactive_question']}
                </div>
                """, unsafe_allow_html=True)
            
            # 显示模式标签
            if message.get("intent"):
                intent = message["intent"]
                mode_class = "mode-rag" if "RAG" in intent else ("mode-general" if "普通" in intent else "mode-tool")
                st.markdown(f'<span class="mode-tag {mode_class}">{intent}</span>', unsafe_allow_html=True)


# 处理快捷问题
if hasattr(st.session_state, "quick_question"):
    st.session_state.chat_history.append({
        "role": "user",
        "content": st.session_state.quick_question
    })
    delattr(st.session_state, "quick_question")
    st.rerun()


# ============================================================
# 用户输入
# ============================================================
user_input = st.chat_input("请输入你的问题...")

if user_input:
    # 用户消息
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)
    
    st.session_state.chat_history.append({
        "role": "user",
        "content": user_input
    })
    
    # AI 回答
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("🤔 思考中..."):
            try:
                result = st.session_state.agent.run(user_input, session_id=st.session_state.session_id)
                
                answer = result.get("answer", "抱歉，我暂时无法回答这个问题。")
                proactive_q = result.get("proactive_question", "")
                intent = result.get("intent", "")
                
                st.markdown(answer)
                
                # 主动提问
                if proactive_q:
                    st.markdown(f"""
                    <div class="proactive-question">
                        💬 <strong>您可能还想了解：</strong> {proactive_q}
                    </div>
                    """, unsafe_allow_html=True)
                
                # 模式标签
                if intent:
                    mode_class = "mode-rag" if "RAG" in intent else ("mode-general" if "普通" in intent else "mode-tool")
                    st.markdown(f'<span class="mode-tag {mode_class}">{intent}</span>', unsafe_allow_html=True)
                
                # 保存到历史
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "proactive_question": proactive_q,
                    "intent": intent
                })
                
                st.session_state.message_count += 1
                
            except Exception as e:
                st.error(f"处理失败: {str(e)}")
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": "抱歉，处理过程中出现了错误。",
                    "proactive_question": "",
                    "intent": ""
                })


# ============================================================
# 底部操作栏
# ============================================================
st.markdown("---")
col1, col2, col3 = st.columns([1, 1, 2])

with col1:
    if st.button("🗑️ 清空对话", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

with col2:
    if st.button("📋 导出对话", use_container_width=True):
        if st.session_state.chat_history:
            export_text = "\n\n".join([
                f"**{'用户' if m['role']=='user' else '助手'}**: {m['content']}"
                for m in st.session_state.chat_history
            ])
            st.download_button(
                "下载对话记录",
                export_text,
                "conversation.md",
                "text/markdown",
                use_container_width=True
            )

with col3:
    st.caption(f"已对话 {st.session_state.message_count} 轮 | 文档 {len(st.session_state.uploaded_files)} 个")
