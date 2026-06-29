# SmartDoc — 智能文档问答 Agent 🤖

基于 **LangGraph + DeepSeek + ChromaDB** 构建的文档问答智能体：上传文档，像聊天一样向文档提问，回答自动标注来源以缓解幻觉。提供 **Streamlit 界面**与 **FastAPI 接口**两种使用方式，并支持 **Docker 一键部署**。

> **项目定位**：这是一个聚焦 **RAG / Agent 工程化与质量评测** 的学习与作品集项目，目标是把"大模型应用如何落地"讲清楚、做扎实，而非与 Dify、RAGFlow 等成熟平台比拼功能广度。代码精简、可读、一条命令可运行。

---

## ✨ 功能特性

| 功能 | 说明 |
|---|---|
| 📤 文档上传 | 支持 txt / md / pdf / docx，自动解析 → **句子感知切片** → 向量化入库 |
| 🔍 RAG 知识库问答 | 基于文档内容回答，**标注来源**，并按相似度阈值过滤噪声片段 |
| 🔀 智能意图路由 | 自动判别 普通问答 / RAG 问答 / 工具调用，分流到不同处理分支 |
| 💬 多轮对话 | 维护最近多轮上下文，支持连续追问 |
| 💡 主动追问 | RAG 回答后自动生成后续问题，引导深入 |
| 🎯 两阶段检索 + 重排 | 向量召回候选 → **bge-reranker 重排**精选 top-K，提升上下文精确度 |
| 🧮 安全计算器 | 基于 AST 安全求值（非 `eval`），杜绝任意代码执行 |
| 📊 质量评测 | 接入 **Ragas**（忠实度/答案相关性/上下文精确率·召回率），支持重排开/关 A/B 对比 |
| 👥 多用户会话 | 按 `session_id` 隔离对话记忆，多人使用互不串话 |
| 🌐 REST API | FastAPI 接口 + 自动交互文档（`/docs`），前后端分离 |
| 🐳 容器化 | Dockerfile + docker-compose，一条命令部署，数据持久化 |

---

## 🧱 技术栈

| 层 | 选型 |
|---|---|
| 工作流编排 | **LangGraph**（StateGraph 状态图 + 条件路由） |
| 大语言模型 | **DeepSeek Chat**（`deepseek-chat`） |
| 向量模型 | **BAAI/bge-small-zh-v1.5**（中文向量化） |
| 向量数据库 | **ChromaDB**（HNSW 索引 + 余弦距离，本地持久化） |
| 接口服务 | **FastAPI** + Uvicorn |
| 交互界面 | **Streamlit** |
| 部署 | **Docker** / docker-compose |

---

## 🏗️ 架构

```
        ┌─────────────┐        ┌─────────────┐
        │ Streamlit UI│        │  FastAPI    │   ← 两种入口
        └──────┬──────┘        └──────┬──────┘
               └──────────┬───────────┘
                          ▼
        ┌──────────────────────────────────────────────┐
        │              LangGraph 工作流                  │
        │                                                │
        │  ① 加载历史 → ② 意图识别 ─┬─ ③a 普通问答 ─┐    │
        │                          ├─ ③b RAG 检索 ─┤    │
        │                          └─ ③c 工具调用 ─┘    │
        │                                  ▼             │
        │  ④ 构建提示词(注入上下文) → ⑤ 生成回答          │
        │           → ⑥ 主动追问 → ⑦ 保存历史            │
        └───────┬──────────────┬───────────────┬────────┘
                ▼              ▼               ▼
          ┌──────────┐  ┌──────────┐   ┌──────────────┐
          │ DeepSeek │  │ ChromaDB │   │ Conversation │
          │   LLM    │  │ 向量库    │   │   Memory     │
          └──────────┘  └──────────┘   └──────────────┘
```

RAG 检索链路：文档 → 解析 → **切片(chunk_size=500, overlap=100)** → bge 向量化 → 存入 Chroma（原文与向量一起存）。提问时：问题向量化 → HNSW 近邻 + 余弦距离 → 取回 Top-K 原文 →（阈值过滤）→ 在「构建提示词」节点注入到 LLM 上下文。

---

## 🚀 快速开始

### 方式一：本地运行

```bash
# 1. 克隆并进入项目
git clone <your-repo-url>
cd smartdoc_agent/agent_program

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置密钥（从模板复制，再填入你自己的 key）
cp .env.example .env
#   编辑 .env，写入 DEEPSEEK_API_KEY=你的密钥

# 4a. 启动 Web 界面
streamlit run app.py            # 访问 http://localhost:8501

# 4b. 或启动 REST API
uvicorn server:app --reload --port 8000   # 文档 http://127.0.0.1:8000/docs
```

### 方式二：Docker 一键部署

```bash
cd smartdoc_agent/agent_program
cp .env.example .env            # 填入 DEEPSEEK_API_KEY
docker compose up --build       # 启动后访问 http://127.0.0.1:8000/docs
```

> 首次构建较慢（含 torch 等重依赖），首次启动会下载 bge 向量模型（约一百多 MB），属正常现象。

---

## 🌐 API 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查（探活） |
| POST | `/chat` | 问答，body：`{"question": "..."}`，返回 `answer / intent / proactive_question` |
| POST | `/documents` | 上传文档（pdf/txt/docx/md），自动切片入库 |
| GET | `/stats` | 知识库切片统计 |

示例：

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "LangGraph 和 LangChain 有什么区别？"}'
```

---

## 🧠 核心 AI 技术

- **RAG（检索增强生成）**：文档切片 → bge 向量化 → ChromaDB 余弦检索 Top-K → 注入上下文，让模型基于文档回答；提示词层面强约束"无据则答未找到"，检索层面加相似度阈值，双重缓解幻觉。
- **意图识别**：用 LLM 对问题三分类（普通/RAG/工具），低温度（temperature=0）+ 鲁棒解析提高稳定性，非法结果兜底为"普通问答"。
- **LangGraph 工作流**：StateGraph 编排 加载历史→意图识别→分支→构建提示词→生成→追问→存历史；三分支汇聚到统一生成节点，逻辑只写一遍。
- **对话记忆**：维护最近多轮上下文，超长自动裁剪。
- **工具调用**：LLM 解析数学表达式 → **AST 安全求值** → 自然语言解释结果。

---

## 📊 质量评测

`evaluation/eval.py` 提供统一的自动化评测入口，分两段：

- **检索消融实验**：基于 LongBench 中文段落检索子集(passage_retrieval_zh)，对比 C0-C4 五种配置，用 **Hit@5 / MRR@5** 量化混合检索、重排、查询改写三项技术各自的独立贡献。任务是用一段摘要从长文的 30 个段落中定位原段落，所有样本段落汇入同一库形成跨样本干扰，目标段落要在上千段落中被精准定位，评分更贴近真实、不再虚高。
- **Ragas 答案质量评测**：用 Ragas 标准四指标（**忠实度 / 答案相关性 / 上下文精确率 / 召回率**）评估最终答案质量，并做"基线(全关) vs 全开管线"A/B 对比，回答整套优化方案对答案质量的整体提升幅度。

```bash
python evaluation/eval.py                  # 两段都跑
python evaluation/eval.py --retrieval-only  # 只跑检索消融
python evaluation/eval.py --ragas-only      # 只跑 Ragas 答案质量
```

---

## 🔒 工程化与安全

- **密钥外置**：通过 `.env` / 环境变量读取，绝不硬编码；`.env` 已被 `.gitignore` 排除。
- **安全计算器**：用 `ast` 解析替代 `eval()`，杜绝任意代码执行。
- **真切片入库**：上传文档经句子感知切片后入库，避免整篇当单一片段。
- **检索阈值**：过滤明显不相关片段，减少噪声注入。
- **数据持久化**：Chroma 通过挂载卷持久化，容器重建数据不丢。

---

## 📁 项目结构

```
agent_program/
├── app.py                 # Streamlit Web 界面
├── server.py              # FastAPI REST 接口
├── config.py              # 从环境变量读取配置
├── requirements.txt
├── Dockerfile             # 容器镜像构建
├── docker-compose.yml     # 一键部署编排
├── .env.example           # 环境变量模板
├── agent/
│   ├── workflow.py        # LangGraph 工作流编排
│   ├── tools.py           # 工具（安全计算器等）
│   ├── prompts.py         # 提示词模板
│   └── memory.py          # 对话记忆
├── knowledge/
│   ├── vectorstore.py     # ChromaDB 向量存储与检索
│   └── loader.py          # 文档加载与句子感知切片
├── evaluation/            # 自动化质量评测
└── scripts/               # 知识库初始化等脚本
```

---

## 🗺️ Roadmap（已知限制与计划）

- [x] `/chat` 增加 `session_id`，支持多用户独立会话记忆（已完成）
- [x] 评测接入 **Ragas**：忠实度 / 答案相关性 / 上下文精确率 / 召回率四指标（已完成，见 `evaluation/eval.py`）
- [x] 检索增强：**两阶段检索 + 重排（bge-reranker）**，并用 Ragas 做基线 vs 全开管线 A/B 对比（已完成）
- [x] 检索消融实验：LongBench 长文档 + C0-C4 五配置，量化混合检索/重排/查询改写各自贡献（已完成，见 `evaluation/eval.py`）
- [ ] 会话记忆改为 Redis 等带过期时间的存储（当前为内存字典）
- [ ] 混合检索（向量 + 关键词 BM25）
- [ ] 接入可观测（LangSmith）与结构化日志
- [ ] 支持更多模型供应商（Qwen / OpenAI 等）可配置切换

---

## 📝 许可

本项目用于学习与研究，欢迎参考与交流。
