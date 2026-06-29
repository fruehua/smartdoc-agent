#把文本变成向量存进Chroma数据库，支持检索
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer


class VectorStore:
    #设置向量数据库存在电脑上的文件夹，存在当前目录下的 chroma_db 文件夹里
    def __init__(self, persist_dir="./chroma_db"):
        """初始化:加载向量模型,链接Chroma数据库"""
        print("正在初始化向量存储...")
        #加载向量模型，使用BAAI/bge-small-zh-v1.5模型
        self.embed_model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
        #连接一个保存在本地硬盘的向量数据库
        self.client = PersistentClient(path=persist_dir)
        #向量检索的相似度计算方式选用余弦相似度
        self.collection = self.client.get_or_create_collection(
            name="samrt_agent_docs",
            metadata={"hnsw:space": "cosine"})
        print("向量存储初始化完成")

    #把切好的文档片段，批量存进向量数据库
    def add_documents(self, chunks, source_name="文档"):
        """
        添加文本块到向量数据库。
        重传即替换：先删掉同名来源的旧切片，再写入新切片，
        这样更新单个文档时无需清空全库，也不会残留孤儿切片。
        """
        # 先删除该来源已有的切片（不存在则无影响），实现覆盖更新
        self.collection.delete(where={"source": source_name})
        #给每一段文本生成唯一 ID
        ids = [f"{source_name}_{i}" for i in range(len(chunks))]
        #给每一段文本生成元数据（来自哪个文档的第几个片段）
        metadatas = [{"source": source_name, "chunk_index": i} for i in range(len(chunks))]
        #用向量模型把文字转成一串向量，再转成列表格式
        embeddings = self.embed_model.encode(chunks).tolist()
        #调用向量数据库的集合，执行添加数据操作
        self.collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )
        print(f"已存入{len(chunks)}个文档切片")

    def list_sources(self) -> list:
        """列出知识库里所有不同的文档来源名"""
        if self.collection.count() == 0:
            return []
        data = self.collection.get(include=["metadatas"])
        return sorted({m["source"] for m in data["metadatas"]})

    def get_document(self, source: str) -> str:
        """取出某个来源的全部切片，按 chunk_index 还原顺序拼成全文"""
        data = self.collection.get(
            where={"source": source}, include=["documents", "metadatas"]
        )
        if not data["documents"]:
            return ""
        pairs = sorted(
            zip(data["documents"], data["metadatas"]),
            key=lambda x: x[1].get("chunk_index", 0),
        )
        return "\n".join(doc for doc, _ in pairs)

    def clear(self):
        """清空知识库：删除集合内所有切片（删掉集合再重建同名空集合）"""
        self.client.delete_collection(name="samrt_agent_docs")
        self.collection = self.client.get_or_create_collection(
            name="samrt_agent_docs",
            metadata={"hnsw:space": "cosine"})
        print("知识库已清空")

    def search(self, query, top_k=5, max_distance=None):
        """
        根据查询语句,返回最相关的文本块。
        score 是余弦距离：越小越相关（0 最相关）。
        max_distance: 可选阈值，过滤掉距离大于它的明显不相关片段（None 表示不过滤）。
        """
        #把查询语句转成向量
        query_embedding = self.embed_model.encode([query]).tolist()
        #如果集合是空的，直接返回空列表，避免后续越界
        if self.collection.count() == 0:
            return []
        #调用向量数据库的集合，执行查询操作，返回最相关的文本块和它们的元数据
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
        )
        docs = []
        #把查询结果里的文本块、来源和相似度分数，整理成一个列表返回
        for i in range(len(results["documents"][0])):
            score = results["distances"][0][i]
            #阈值过滤：距离太大说明不相关，丢弃
            if max_distance is not None and score > max_distance:
                continue
            docs.append({
                "content": results["documents"][0][i],
                "source": results["metadatas"][0][i]["source"],
                "score": score
            })
        return docs