#!/usr/bin/env python3
"""
初始化知识库脚本
将 teacher-data 中的教学数据加载到向量数据库
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
from pathlib import Path
from knowledge.vectorstore import VectorStore


def load_json_file(filepath: Path) -> dict:
    """加载 JSON 文件"""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"加载文件失败 {filepath}: {e}")
        return None


def extract_content(data: dict) -> str:
    """从 JSON 数据中提取文本内容"""
    # 优先使用 html 字段
    content = data.get("html", "")
    if content:
        # 简单的 HTML 标签清理
        import re
        content = re.sub(r'<[^>]+>', ' ', content)
        content = re.sub(r'\s+', ' ', content).strip()
    return content


def init_knowledge_base(data_dir: str = "./data/teacher-data/agi-ta"):
    """
    初始化知识库
    """
    data_path = Path(data_dir)
    
    if not data_path.exists():
        print(f"数据目录不存在: {data_path}")
        return
    
    print("初始化向量数据库...")
    vector_store = VectorStore()
    
    total_files = 0
    total_chunks = 0
    
    # 遍历所有子目录
    for category_dir in data_path.iterdir():
        if not category_dir.is_dir():
            continue
        
        category_name = category_dir.name
        print(f"\n处理分类: {category_name}")
        
        # 遍历子目录中的文件
        for file_path in category_dir.rglob("*.json"):
            data = load_json_file(file_path)
            if not data:
                continue
            
            content = extract_content(data)
            title = data.get("title", file_path.stem)
            url = data.get("url", "")
            
            if not content or len(content) < 50:
                continue
            
            # 简单的文本分块
            chunk_size = 1000
            chunks = []
            
            for i in range(0, len(content), chunk_size):
                chunk = content[i:i+chunk_size]
                # 简单的句子边界处理
                if i + chunk_size < len(content):
                    last_period = chunk.rfind("。")
                    if last_period > chunk_size // 2:
                        chunk = chunk[:last_period + 1]
                        i = i + last_period + 1 - chunk_size + chunk_size
                
                if chunk.strip():
                    chunks.append(chunk.strip())
            
            if chunks:
                # 添加到向量数据库
                source_name = f"{category_name}/{file_path.stem}"
                vector_store.add_documents(chunks, source_name=source_name)
                total_files += 1
                total_chunks += len(chunks)
                print(f"  ✅ {file_path.name}: {len(chunks)} 个切片")
    
    print(f"\n{'='*60}")
    print(f"知识库初始化完成!")
    print(f"总计处理文件: {total_files}")
    print(f"总计切片数: {total_chunks}")
    print(f"{'='*60}")


if __name__ == "__main__":
    # 切换到项目根目录
    script_dir = Path(__file__).parent
    os.chdir(script_dir.parent)
    
    print("SmartDoc 知识库初始化工具")
    print("="*60)
    init_knowledge_base()
