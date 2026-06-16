from pydoc import text
from pypdf import PdfReader
from docx import Document

#加载PDF文件
def load_pdf_file(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        content = page.extract_text()
        if content:
            text += content + "\n"
    return text

#加载txt文件
def load_txt_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    return text
#加载docx文件
def load_docx_file(file_path):
    doc = Document(file_path)
    text = ""
    for para in doc.paragraphs:
        if para.text.strip():
            text += para.text + "\n"
    return text

#根据文件类型加载文件
def load_file(file_path):
    if file_path.endswith(".pdf"):
        return load_pdf_file(file_path)
    elif file_path.endswith(".txt"):
        return load_txt_file(file_path)
    elif file_path.endswith(".docx"):
        return load_docx_file(file_path)
    else:
        raise ValueError(f"不支持的文件类型: {file_path}")
    return text

#切割文本（句子感知：尽量在句末标点处断开，避免把一句话切两半）
def split_text(text, chunk_size=500, chunk_overlap=100):
    text = (text or "").strip()
    if not text:
        return []

    boundaries = "。！？\n.!?；;"
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        # 还没到结尾时，尝试把切点挪到最近的句末标点
        if end < n:
            window = text[start:end]
            cut = max((window.rfind(b) for b in boundaries), default=-1)
            if cut > chunk_size * 0.5:  # 切点不能太靠前，否则片段过碎
                end = start + cut + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = end - chunk_overlap  # 回退 overlap，保留上下文衔接
    return chunks