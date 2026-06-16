# ① 基础镜像：一个already装好 Python 3.11 的精简版 Linux
FROM python:3.11-slim

# ② 容器内部的工作目录（后面的命令都在这个目录下执行）
WORKDIR /app

# ③ 两个常用环境变量：不生成 .pyc 文件；日志实时输出（方便看 log）
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# ④ 先只把依赖清单拷进去（关键技巧：利用缓存）
COPY requirements.txt .

# ⑤ 安装依赖。--no-cache-dir 让镜像更小
RUN pip install --no-cache-dir -r requirements.txt

# ⑥ 再把项目代码全部拷进容器
COPY . .

# ⑦ 声明这个服务用 8000 端口（文档作用，提醒别人）
EXPOSE 8000

# ⑧ 容器启动时执行的命令：用 uvicorn 跑 FastAPI
#    --host 0.0.0.0 很关键：让容器外部也能访问到服务
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
