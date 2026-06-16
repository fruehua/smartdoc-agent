import os

# 优先从 .env 文件加载环境变量（本地开发用）；没装 python-dotenv 也能正常跑
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# 绝不把密钥写死在代码里：从环境变量读取
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

if not DEEPSEEK_API_KEY:
    raise RuntimeError(
        "未检测到 DEEPSEEK_API_KEY。请在项目根目录创建 .env 文件并写入：\n"
        "DEEPSEEK_API_KEY=你的新密钥\n"
        "（可参考 .env.example）"
    )
