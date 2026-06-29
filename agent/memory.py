# agent/memory.py
"""
对话记忆管理模块
管理多轮对话的上下文，自动裁剪过长的历史
"""

class ConversationMemory:
    """保留最近n轮对话"""
    
    def __init__(self, max_history=10):
        self.max_history = max_history  # 保留10轮对话
        self.history = []

    def add_message(self, role: str, content: str):
        """记录一条消息（role: "user" 或 "assistant"）"""
        self.history.append({"role": role, "content": content})

    def get_history(self) -> list:
        """获取当前的对话历史"""
        return self.history.copy()

    def clear(self):
        """清空对话"""
        self.history = []

    def trim_history(self, max_turns: int = None):
        """超过最大历史长度时，删除最早的对话"""
        if max_turns:
            self.max_history = max_turns
        if len(self.history) > self.max_history * 2:  # 每轮对话包含用户和助手两条消息
            self.history = self.history[-self.max_history * 2:]
    
    @staticmethod
    def format_history(history: list = None) -> str:
        """
        把对话历史格式化成可读的字符串，传给大模型。
        设为静态方法：只依赖传入的 history，不依赖某个具体实例，
        这样在多会话场景下任何地方都能直接调用。
        """
        if not history:
            return "暂无对话历史"

        formatted = []
        for msg in history:
            role_name = "用户" if msg["role"] == "user" else "助手"
            formatted.append(f"{role_name}: {msg['content']}")

        return "\n".join(formatted)