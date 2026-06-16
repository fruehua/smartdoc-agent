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
    
    def add_user(self, message):
        """记录用户的话"""
        self.history.append({"role": "user", "content": message})
        self._trim()
    
    def add_assistant(self, message):
        """记录agent的回复"""
        self.history.append({"role": "assistant", "content": message})
        self._trim()
    
    def get_history(self) -> list:
        """获取当前的对话历史"""
        return self.history.copy()
    
    def clear(self):
        """清空对话"""
        self.history = []
    
    def _trim(self):
        """超过最大历史长度时，删除最早的对话"""
        if len(self.history) > self.max_history * 2:  # 每轮对话包含用户和助手两条消息
            self.history = self.history[-self.max_history * 2:]
    
    # ==========================================
    # 下面是新增的，兼容 workflow 调用的方法
    # ==========================================
    
    def add_message(self, role: str, content: str):
        """
        兼容 workflow 的调用方式，内部调用 add_user/add_assistant
        """
        if role == "user":
            self.add_user(content)
        else:
            self.add_assistant(content)
    
    def trim_history(self, max_turns: int = None):
        """
        兼容 workflow 的调用方式，内部调用 _trim
        """
        if max_turns:
            self.max_history = max_turns
        self._trim()
    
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