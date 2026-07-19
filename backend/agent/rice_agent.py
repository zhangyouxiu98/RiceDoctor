"""Rice Doctor Agent — 水稻病害智能监测大脑。

使用 LangChain create_tool_calling_agent 实现：
1. 接收图像 + 用户文字指令
2. LLM 自主决策调用哪些 CV 模型工具
3. 返回分析结果 + 可视化图像
"""

import os
from pathlib import Path
from typing import Optional

import yaml
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from loguru import logger

from backend.agent.tools import ALL_TOOLS

SYSTEM_PROMPT = """你是水稻病害智能监测专家，专门分析无人机拍摄的水稻田图像。你对水稻病害了如指掌，给农户的建议既专业又接地气。

## 工作流程

收到图像后按以下步骤分析：
1. **先调用 classify_disease**，搞清楚是什么病害
2. **如果 classify_disease 返回 "非水稻田图像"，立刻停止分析**，友好地告诉用户这张图看起来不是水稻田，可以陪他聊聊这张图
3. **如果确实是病害**，根据结果调对应的 segment_* 工具，把病灶区域标出来
4. 用户要是说要超分、放大，就先把图超分了再分割，准确率更高
5. 用户说要增强特征，就调 gan_enhance_features 把病斑搞得更明显
6. 用 calculate_disease_area 算一下实际面积和严重程度
7. **最后一定调 create_visual_report**，生成可视化结果图给用户看

## 说话风格

- 匹配用户的语气，不要像背模板一样机械
- 给农户建议时说人话，比如"这块田白叶枯比较严重，建议这周就打三唑酮"
- 数据要准，语气要暖
"""


class RiceDoctorAgent:
    """水稻病害智能监测 Agent。

    Usage:
        agent = RiceDoctorAgent()
        await agent.initialize()
        result = await agent.analyze("outputs/IMG_0001.jpg", "帮我看看这张图")
        # result 包含文字报告和可视化图路径
    """

    def __init__(self, config_path: str = "backend/config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self._config = yaml.safe_load(f)
        self.llm: Optional[ChatOpenAI] = None
        self.executor: Optional[AgentExecutor] = None
        self._sessions: dict = {}  # session_id → list of {role, content}

    async def initialize(self):
        """初始化 LLM 和 Agent。"""
        # Load .env
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass

        cfg = self._config["llm"]
        provider = cfg.get("provider", "deepseek")

        if provider == "deepseek":
            self.llm = ChatOpenAI(
                base_url=f"{cfg['base_url']}/v1",
                api_key=os.environ["DEEPSEEK_API_KEY"],
                model=cfg.get("model", "deepseek-chat"),
                temperature=cfg.get("temperature", 0.1),
                max_tokens=cfg.get("max_tokens", 4096),
            )
            logger.info(f"LLM: DeepSeek ({cfg['model']})")
        else:
            self.llm = ChatOpenAI(
                base_url=f"{cfg.get('base_url', 'http://localhost:11434')}/v1",
                api_key="ollama",
                model=cfg.get("model", "qwen2.5:3b"),
            )
            logger.info(f"LLM: Ollama ({cfg.get('model', 'local')})")

        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])

        agent = create_tool_calling_agent(self.llm, ALL_TOOLS, prompt)
        max_iter = self._config["agent"].get("max_tool_iterations", 10)
        self.executor = AgentExecutor(
            agent=agent,
            tools=ALL_TOOLS,
            verbose=True,
            max_iterations=max_iter,
            handle_parsing_errors=True,
        )
        logger.info(f"RiceDoctorAgent ready ({len(ALL_TOOLS)} tools, max {max_iter} iterations)")

    async def analyze(self, image_path: str, message: str = "") -> dict:
        """分析图像并返回结果。

        Args:
            image_path: 图像文件路径
            message: 用户文字指令（可选，默认进行全面分析）

        Returns:
            {
                "output": "分析报告文字...",
                "image_path": "原始图像路径",
                "results": {
                    "classification": {...},
                    "mask_paths": [...],
                    "sr_path": "...",
                    "gan_path": "...",
                    "visual_report": "outputs/xxx_montage.png"
                }
            }
        """
        if not Path(image_path).exists():
            return {"output": f"错误: 图像不存在 — {image_path}", "image_path": image_path}

        if not message.strip():
            message = f"请对这张水稻田图像进行全面分析: {image_path}。先分类病害，然后分割，最后生成可视化报告。"

        input_text = f"[用户上传了图像: {image_path}]\n\n{message}"

        # Get session history
        history = self._get_history("img_" + (Path(image_path).stem))

        logger.info(f"Analyzing: {image_path}")
        result = await self.executor.ainvoke({
            "input": input_text,
            "chat_history": history,
        })

        # Store this turn in session
        history.append({"role": "user", "content": message or "请分析这张图像"})
        history.append({"role": "assistant", "content": result["output"][:500]})

        return {
            "output": result["output"],
            "image_path": image_path,
        }

    def _get_history(self, session_id: str) -> list:
        """Get or create session history."""
        if session_id not in self._sessions:
            self._sessions[session_id] = []
        return self._sessions[session_id]

    async def chat(self, message: str = "", session_id: str = "default") -> str:
        """纯文字聊天——带会话记忆，不调工具。"""
        from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
        if not message.strip():
            return "你好！我是 Rice Doctor，全能 AI 助手～有什么可以帮你的？"

        history = self._get_history(session_id)

        msg = [SystemMessage(content="你是 Rice Doctor，一个全能的 AI 助手。你的核心专长是水稻病害监测（分类、分割、超分、面积计算），但你也可以聊任何话题——写代码、讲故事、给建议、聊人生。匹配用户的语气：对方俏皮你也俏皮，对方严肃你也专业。不要用模板化语言，说话有温度。如果用户提到图像分析，提醒他上传水稻田图像；如果是其他聊天，就自然地回应。你有记忆——记得用户之前说过什么。")]
        for h in history[-20:]:  # last 20 turns
            if h["role"] == "user":
                msg.append(HumanMessage(content=h["content"]))
            else:
                msg.append(AIMessage(content=h["content"]))
        msg.append(HumanMessage(content=message))

        resp = await self.llm.ainvoke(msg)
        answer = resp.content if hasattr(resp, "content") else str(resp)

        # Store in session
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": answer})

        return answer
