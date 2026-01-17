"""CroweAgents - A lightweight, extensible AI agent framework."""

from crowe_agents.agent import Agent, AgentConfig
from crowe_agents.memory import Memory, ConversationMemory
from crowe_agents.tools import Tool, ToolResult, tool
from crowe_agents.llm import LLMProvider, Message, Role

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "AgentConfig",
    "Memory",
    "ConversationMemory",
    "Tool",
    "ToolResult",
    "tool",
    "LLMProvider",
    "Message",
    "Role",
]
