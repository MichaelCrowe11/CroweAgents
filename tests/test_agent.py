"""Tests for the Agent class."""

import pytest

from crowe_agents import Agent, AgentConfig, tool
from crowe_agents.llm import MockLLMProvider


@tool(name="echo", description="Echo back the input")
def echo(message: str) -> str:
    """Echo the message back."""
    return f"Echo: {message}"


@pytest.fixture
def mock_llm() -> MockLLMProvider:
    """Create a mock LLM provider."""
    return MockLLMProvider(responses=["Hello! I'm here to help."])


@pytest.fixture
def agent(mock_llm: MockLLMProvider) -> Agent:
    """Create a test agent."""
    config = AgentConfig(
        name="TestAgent",
        system_prompt="You are a test agent.",
    )
    return Agent(llm=mock_llm, config=config, tools=[echo])


class TestAgent:
    """Tests for Agent class."""

    async def test_agent_creation(self, agent: Agent) -> None:
        """Test that agent is created correctly."""
        assert agent.name == "TestAgent"
        assert len(agent.tools) == 1
        assert agent.tools[0].name == "echo"

    async def test_agent_run(self, agent: Agent) -> None:
        """Test running the agent."""
        response = await agent.run("Hello!")
        assert response.content == "Hello! I'm here to help."
        assert response.iterations == 1

    async def test_agent_conversation_memory(self, agent: Agent) -> None:
        """Test that agent maintains conversation memory."""
        await agent.run("First message")
        await agent.run("Second message")

        history = agent.get_conversation_history()
        # Should have: user, assistant, user, assistant
        assert len(history) == 4

    async def test_agent_clear_memory(self, agent: Agent) -> None:
        """Test clearing agent memory."""
        await agent.run("Hello!")
        agent.clear_memory()

        history = agent.get_conversation_history()
        assert len(history) == 0

    async def test_agent_add_tool(self, agent: Agent) -> None:
        """Test adding a tool to the agent."""

        @tool(name="new_tool", description="A new tool")
        def new_tool(x: int) -> int:
            return x * 2

        agent.add_tool(new_tool)
        assert len(agent.tools) == 2

    async def test_agent_remove_tool(self, agent: Agent) -> None:
        """Test removing a tool from the agent."""
        removed = agent.remove_tool("echo")
        assert removed is True
        assert len(agent.tools) == 0

        # Try to remove non-existent tool
        removed = agent.remove_tool("nonexistent")
        assert removed is False


class TestAgentConfig:
    """Tests for AgentConfig."""

    def test_default_config(self) -> None:
        """Test default configuration values."""
        config = AgentConfig()
        assert config.name == "Agent"
        assert config.temperature == 0.7
        assert config.max_iterations == 10

    def test_custom_config(self) -> None:
        """Test custom configuration."""
        config = AgentConfig(
            name="CustomAgent",
            description="A custom agent",
            temperature=0.5,
            max_iterations=5,
        )
        assert config.name == "CustomAgent"
        assert config.temperature == 0.5
        assert config.max_iterations == 5
