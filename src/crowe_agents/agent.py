"""Core Agent implementation for CroweAgents."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from crowe_agents.llm import LLMProvider, LLMResponse, Message, Role
from crowe_agents.memory import ConversationMemory, Memory
from crowe_agents.tools import Tool, ToolRegistry, ToolResult


@dataclass
class AgentConfig:
    """Configuration for an Agent.

    Attributes:
        name: Name of the agent.
        description: Description of what the agent does.
        system_prompt: System prompt that defines agent behavior.
        temperature: LLM temperature for generation.
        max_tokens: Maximum tokens for LLM response.
        max_iterations: Maximum tool-use iterations per run.
    """

    name: str = "Agent"
    description: str = "A helpful AI agent"
    system_prompt: str = "You are a helpful AI assistant."
    temperature: float = 0.7
    max_tokens: int | None = None
    max_iterations: int = 10


@dataclass
class AgentResponse:
    """Response from an agent run.

    Attributes:
        content: The final text response.
        tool_calls: List of tool calls made during the run.
        iterations: Number of iterations taken.
        messages: All messages in the conversation.
    """

    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    iterations: int = 0
    messages: list[Message] = field(default_factory=list)


class Agent:
    """An AI agent that can use tools and maintain conversation context.

    The Agent class provides a simple but powerful interface for creating
    AI agents that can:
    - Engage in multi-turn conversations
    - Use tools to accomplish tasks
    - Maintain memory of past interactions

    Example:
        ```python
        from crowe_agents import Agent, AgentConfig, tool

        @tool(name="greet", description="Greet someone by name")
        def greet(name: str) -> str:
            return f"Hello, {name}!"

        agent = Agent(
            llm=my_llm_provider,
            config=AgentConfig(
                name="Greeter",
                system_prompt="You are a friendly greeter."
            ),
            tools=[greet],
        )

        response = await agent.run("Say hello to Alice")
        print(response.content)
        ```
    """

    def __init__(
        self,
        llm: LLMProvider,
        config: AgentConfig | None = None,
        tools: list[Tool] | None = None,
        memory: Memory | None = None,
    ) -> None:
        """Initialize an Agent.

        Args:
            llm: The LLM provider to use for generation.
            config: Agent configuration. Defaults to AgentConfig().
            tools: Optional list of tools the agent can use.
            memory: Optional memory system. Defaults to ConversationMemory.
        """
        self.llm = llm
        self.config = config or AgentConfig()
        self.memory = memory or ConversationMemory()

        # Set system message in memory
        if hasattr(self.memory, "set_system_message"):
            self.memory.set_system_message(self.config.system_prompt)

        # Set up tool registry
        self._tool_registry = ToolRegistry()
        if tools:
            for tool in tools:
                self._tool_registry.register(tool)

    @property
    def name(self) -> str:
        """Get the agent's name."""
        return self.config.name

    @property
    def tools(self) -> list[Tool]:
        """Get the list of available tools."""
        return self._tool_registry.list_tools()

    def add_tool(self, tool: Tool) -> None:
        """Add a tool to the agent.

        Args:
            tool: The tool to add.
        """
        self._tool_registry.register(tool)

    def remove_tool(self, name: str) -> bool:
        """Remove a tool from the agent.

        Args:
            name: Name of the tool to remove.

        Returns:
            True if tool was removed, False if not found.
        """
        if self._tool_registry.get(name):
            del self._tool_registry._tools[name]
            return True
        return False

    async def run(self, user_input: str) -> AgentResponse:
        """Run the agent with user input.

        This method handles the full agent loop:
        1. Add user message to memory
        2. Generate LLM response
        3. If tool calls, execute them and continue
        4. Return final response

        Args:
            user_input: The user's input message.

        Returns:
            AgentResponse containing the final response and metadata.
        """
        # Add user message to memory
        self.memory.add(Message.user(user_input))

        all_tool_calls: list[dict[str, Any]] = []
        iterations = 0

        while iterations < self.config.max_iterations:
            iterations += 1

            # Get context and generate response
            context = self.memory.get_context()
            tool_schemas = self._tool_registry.to_openai_schemas() or None

            response = await self.llm.generate(
                messages=context,
                tools=tool_schemas,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )

            # If no tool calls, we're done
            if not response.tool_calls:
                assistant_message = Message.assistant(response.content)
                self.memory.add(assistant_message)
                return AgentResponse(
                    content=response.content,
                    tool_calls=all_tool_calls,
                    iterations=iterations,
                    messages=self.memory.get_messages(),
                )

            # Process tool calls
            assistant_message = Message(
                role=Role.ASSISTANT,
                content=response.content or "",
                tool_calls=response.tool_calls,
            )
            self.memory.add(assistant_message)

            for tool_call in response.tool_calls:
                all_tool_calls.append(tool_call)
                tool_result = await self._execute_tool_call(tool_call)

                # Add tool result to memory
                tool_message = Message(
                    role=Role.TOOL,
                    content=tool_result.to_string(),
                    tool_call_id=tool_call.get("id", ""),
                    name=tool_call.get("function", {}).get("name", ""),
                )
                self.memory.add(tool_message)

        # Max iterations reached
        return AgentResponse(
            content="Maximum iterations reached.",
            tool_calls=all_tool_calls,
            iterations=iterations,
            messages=self.memory.get_messages(),
        )

    async def _execute_tool_call(self, tool_call: dict[str, Any]) -> ToolResult:
        """Execute a single tool call.

        Args:
            tool_call: The tool call specification from the LLM.

        Returns:
            ToolResult from the execution.
        """
        function_info = tool_call.get("function", {})
        tool_name = function_info.get("name", "")
        arguments_str = function_info.get("arguments", "{}")

        try:
            arguments = json.loads(arguments_str)
        except json.JSONDecodeError:
            return ToolResult(
                success=False,
                output=None,
                error=f"Invalid JSON arguments: {arguments_str}",
            )

        tool = self._tool_registry.get(tool_name)
        if not tool:
            return ToolResult(
                success=False,
                output=None,
                error=f"Tool not found: {tool_name}",
            )

        return await tool.execute(**arguments)

    def clear_memory(self) -> None:
        """Clear the agent's memory."""
        self.memory.clear()
        # Re-set system message
        if hasattr(self.memory, "set_system_message"):
            self.memory.set_system_message(self.config.system_prompt)

    def get_conversation_history(self) -> list[Message]:
        """Get the conversation history.

        Returns:
            List of messages in the conversation.
        """
        return self.memory.get_messages()


class ReActAgent(Agent):
    """Agent that uses ReAct (Reasoning and Acting) prompting.

    This agent explicitly reasons about each step before taking action,
    making its decision process more transparent and debuggable.
    """

    REACT_SYSTEM_PROMPT = """You are an AI assistant that follows the ReAct framework.
For each step, you should:
1. THOUGHT: Think about what you need to do
2. ACTION: Decide what action to take (use a tool or respond)
3. OBSERVATION: Observe the result

When you have enough information to answer, provide your final response.
Always think step by step and explain your reasoning."""

    def __init__(
        self,
        llm: LLMProvider,
        config: AgentConfig | None = None,
        tools: list[Tool] | None = None,
        memory: Memory | None = None,
    ) -> None:
        """Initialize a ReAct Agent."""
        if config is None:
            config = AgentConfig()

        # Enhance system prompt with ReAct framework
        config.system_prompt = f"{self.REACT_SYSTEM_PROMPT}\n\n{config.system_prompt}"

        super().__init__(llm=llm, config=config, tools=tools, memory=memory)
