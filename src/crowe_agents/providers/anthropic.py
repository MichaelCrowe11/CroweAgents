"""Anthropic LLM provider implementation."""

import json
from typing import Any

from crowe_agents.llm import LLMProvider, LLMResponse, Message, Role


class AnthropicProvider(LLMProvider):
    """Anthropic API provider for CroweAgents.

    Requires the anthropic package to be installed:
        pip install crowe-agents[anthropic]

    Example:
        ```python
        from crowe_agents.providers import AnthropicProvider

        provider = AnthropicProvider(
            api_key="sk-ant-...",
            model="claude-sonnet-4-20250514",
        )
        ```
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-sonnet-4-20250514",
    ) -> None:
        """Initialize the Anthropic provider.

        Args:
            api_key: Anthropic API key. If not provided, uses ANTHROPIC_API_KEY env var.
            model: Model to use (default: claude-sonnet-4-20250514).
        """
        try:
            from anthropic import AsyncAnthropic
        except ImportError:
            raise ImportError(
                "Anthropic package not installed. "
                "Install with: pip install crowe-agents[anthropic]"
            )

        self._model = model
        self._client = AsyncAnthropic(api_key=api_key)

    async def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate a response using Anthropic's API.

        Args:
            messages: List of messages in the conversation.
            tools: Optional list of tool definitions in OpenAI format.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens in the response.

        Returns:
            LLMResponse containing the generated content.
        """
        # Extract system message and convert other messages
        system_content = ""
        anthropic_messages: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == Role.SYSTEM:
                system_content = msg.content
            elif msg.role == Role.USER:
                anthropic_messages.append({
                    "role": "user",
                    "content": msg.content,
                })
            elif msg.role == Role.ASSISTANT:
                content: list[dict[str, Any]] = []
                if msg.content:
                    content.append({"type": "text", "text": msg.content})
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        content.append({
                            "type": "tool_use",
                            "id": tc["id"],
                            "name": tc["function"]["name"],
                            "input": json.loads(tc["function"]["arguments"]),
                        })
                anthropic_messages.append({
                    "role": "assistant",
                    "content": content if content else msg.content,
                })
            elif msg.role == Role.TOOL:
                anthropic_messages.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": msg.tool_call_id,
                        "content": msg.content,
                    }],
                })

        # Convert tools from OpenAI format to Anthropic format
        anthropic_tools: list[dict[str, Any]] | None = None
        if tools:
            anthropic_tools = []
            for tool in tools:
                func = tool.get("function", {})
                anthropic_tools.append({
                    "name": func.get("name", ""),
                    "description": func.get("description", ""),
                    "input_schema": func.get("parameters", {}),
                })

        # Build request kwargs
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": anthropic_messages,
            "temperature": temperature,
            "max_tokens": max_tokens or 4096,
        }

        if system_content:
            kwargs["system"] = system_content

        if anthropic_tools:
            kwargs["tools"] = anthropic_tools

        # Make API call
        response = await self._client.messages.create(**kwargs)

        # Extract response
        content_text = ""
        tool_calls: list[dict[str, Any]] = []

        for block in response.content:
            if block.type == "text":
                content_text += block.text
            elif block.type == "tool_use":
                tool_calls.append({
                    "id": block.id,
                    "type": "function",
                    "function": {
                        "name": block.name,
                        "arguments": json.dumps(block.input),
                    },
                })

        usage = {
            "prompt_tokens": response.usage.input_tokens,
            "completion_tokens": response.usage.output_tokens,
            "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
        }

        return LLMResponse(
            content=content_text,
            tool_calls=tool_calls,
            finish_reason=response.stop_reason or "stop",
            usage=usage,
        )

    def get_model_name(self) -> str:
        """Get the model name."""
        return self._model
