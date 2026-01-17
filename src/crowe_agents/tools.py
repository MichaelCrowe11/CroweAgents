"""Tool system for CroweAgents."""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Callable, TypeVar, ParamSpec

from pydantic import BaseModel, Field


P = ParamSpec("P")
T = TypeVar("T")


@dataclass
class ToolResult:
    """Result from a tool execution."""

    success: bool
    output: Any
    error: str | None = None

    def to_string(self) -> str:
        """Convert result to string representation."""
        if self.success:
            if isinstance(self.output, str):
                return self.output
            return json.dumps(self.output, default=str)
        return f"Error: {self.error}"


@dataclass
class Tool:
    """A tool that can be used by an agent."""

    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., Any]
    is_async: bool = False

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute the tool with given arguments.

        Args:
            **kwargs: Arguments to pass to the tool function.

        Returns:
            ToolResult containing the execution result.
        """
        try:
            if self.is_async:
                result = await self.func(**kwargs)
            else:
                result = self.func(**kwargs)
            return ToolResult(success=True, output=result)
        except Exception as e:
            return ToolResult(success=False, output=None, error=str(e))

    def to_openai_schema(self) -> dict[str, Any]:
        """Convert tool to OpenAI function calling schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Registry for managing tools."""

    def __init__(self) -> None:
        """Initialize an empty tool registry."""
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register a tool."""
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        """Get a tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        """List all registered tools."""
        return list(self._tools.values())

    def to_openai_schemas(self) -> list[dict[str, Any]]:
        """Get all tools as OpenAI function schemas."""
        return [tool.to_openai_schema() for tool in self._tools.values()]


def _extract_parameters_from_function(func: Callable[..., Any]) -> dict[str, Any]:
    """Extract JSON schema parameters from function signature and docstring."""
    sig = inspect.signature(func)
    hints = getattr(func, "__annotations__", {})

    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        if param_name in ("self", "cls"):
            continue

        param_type = hints.get(param_name, Any)
        param_schema: dict[str, Any] = {"type": "string"}

        # Map Python types to JSON schema types
        type_mapping = {
            str: "string",
            int: "integer",
            float: "number",
            bool: "boolean",
            list: "array",
            dict: "object",
        }

        origin = getattr(param_type, "__origin__", None)
        if origin is not None:
            base_type = origin
        else:
            base_type = param_type

        if base_type in type_mapping:
            param_schema["type"] = type_mapping[base_type]

        properties[param_name] = param_schema

        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


def tool(
    name: str | None = None,
    description: str | None = None,
) -> Callable[[Callable[P, T]], Tool]:
    """Decorator to create a Tool from a function.

    Args:
        name: Optional name for the tool (defaults to function name).
        description: Optional description (defaults to function docstring).

    Returns:
        Decorator that creates a Tool.
    """

    def decorator(func: Callable[P, T]) -> Tool:
        tool_name = name or func.__name__
        tool_description = description or func.__doc__ or "No description provided."

        parameters = _extract_parameters_from_function(func)
        is_async = inspect.iscoroutinefunction(func)

        return Tool(
            name=tool_name,
            description=tool_description,
            parameters=parameters,
            func=func,
            is_async=is_async,
        )

    return decorator


# Built-in tools


@tool(name="calculator", description="Perform basic arithmetic calculations")
def calculator(expression: str) -> str:
    """Safely evaluate a mathematical expression.

    Args:
        expression: A mathematical expression to evaluate (e.g., "2 + 2 * 3").

    Returns:
        The result of the calculation as a string.
    """
    # Only allow safe characters
    allowed_chars = set("0123456789+-*/.() ")
    if not all(c in allowed_chars for c in expression):
        raise ValueError("Expression contains invalid characters")

    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        raise ValueError(f"Invalid expression: {e}")


@tool(name="current_time", description="Get the current date and time")
def current_time() -> str:
    """Get the current date and time.

    Returns:
        Current datetime as ISO format string.
    """
    from datetime import datetime

    return datetime.now().isoformat()
