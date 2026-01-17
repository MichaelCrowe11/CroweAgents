"""Tests for the tools module."""

import pytest

from crowe_agents.tools import Tool, ToolResult, ToolRegistry, tool, calculator


class TestTool:
    """Tests for Tool class."""

    async def test_sync_tool_execution(self) -> None:
        """Test executing a synchronous tool."""

        def add(a: int, b: int) -> int:
            return a + b

        t = Tool(
            name="add",
            description="Add two numbers",
            parameters={"type": "object", "properties": {}},
            func=add,
            is_async=False,
        )

        result = await t.execute(a=2, b=3)
        assert result.success is True
        assert result.output == 5

    async def test_async_tool_execution(self) -> None:
        """Test executing an async tool."""

        async def async_multiply(x: int, y: int) -> int:
            return x * y

        t = Tool(
            name="multiply",
            description="Multiply two numbers",
            parameters={"type": "object", "properties": {}},
            func=async_multiply,
            is_async=True,
        )

        result = await t.execute(x=4, y=5)
        assert result.success is True
        assert result.output == 20

    async def test_tool_error_handling(self) -> None:
        """Test that tool errors are handled gracefully."""

        def failing_tool() -> None:
            raise ValueError("Something went wrong")

        t = Tool(
            name="failing",
            description="A tool that fails",
            parameters={"type": "object", "properties": {}},
            func=failing_tool,
            is_async=False,
        )

        result = await t.execute()
        assert result.success is False
        assert "Something went wrong" in str(result.error)

    def test_tool_to_openai_schema(self) -> None:
        """Test conversion to OpenAI schema."""

        def greet(name: str) -> str:
            return f"Hello, {name}!"

        t = Tool(
            name="greet",
            description="Greet someone",
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
            func=greet,
            is_async=False,
        )

        schema = t.to_openai_schema()
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "greet"
        assert schema["function"]["description"] == "Greet someone"


class TestToolDecorator:
    """Tests for the @tool decorator."""

    def test_tool_decorator_basic(self) -> None:
        """Test basic tool decorator usage."""

        @tool(name="hello", description="Say hello")
        def hello(name: str) -> str:
            return f"Hello, {name}!"

        assert isinstance(hello, Tool)
        assert hello.name == "hello"
        assert hello.description == "Say hello"

    def test_tool_decorator_auto_name(self) -> None:
        """Test that decorator uses function name by default."""

        @tool()
        def my_function() -> str:
            """This is my function."""
            return "result"

        assert my_function.name == "my_function"
        assert "This is my function" in my_function.description

    def test_tool_decorator_async(self) -> None:
        """Test decorator with async function."""

        @tool(name="async_tool", description="An async tool")
        async def async_tool(x: int) -> int:
            return x * 2

        assert async_tool.is_async is True


class TestToolRegistry:
    """Tests for ToolRegistry."""

    def test_register_and_get(self) -> None:
        """Test registering and getting tools."""
        registry = ToolRegistry()

        @tool(name="test_tool", description="A test tool")
        def test_tool() -> str:
            return "test"

        registry.register(test_tool)
        retrieved = registry.get("test_tool")

        assert retrieved is not None
        assert retrieved.name == "test_tool"

    def test_get_nonexistent(self) -> None:
        """Test getting a tool that doesn't exist."""
        registry = ToolRegistry()
        assert registry.get("nonexistent") is None

    def test_list_tools(self) -> None:
        """Test listing all tools."""
        registry = ToolRegistry()

        @tool(name="tool1", description="Tool 1")
        def tool1() -> str:
            return "1"

        @tool(name="tool2", description="Tool 2")
        def tool2() -> str:
            return "2"

        registry.register(tool1)
        registry.register(tool2)

        tools = registry.list_tools()
        assert len(tools) == 2


class TestBuiltinTools:
    """Tests for built-in tools."""

    async def test_calculator(self) -> None:
        """Test the calculator tool."""
        result = await calculator.execute(expression="2 + 3 * 4")
        assert result.success is True
        assert result.output == "14"

    async def test_calculator_invalid_expression(self) -> None:
        """Test calculator with invalid expression."""
        result = await calculator.execute(expression="2 + import os")
        assert result.success is False


class TestToolResult:
    """Tests for ToolResult."""

    def test_success_result_to_string(self) -> None:
        """Test converting successful result to string."""
        result = ToolResult(success=True, output="Hello")
        assert result.to_string() == "Hello"

    def test_dict_result_to_string(self) -> None:
        """Test converting dict result to string."""
        result = ToolResult(success=True, output={"key": "value"})
        assert '"key"' in result.to_string()
        assert '"value"' in result.to_string()

    def test_error_result_to_string(self) -> None:
        """Test converting error result to string."""
        result = ToolResult(success=False, output=None, error="Something failed")
        assert "Error: Something failed" in result.to_string()
