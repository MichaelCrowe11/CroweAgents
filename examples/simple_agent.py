"""Simple agent example using CroweAgents."""

import asyncio

from crowe_agents import Agent, AgentConfig, tool
from crowe_agents.llm import MockLLMProvider


# Define custom tools using the @tool decorator
@tool(name="add", description="Add two numbers together")
def add(a: int, b: int) -> int:
    """Add two numbers and return the result."""
    return a + b


@tool(name="multiply", description="Multiply two numbers together")
def multiply(a: int, b: int) -> int:
    """Multiply two numbers and return the result."""
    return a * b


@tool(name="get_weather", description="Get the current weather for a location")
def get_weather(location: str) -> str:
    """Get weather for a location (mock implementation)."""
    # In a real implementation, this would call a weather API
    return f"The weather in {location} is sunny with a temperature of 72°F."


async def main() -> None:
    """Run a simple agent demonstration."""
    # Create a mock LLM provider for demonstration
    # In real usage, use OpenAIProvider or AnthropicProvider
    llm = MockLLMProvider(responses=[
        "Hello! I'm a helpful assistant. I can help you with math and weather queries.",
        "The result of 5 + 3 is 8.",
    ])

    # Configure the agent
    config = AgentConfig(
        name="MathWeatherBot",
        description="An agent that can do math and check weather",
        system_prompt="""You are a helpful assistant that can:
1. Perform mathematical calculations using the add and multiply tools
2. Check the weather for any location

Always be friendly and explain your answers.""",
        temperature=0.7,
    )

    # Create the agent with tools
    agent = Agent(
        llm=llm,
        config=config,
        tools=[add, multiply, get_weather],
    )

    print(f"Agent: {agent.name}")
    print(f"Available tools: {[t.name for t in agent.tools]}")
    print("-" * 50)

    # Run the agent
    response = await agent.run("Hello! What can you help me with?")
    print(f"User: Hello! What can you help me with?")
    print(f"Agent: {response.content}")
    print()

    response = await agent.run("What is 5 + 3?")
    print(f"User: What is 5 + 3?")
    print(f"Agent: {response.content}")


if __name__ == "__main__":
    asyncio.run(main())
