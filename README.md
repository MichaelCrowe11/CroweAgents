# CroweAgents

A lightweight, extensible AI agent framework for Python.

## Features

- **Simple Agent API**: Create AI agents with just a few lines of code
- **Tool System**: Easy-to-use `@tool` decorator for creating agent tools
- **Multiple LLM Providers**: Support for OpenAI and Anthropic out of the box
- **Flexible Memory Systems**: Conversation, sliding window, and summary memory
- **Async-First**: Built with async/await for efficient concurrent operations
- **Type-Safe**: Full type annotations with Pydantic validation

## Installation

```bash
# Basic installation
pip install crowe-agents

# With OpenAI support
pip install crowe-agents[openai]

# With Anthropic support
pip install crowe-agents[anthropic]

# With all providers and dev tools
pip install crowe-agents[all]
```

## Quick Start

```python
import asyncio
from crowe_agents import Agent, AgentConfig, tool
from crowe_agents.providers import OpenAIProvider

# Define a tool using the decorator
@tool(name="calculate", description="Perform a calculation")
def calculate(expression: str) -> str:
    """Safely evaluate a math expression."""
    return str(eval(expression, {"__builtins__": {}}, {}))

async def main():
    # Create an LLM provider
    llm = OpenAIProvider(model="gpt-4o")

    # Configure and create the agent
    agent = Agent(
        llm=llm,
        config=AgentConfig(
            name="MathBot",
            system_prompt="You are a helpful math assistant.",
        ),
        tools=[calculate],
    )

    # Run the agent
    response = await agent.run("What is 25 * 4 + 10?")
    print(response.content)

asyncio.run(main())
```

## Core Concepts

### Agents

Agents are the main abstraction in CroweAgents. They combine:
- An LLM provider for generating responses
- A set of tools for taking actions
- A memory system for maintaining conversation context

```python
from crowe_agents import Agent, AgentConfig

agent = Agent(
    llm=my_provider,
    config=AgentConfig(
        name="MyAgent",
        description="What my agent does",
        system_prompt="Instructions for the agent",
        temperature=0.7,
        max_iterations=10,  # Max tool-use loops
    ),
    tools=[tool1, tool2],
)

response = await agent.run("User message")
print(response.content)
print(response.tool_calls)  # List of tool calls made
print(response.iterations)  # Number of iterations taken
```

### Tools

Tools give agents the ability to take actions. Use the `@tool` decorator:

```python
from crowe_agents import tool

@tool(name="get_weather", description="Get weather for a location")
def get_weather(location: str) -> str:
    """Fetch weather data for the given location."""
    # Your implementation here
    return f"Weather in {location}: Sunny, 72°F"

# Async tools are also supported
@tool(name="search", description="Search the web")
async def search(query: str) -> str:
    """Search for information."""
    # Your async implementation
    return "Search results..."
```

### Memory Systems

CroweAgents provides several memory implementations:

```python
from crowe_agents.memory import (
    ConversationMemory,   # Stores all messages
    SlidingWindowMemory,  # Keeps last N messages
    SummaryMemory,        # Summarizes old conversations
)

# Sliding window keeps only recent messages
memory = SlidingWindowMemory(window_size=20)

# Summary memory for long conversations
memory = SummaryMemory(recent_limit=10)
memory.set_summary("Previous discussion about project architecture...")

agent = Agent(llm=llm, config=config, memory=memory)
```

### LLM Providers

#### OpenAI

```python
from crowe_agents.providers import OpenAIProvider

provider = OpenAIProvider(
    api_key="sk-...",  # Or use OPENAI_API_KEY env var
    model="gpt-4o",
)
```

#### Anthropic

```python
from crowe_agents.providers import AnthropicProvider

provider = AnthropicProvider(
    api_key="sk-ant-...",  # Or use ANTHROPIC_API_KEY env var
    model="claude-sonnet-4-20250514",
)
```

### ReAct Agent

For more transparent reasoning, use the ReAct agent:

```python
from crowe_agents.agent import ReActAgent

agent = ReActAgent(
    llm=provider,
    config=config,
    tools=tools,
)
```

The ReAct agent explicitly reasons through each step using the
Thought-Action-Observation pattern.

## Examples

See the `examples/` directory for complete examples:

- `simple_agent.py` - Basic agent with mock LLM
- `openai_agent.py` - Interactive agent using OpenAI

## Development

```bash
# Clone the repository
git clone https://github.com/MichaelCrowe11/CroweAgents.git
cd CroweAgents

# Install with dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Format code
black src tests
ruff check src tests

# Type checking
mypy src
```

## Project Structure

```
CroweAgents/
├── src/crowe_agents/
│   ├── __init__.py       # Package exports
│   ├── agent.py          # Agent and ReActAgent classes
│   ├── llm.py            # LLM abstractions and Message types
│   ├── memory.py         # Memory system implementations
│   ├── tools.py          # Tool system and decorators
│   └── providers/
│       ├── openai.py     # OpenAI provider
│       └── anthropic.py  # Anthropic provider
├── examples/             # Example scripts
├── tests/               # Test suite
└── pyproject.toml       # Project configuration
```

## License

MIT License - see [LICENSE](LICENSE) for details.
