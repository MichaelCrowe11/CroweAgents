"""Example using OpenAI as the LLM provider."""

import asyncio
import os

from crowe_agents import Agent, AgentConfig, tool
from crowe_agents.providers import OpenAIProvider


@tool(name="search_documents", description="Search for documents matching a query")
async def search_documents(query: str) -> str:
    """Search documents (mock implementation).

    Args:
        query: The search query.

    Returns:
        Search results as a string.
    """
    # Mock implementation - would connect to a real search system
    return f"Found 3 documents matching '{query}':\n1. Getting Started Guide\n2. API Reference\n3. Best Practices"


@tool(name="get_document", description="Get the contents of a specific document")
def get_document(document_name: str) -> str:
    """Get document contents (mock implementation).

    Args:
        document_name: Name of the document to retrieve.

    Returns:
        Document contents.
    """
    documents = {
        "Getting Started Guide": "Welcome to our platform! Here's how to get started...",
        "API Reference": "API Endpoints:\n- GET /users\n- POST /users\n- GET /users/{id}",
        "Best Practices": "1. Always validate input\n2. Use caching\n3. Handle errors gracefully",
    }
    return documents.get(document_name, f"Document '{document_name}' not found.")


async def main() -> None:
    """Run an agent with OpenAI."""
    # Get API key from environment
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Please set OPENAI_API_KEY environment variable")
        print("Example: export OPENAI_API_KEY=sk-...")
        return

    # Create the OpenAI provider
    llm = OpenAIProvider(
        api_key=api_key,
        model="gpt-4o",
    )

    # Configure the agent
    config = AgentConfig(
        name="DocumentAssistant",
        description="Helps users find and understand documents",
        system_prompt="""You are a helpful document assistant. You can:
1. Search for documents using the search_documents tool
2. Retrieve document contents using the get_document tool

When users ask questions, search for relevant documents first, then
retrieve and summarize the relevant information.""",
        max_iterations=5,
    )

    # Create the agent
    agent = Agent(
        llm=llm,
        config=config,
        tools=[search_documents, get_document],
    )

    print(f"Agent: {agent.name}")
    print(f"Model: {llm.get_model_name()}")
    print("-" * 50)

    # Interactive loop
    print("Type 'quit' to exit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            break

        if not user_input:
            continue

        response = await agent.run(user_input)
        print(f"\nAssistant: {response.content}")

        if response.tool_calls:
            print(f"\n(Used {len(response.tool_calls)} tool(s) in {response.iterations} iteration(s))")
        print()


if __name__ == "__main__":
    asyncio.run(main())
