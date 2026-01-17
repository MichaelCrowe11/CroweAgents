"""Tests for the memory module."""

import pytest

from crowe_agents.memory import ConversationMemory, SlidingWindowMemory, SummaryMemory
from crowe_agents.llm import Message


class TestConversationMemory:
    """Tests for ConversationMemory."""

    def test_add_and_get_messages(self) -> None:
        """Test adding and retrieving messages."""
        memory = ConversationMemory()

        memory.add(Message.user("Hello"))
        memory.add(Message.assistant("Hi there!"))

        messages = memory.get_messages()
        assert len(messages) == 2
        assert messages[0].content == "Hello"
        assert messages[1].content == "Hi there!"

    def test_clear(self) -> None:
        """Test clearing memory."""
        memory = ConversationMemory()
        memory.add(Message.user("Hello"))
        memory.clear()

        assert len(memory.get_messages()) == 0

    def test_get_context_with_system_message(self) -> None:
        """Test getting context includes system message."""
        memory = ConversationMemory()
        memory.set_system_message("You are helpful.")
        memory.add(Message.user("Hello"))

        context = memory.get_context()
        assert len(context) == 2
        assert context[0].content == "You are helpful."

    def test_get_context_with_limit(self) -> None:
        """Test getting context with message limit."""
        memory = ConversationMemory()
        for i in range(10):
            memory.add(Message.user(f"Message {i}"))

        context = memory.get_context(max_messages=3)
        assert len(context) == 3
        assert context[0].content == "Message 7"


class TestSlidingWindowMemory:
    """Tests for SlidingWindowMemory."""

    def test_window_size_limit(self) -> None:
        """Test that window size is maintained."""
        memory = SlidingWindowMemory(window_size=5)

        for i in range(10):
            memory.add(Message.user(f"Message {i}"))

        messages = memory.get_messages()
        assert len(messages) == 5
        assert messages[0].content == "Message 5"
        assert messages[-1].content == "Message 9"

    def test_get_context_respects_window(self) -> None:
        """Test that get_context respects window size."""
        memory = SlidingWindowMemory(window_size=3)
        memory.set_system_message("System")

        for i in range(5):
            memory.add(Message.user(f"Message {i}"))

        context = memory.get_context()
        # Should have system + 3 messages
        assert len(context) == 4

    def test_additional_limit(self) -> None:
        """Test applying additional limit on get_context."""
        memory = SlidingWindowMemory(window_size=10)
        for i in range(10):
            memory.add(Message.user(f"Message {i}"))

        context = memory.get_context(max_messages=2)
        assert len(context) == 2


class TestSummaryMemory:
    """Tests for SummaryMemory."""

    def test_basic_functionality(self) -> None:
        """Test basic add/get/clear operations."""
        memory = SummaryMemory(recent_limit=5)

        for i in range(3):
            memory.add(Message.user(f"Message {i}"))

        messages = memory.get_messages()
        assert len(messages) == 3

        memory.clear()
        assert len(memory.get_messages()) == 0
        assert memory.summary == ""

    def test_get_context_with_summary(self) -> None:
        """Test that context includes summary."""
        memory = SummaryMemory(recent_limit=3)
        memory.set_summary("Previous conversation about weather.")
        memory.add(Message.user("Current message"))

        context = memory.get_context()
        # Should include summary message + current message
        summary_found = any("Previous conversation" in m.content for m in context)
        assert summary_found

    def test_get_context_respects_limit(self) -> None:
        """Test that recent_limit is respected."""
        memory = SummaryMemory(recent_limit=2)
        memory.set_system_message("System")
        memory.set_summary("Summary")

        for i in range(5):
            memory.add(Message.user(f"Message {i}"))

        context = memory.get_context()
        # Should have: system, summary, 2 recent messages
        user_messages = [m for m in context if m.content.startswith("Message")]
        assert len(user_messages) == 2


class TestMessage:
    """Tests for Message class."""

    def test_factory_methods(self) -> None:
        """Test message factory methods."""
        system = Message.system("System prompt")
        user = Message.user("User input")
        assistant = Message.assistant("Response")

        assert system.role.value == "system"
        assert user.role.value == "user"
        assert assistant.role.value == "assistant"

    def test_to_dict(self) -> None:
        """Test message serialization."""
        msg = Message.user("Hello")
        d = msg.to_dict()

        assert d["role"] == "user"
        assert d["content"] == "Hello"
