"""Memory systems for CroweAgents."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from crowe_agents.llm import Message, Role


class Memory(ABC):
    """Abstract base class for agent memory systems."""

    @abstractmethod
    def add(self, message: Message) -> None:
        """Add a message to memory."""
        pass

    @abstractmethod
    def get_messages(self) -> list[Message]:
        """Get all messages from memory."""
        pass

    @abstractmethod
    def clear(self) -> None:
        """Clear all messages from memory."""
        pass

    @abstractmethod
    def get_context(self, max_messages: int | None = None) -> list[Message]:
        """Get context messages for the LLM.

        Args:
            max_messages: Optional limit on number of messages to return.

        Returns:
            List of messages to include in context.
        """
        pass


@dataclass
class ConversationMemory(Memory):
    """Simple conversation memory that stores all messages.

    Attributes:
        messages: List of messages in the conversation.
        system_message: Optional system message to prepend.
    """

    messages: list[Message] = field(default_factory=list)
    system_message: Message | None = None

    def add(self, message: Message) -> None:
        """Add a message to memory."""
        self.messages.append(message)

    def get_messages(self) -> list[Message]:
        """Get all messages from memory."""
        return self.messages.copy()

    def clear(self) -> None:
        """Clear all messages from memory."""
        self.messages.clear()

    def get_context(self, max_messages: int | None = None) -> list[Message]:
        """Get context messages for the LLM.

        Args:
            max_messages: Optional limit on number of messages to return.

        Returns:
            List of messages including system message if set.
        """
        messages = self.messages.copy()

        if max_messages is not None and len(messages) > max_messages:
            messages = messages[-max_messages:]

        if self.system_message:
            return [self.system_message] + messages

        return messages

    def set_system_message(self, content: str) -> None:
        """Set the system message for the conversation.

        Args:
            content: The system message content.
        """
        self.system_message = Message.system(content)


@dataclass
class SlidingWindowMemory(Memory):
    """Memory with a sliding window that keeps only recent messages.

    Attributes:
        window_size: Maximum number of messages to keep.
        messages: List of messages in the window.
        system_message: Optional system message to prepend.
    """

    window_size: int = 20
    messages: list[Message] = field(default_factory=list)
    system_message: Message | None = None

    def add(self, message: Message) -> None:
        """Add a message, maintaining window size."""
        self.messages.append(message)
        if len(self.messages) > self.window_size:
            self.messages = self.messages[-self.window_size :]

    def get_messages(self) -> list[Message]:
        """Get all messages in the window."""
        return self.messages.copy()

    def clear(self) -> None:
        """Clear all messages."""
        self.messages.clear()

    def get_context(self, max_messages: int | None = None) -> list[Message]:
        """Get context messages.

        Args:
            max_messages: Optional additional limit on messages.

        Returns:
            List of messages including system message if set.
        """
        messages = self.messages.copy()

        if max_messages is not None:
            effective_limit = min(max_messages, len(messages))
            messages = messages[-effective_limit:]

        if self.system_message:
            return [self.system_message] + messages

        return messages

    def set_system_message(self, content: str) -> None:
        """Set the system message.

        Args:
            content: The system message content.
        """
        self.system_message = Message.system(content)


@dataclass
class SummaryMemory(Memory):
    """Memory that maintains a summary of older conversations.

    This memory keeps recent messages in full and summarizes older ones.

    Attributes:
        recent_limit: Number of recent messages to keep in full.
        summary: Summary of older conversation.
        messages: Recent messages.
        system_message: Optional system message.
    """

    recent_limit: int = 10
    summary: str = ""
    messages: list[Message] = field(default_factory=list)
    system_message: Message | None = None

    def add(self, message: Message) -> None:
        """Add a message to memory."""
        self.messages.append(message)

    def get_messages(self) -> list[Message]:
        """Get all messages."""
        return self.messages.copy()

    def clear(self) -> None:
        """Clear messages and summary."""
        self.messages.clear()
        self.summary = ""

    def get_context(self, max_messages: int | None = None) -> list[Message]:
        """Get context with summary and recent messages.

        Args:
            max_messages: Optional limit on recent messages.

        Returns:
            List of messages with summary prepended if available.
        """
        limit = max_messages or self.recent_limit
        recent = self.messages[-limit:] if len(self.messages) > limit else self.messages.copy()

        context: list[Message] = []

        if self.system_message:
            context.append(self.system_message)

        if self.summary:
            context.append(
                Message.system(f"Summary of previous conversation:\n{self.summary}")
            )

        context.extend(recent)
        return context

    def set_summary(self, summary: str) -> None:
        """Set the conversation summary.

        Args:
            summary: Summary text of older conversation.
        """
        self.summary = summary

    def set_system_message(self, content: str) -> None:
        """Set the system message.

        Args:
            content: The system message content.
        """
        self.system_message = Message.system(content)
