"""Structured reports and conversation models."""
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
import uuid
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def generate_session_id() -> str:
    return uuid.uuid4().hex


class MessageRole(str, Enum):
    USER = "user"
    SYSTEM = "system"
    AGENT = "agent"
    TOOL = "tool"
    FINAL = "final"


@dataclass
class AgentMessage:
    sender: str
    role: MessageRole
    content: str
    timestamp: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        data = asdict(self)
        data["role"] = self.role.value
        return data


@dataclass
class ReportTable:
    title: str
    columns: list[str]
    rows: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReportSection:
    id: str
    title: str
    description: str = ""
    tables: list[ReportTable] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Report:
    title: str
    summary: str
    sections: list[ReportSection] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


@dataclass
class ChatTurn:
    turn_id: int
    user_message: str
    assistant_reply: str
    created_at: str = field(default_factory=utc_now_iso)
    report: Report | None = None
    agent_messages: list[AgentMessage] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        data = asdict(self)
        data["agent_messages"] = [message.to_dict() for message in self.agent_messages]
        return data


@dataclass
class ChatSession:
    session_id: str = field(default_factory=generate_session_id)
    title: str = "Untitled session"
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    turns: list[ChatTurn] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_turn(self, turn: ChatTurn):
        self.turns.append(turn)
        self.updated_at = utc_now_iso()

    def to_dict(self):
        return {
            "session_id": self.session_id, "title": self.title,
            "created_at": self.created_at, "updated_at": self.updated_at,
            "turns": [turn.to_dict() for turn in self.turns],
            "metadata": self.metadata,
        }

    def to_json(self, indent=2):
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
