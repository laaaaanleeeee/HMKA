from datetime import datetime, timezone
from typing import Annotated
from uuid import UUID

from pydantic import AfterValidator, BaseModel, Field, StringConstraints


def _as_utc(value: datetime) -> datetime:
    # SQLite does not store the time zone; all stored times are UTC.
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


UtcDatetime = Annotated[datetime, AfterValidator(_as_utc)]


class ChatRequest(BaseModel):
    # Spaces are removed first, so a blank question is rejected (422).
    query: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=500,
        ),
    ] = Field(description="User's medication-related question")
    conversation_id: UUID | None = Field(
        default=None,
        description="ID of an existing conversation, if available",
    )


class Source(BaseModel):
    drug_name: str
    section: str
    source_url: str


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    sources: list[Source]


class MessageHistoryItem(BaseModel):
    id: int
    role: str
    content: str
    created_at: UtcDatetime


class ConversationHistoryResponse(BaseModel):
    conversation_id: str
    created_at: UtcDatetime
    updated_at: UtcDatetime
    messages: list[MessageHistoryItem]
