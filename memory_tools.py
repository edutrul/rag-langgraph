from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime
from pydantic import BaseModel, Field
from typing import Literal


class Preferences(BaseModel):
    language: str | None = Field(
        default=None,
        description="Preferred programming language"
    )

    framework: str | None = Field(
        default=None,
        description="Preferred software framework"
    )

@tool
def search_memory(query: str, runtime: ToolRuntime) -> list[dict]:
    """Search the user's long-term memory for relevant information."""

    items = runtime.store.search(
        ("eduardo",),
        query=query,
        limit=2
    )

    return [
        {
            "namespace": item.namespace,
            "key": item.key,
            "value": item.value,
            "score": item.score
        }
        for item in items
    ]

@tool
def save_memory(key: Literal["preferences"], value: Preferences, runtime: ToolRuntime) -> dict:
    """Save or update the user's long-term preferences."""

    namespace = ("eduardo",)
    existing = runtime.store.get(namespace, key)
    updated_value = {
        **(existing.value if existing else {}),
        # The new value to be updated.
        **value.model_dump(exclude_none=True)
    }
    runtime.store.put(
        namespace,
        key,
        updated_value
    )

    return {
        "status": "saved",
        "key": key,
        "value": updated_value
    }