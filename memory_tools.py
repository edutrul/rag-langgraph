from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime
from pydantic import BaseModel, Field, ConfigDict


class Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid")

    language: str | None = Field(
        default=None,
        description="Preferred programming language."
    )

    framework: str | None = Field(
        default=None,
        description="Preferred software framework."
    )


class SaveMemoryArgs(Preferences):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    runtime: ToolRuntime


@tool
def search_memory(query: str, runtime: ToolRuntime) -> list[dict]:
    """Search the user's long-term memory."""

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


@tool(args_schema=SaveMemoryArgs)
def save_memory(
    runtime: ToolRuntime,
    language: str | None = None,
    framework: str | None = None
) -> dict:
    """Save or update the user's long-term preferences."""

    namespace = ("eduardo",)
    key = "preferences"

    # Serialize only non-null preferences.
    updates = Preferences(
        language=language,
        framework=framework
    ).model_dump(exclude_none=True)

    # Guardrail: prevent empty updates.
    if not updates:
        return {
            "status": "not_saved",
            "reason": "No preferences provided."
        }

    existing = runtime.store.get(namespace, key)

    # Partial update.
    updated_value = {
        **(existing.value if existing else {}),
        **updates
    }

    # Idempotency: prevent redundant writes.
    if existing and existing.value == updated_value:
        return {
            "status": "unchanged",
            "key": key,
            "value": existing.value
        }

    runtime.store.put(namespace, key, updated_value)

    return {
        "status": "saved",
        "key": key,
        "value": updated_value
    }