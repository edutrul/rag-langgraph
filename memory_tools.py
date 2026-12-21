from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime
from pydantic import BaseModel, Field, ConfigDict


class SaveMemoryArgs(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        arbitrary_types_allowed=True
    )

    language: str | None = Field(
        default=None,
        description="Preferred programming language."
    )

    framework: str | None = Field(
        default=None,
        description="Preferred software framework."
    )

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

    # INSTEAD OF DOING BELOW...
    # @code...:
    # updates = {}
    #
    # if language is not None:
    #     updates["language"] = language
    #
    # if framework is not None:
    #     updates["framework"] = framework
    # We use below version much better to avoid any missing attribute with v is Not None.
    updates = {
        k: v for k, v in {
            "language": language,
            "framework": framework
        }.items() if v is not None
    }

    if not updates:
        return {"status": "not_saved"}

    existing = runtime.store.get(namespace, key)

    updated_value = {
        **(existing.value if existing else {}),
        **updates
    }

    runtime.store.put(namespace, key, updated_value)

    return {
        "status": "saved",
        "key": key,
        "value": updated_value
    }