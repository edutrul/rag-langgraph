from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime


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