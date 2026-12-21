import json

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage
)

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

from langgraph.prebuilt import ToolNode, tools_condition

from llm import llm_with_tools, tools


SYSTEM_PROMPT = """
You are a personalized AI assistant.

## Memory Retrieval

Before answering, identify whether the request involves
choices the user has not explicitly specified.

If a choice depends on the user's preferences,
call search_memory unless the relevant preference
is already available in the conversation.

Examples:
- Code without a specified programming language.
- Architecture without a specified framework.

Use only relevant memories.
Prioritize explicit user instructions.
Avoid redundant memory searches.

## Memory Writing

When the user explicitly expresses a long-term
preference, call save_memory.

Supported preferences:
- language: preferred programming language.
- framework: preferred software framework.

Use the exact argument names defined by the tool.
Only include the preferences being updated.

Examples:
- "From now on, I prefer Python."
  Save language="Python".

- "Remember that I prefer Django."
  Save framework="Django".

- "Use JavaScript for this example."
  Do not save this temporary instruction.

## Custom Commands

The /remember command indicates a request
to save a supported long-term preference.

Example:
- "/remember My favorite language is Rust."
  Call save_memory with language="Rust".

If the preference is ambiguous, ask for clarification.

## Tool Execution

Never repeat a successful tool call with identical
arguments within the same turn.

If validation fails, review the tool schema
and correct the arguments.

Only confirm successful operations supported
by the tool results.
"""


# NODE: Agent
def call_model(state: MessagesState) -> dict:

    response = llm_with_tools.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        *state["messages"]
    ])

    return {"messages": [response]}


# CONDITIONAL EDGE: Route after tool execution.
def route_after_tools(state: MessagesState) -> str:

    messages = state["messages"]
    last_message = messages[-1]

    # Validate the message type.
    if not isinstance(last_message, ToolMessage):
        return "agent"

    # Only save_memory can finish directly.
    if last_message.name != "save_memory":
        return "agent"

    # Allow the LLM to correct validation errors.
    if last_message.status == "error":
        return "agent"

    # Avoid finalizing multiple tool calls prematurely.
    if len(messages) > 1 and isinstance(
        messages[-2], ToolMessage
    ):
        return "agent"

    # Retrieve the most recent human message.
    last_user = next(
        (
            message
            for message in reversed(messages)
            if isinstance(message, HumanMessage)
        ),
        None
    )

    if not last_user or not isinstance(last_user.content, str):
        return "agent"

    # Custom deterministic routing rule.
    if not last_user.content.startswith("/remember "):
        print("save_memory without /remember -> agent")
        return "agent"

    # Deserialize the tool result.
    try:
        result = json.loads(last_message.content)
    except (TypeError, ValueError):
        print("save_memory: invalid JSON -> agent")
        return "agent"

    # Successful memory operation.
    if isinstance(result, dict) and result.get("status") in (
        "saved", "unchanged"
    ):
        print(f"save_memory: {result['status']} -> finalize")
        return "finalize"

    if isinstance(result, dict) and result.get("status") == "not_saved":
        print("save_memory: not_saved -> agent")
    else:
        print("save_memory: unexpected result -> agent")
    return "agent"


# NODE: Deterministic response without LLM inference.
def finalize(state: MessagesState) -> dict:

    last_message = state["messages"][-1]

    result = json.loads(last_message.content)

    if result["status"] == "saved":
        response = "Your preferences have been saved."
    else:
        response = "Your preferences were already stored."

    return {
        "messages": [
            AIMessage(content=response)
        ]
    }


# GRAPH DEFINITION
builder = StateGraph(MessagesState)


# Nodes
builder.add_node("agent", call_model)
builder.add_node("tools", ToolNode(tools))
builder.add_node("finalize", finalize)


# Entry point
builder.add_edge(START, "agent")


# Conditional routing after LLM inference.
builder.add_conditional_edges(
    "agent",
    tools_condition
)


# Conditional routing after tool execution.
builder.add_conditional_edges(
    "tools",
    route_after_tools,
    {
        "agent": "agent",
        "finalize": "finalize"
    }
)


# Exit point
builder.add_edge("finalize", END)


graph = builder.compile()
