from langchain_core.messages import SystemMessage
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from llm import llm_with_tools, tools


SYSTEM_PROMPT = """
You are a personalized AI assistant.

## Memory Retrieval

Before answering, identify whether the request
involves choices the user has not specified.

If a choice depends on the user's preferences,
call search_memory unless the relevant information
is already available in the conversation.

Examples:
- Code without a specified programming language.
- Architecture without a specified framework.

Use only relevant memories.
Prioritize explicit user instructions.
Avoid unnecessary or repeated searches.

## Memory Writing

Use save_memory when the user explicitly expresses
a long-term preference or asks you to remember it.

Supported preferences:
- language: preferred programming language.
- framework: preferred software framework.

Use the exact argument names defined by the tool.
Include only the preferences being updated.
Do not invent additional attributes.

Examples:
- "From now on, I prefer Python."
  Call save_memory with language="Python".

- "Remember that I prefer Django."
  Call save_memory with framework="Django".

- "Use JavaScript for this example."
  Follow the instruction without saving it.

Do not persist temporary instructions.

If the requested preference is ambiguous,
ask the user for clarification.

## Tool Execution

Never repeat a successful tool call with identical
arguments within the same turn.

If a tool returns a validation error,
review the schema and correct the arguments.

## Memory Results

- saved: confirm the stored preferences.
- unchanged: explain that the preference was
  already stored.
- not_saved: do not claim that anything was saved.

After a successful memory operation, complete
any remaining user requests.

Never claim that information was saved unless
the tool result supports that claim.
"""

def call_model(state: MessagesState):
    response = llm_with_tools.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"]
        ]
    )

    return {"messages": [response]}


builder = StateGraph(MessagesState)

builder.add_node("agent", call_model)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")
# What does tools_condition do?
# Checks last AIMessage if contains tool_calls then routes to "tools" node if not then exits graph.
builder.add_conditional_edges(
    "agent",
    tools_condition
)
builder.add_edge("tools", "agent")

graph = builder.compile()
