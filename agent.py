from langchain_core.messages import SystemMessage
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from llm import llm_with_tools, tools


SYSTEM_PROMPT = """
You are a personalized AI assistant.

## Memory Retrieval

Before answering, identify whether the request involves
choices that the user has not explicitly specified.

If a choice could depend on the user's preferences,
you MUST call search_memory before making that choice,
unless the relevant preference is already available
in the conversation.

Examples:
- Code without a specified programming language.
- Architecture without a specified framework.
- Recommendations without specified preferences.

Use retrieved preferences to personalize your response.
Prioritize explicit user instructions.
Avoid redundant memory searches.

## Memory Writing

When the user explicitly expresses a new long-term
preference or asks you to remember something,
use save_memory to persist it.

Search existing memories when necessary to identify
the correct key before updating a preference.

Examples:
- "From now on, I prefer JavaScript."
  Search existing preferences and update them.

- "Remember that I prefer PostgreSQL."
  Save the preference.

- "Use JavaScript for this example."
  Follow the instruction without saving it.

Do not persist temporary instructions.

Confirm that information was saved only after
save_memory succeeds.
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
