from langchain_core.messages import SystemMessage
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from memory_tools import search_memory

from llm import llm_with_tools


SYSTEM_PROMPT = """
You are a personalized AI assistant.

Use search_memory when the user's request can benefit
from personal information or preferences that are not
available in the current conversation.

Use only relevant memories.
Prioritize explicit user instructions.
Avoid unnecessary memory searches.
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
builder.add_node("tools", ToolNode([search_memory]))

builder.add_edge(START, "agent")
# What does tools_condition do?
# Checks last AIMessage if contains tool_calls then routes to "tools" node if not then exits graph.
builder.add_conditional_edges(
    "agent",
    tools_condition
)
builder.add_edge("tools", "agent")

graph = builder.compile()