import operator
from typing import Annotated, TypedDict

from langgraph.runtime import Runtime
from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    messages: Annotated[str, operator.add]
    a: Annotated[int, operator.add]
    b: Annotated[int, operator.sub]


def good_morning(state: State, runtime: Runtime):
    profile = runtime.store.get(("eduardo",), "profile")
    return {
        "messages": f"Good morning, {profile.value['name']}.",
        "a": 1,
        "b": 1
    }


def good_afternoon(state: State, runtime: Runtime):
    # items = runtime.store.search(("eduardo",))
    # items = runtime.store.search(
    #     ("eduardo",),
    #     filter={"language": "Python"}
    # )
    items = runtime.store.search(
        ("eduardo",),
        query="What programming language does Eduardo prefer?",
        limit=2
    )
    print("RESULTS:", items, flush=True)

    for item in items:
        print(item.key)
        print(item.value)
        print(item.score)

    return {"messages": " Good afternoon.", "a": 1, "b": 1}


def good_evening(state: State, runtime: Runtime):
    runtime.store.put(
        ("eduardo",),
        "preferences",
        {
            "framework": "LangGraph",
            "language": "Python"
        }
    )
    return {"messages": " Good evening.", "a": 1, "b": 1}


builder = StateGraph(State)

builder.add_node(good_morning)
builder.add_node(good_afternoon)
builder.add_node(good_evening)

builder.add_edge(START, "good_morning")
builder.add_edge("good_morning", "good_afternoon")
builder.add_edge("good_afternoon", "good_evening")
builder.add_edge("good_evening", END)

graph = builder.compile()
