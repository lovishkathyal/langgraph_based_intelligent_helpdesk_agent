
from langgraph.graph import StateGraph, END
from agent_state import AgentState
from agent_nodes import (
    decide_retrieval,
    load_memory,
    retrieve,
    grade_relevance,
    rewrite_query,
    generate,
    save_memory
)


def route_after_decision(state: AgentState) -> str:
    if state.get("retrieval_needed"):
        return "load_memory"    # Load memory BEFORE retrieving
    return "generate"


def route_after_grading(state: AgentState) -> str:
    attempts = state.get("attempts", 1)
    if state["relevance_score"] == "relevant":
        return "generate"
    elif attempts >= 2:
        print("\n⚠️  Max attempts reached. Using best available material.")
        return "generate"
    return "rewrite"


def build_graph():
    workflow = StateGraph(AgentState)

    # Add all nodes
    workflow.add_node("decide", decide_retrieval)
    workflow.add_node("load_memory", load_memory)     # NEW
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade", grade_relevance)
    workflow.add_node("rewrite", rewrite_query)
    workflow.add_node("generate", generate)
    workflow.add_node("save_memory", save_memory)     # NEW

    # Entry point
    workflow.set_entry_point("decide")

    # decide → load_memory or generate
    workflow.add_conditional_edges(
        "decide",
        route_after_decision,
        {"load_memory": "load_memory", "generate": "generate"}
    )

    # load_memory → retrieve (always)
    workflow.add_edge("load_memory", "retrieve")

    # retrieve → grade (always)
    workflow.add_edge("retrieve", "grade")

    # grade → generate or rewrite
    workflow.add_conditional_edges(
        "grade",
        route_after_grading,
        {"generate": "generate", "rewrite": "rewrite"}
    )

    # rewrite → retrieve (loop)
    workflow.add_edge("rewrite", "retrieve")

    # generate → save_memory → END
    workflow.add_edge("generate", "save_memory")
    workflow.add_edge("save_memory", END)

    return workflow.compile()