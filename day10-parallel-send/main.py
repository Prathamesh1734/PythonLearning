import operator
import time
from typing import Annotated, TypedDict
from google import genai
from google.genai import types
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

client = genai.Client(
    http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(attempts=4, initial_delay=2.0)
    )
)

MODEL = "gemini-3.5-flash-lite"
RUN_START = time.perf_counter()


def elapsed() -> str:
    return f"t{time.perf_counter() - RUN_START:.2f}s"


# 1. Main Shared Graph State (keys returned by ANY node must exist here)
class ResearchState(TypedDict):
    topic: str
    subtopics: list[str]
    # Reducer is REQUIRED here so parallel workers don't collide on the same key
    summaries: Annotated[list[str], operator.add]
    final_report: str


# 2. Private Input State passed only to each parallel worker via Send()
class WorkerState(TypedDict):
    subtopic: str


# 3. Pydantic schema so the planner outputs a clean list of subtasks
class TopicPlan(BaseModel):
    subtopics: list[str] = Field(
        description="exactly 3 short,distinct angles or subtopics to research"
    )


# 4. Nodes
def plan_topics(state: ResearchState) -> dict:
    """Split one broad topic into 3 focused subtasks."""

    prompt = f"""Break the following topic into exactly 3 distinct, concise subtopics
that together give a practical overview for a JavaScript developer learning AI:

Topic: {state['topic']}
"""
    res = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=TopicPlan
        ),
    )
    plan = TopicPlan.model_validate_json(res.text)
    cleaned = [t.strip() for t in plan.subtopics if t.strip()][:3]
    if not cleaned:
        cleaned = [state["topic"]]
    return {"subtopics": cleaned}


def research_topic(state: WorkerState) -> dict:
    """Runs concurrently—one instance per Send() returned by fan_out_topics."""
    sub = state["subtopic"]
    print(f"    [{elapsed()}] START worker -> {sub}", flush=True)

    prompt = f"""Summarize the following subtopic in 2 short, practical bullet points
for a JavaScript developer transitioning to AI engineering:

Subtopic: {sub}
"""
    res = client.models.generate_content(model=MODEL, contents=prompt)
    body = (res.text or "").strip()

    print(f"    [{elapsed()}] DONE  worker -> {sub}", flush=True)
    # Return a 1-item list so operator.add appends it onto state["summaries"]
    return {"summarize": [f"### {sub}\n{body}"]}


def synthesize_report(state: ResearchState) -> dict:
    """Fan-in node: waits until ALL parallel workers finish, then aggregates."""
    print(
        f"    [{elapsed()}] Synthesizing {len(state['summaries'])} summaries...",
        flush=True,
    )
    combined = "\n\n".join((state["summaries"]))
    prompt = f"""Combine the research notes below into one cohesive overview
(4 to 5 concise sentences, plain English, no repeated points).

Main Topic: {state['topic']}

Notes:
{combined}
"""
    res = client.models.generate_content(model=MODEL, contents=prompt)
    return {"final_report": (res.text or "").strip()}


# 5. Dynamic Fan-Out Router (returns list[Send] instead of a single node name)
def fan_out_topics(state: ResearchState) -> list[Send]:
    return [Send("research_topic", {"subtopic": sub}) for sub in state["subtopics"]]


# 6. Wire the Map-Reduce StateGraph and compile
builder = StateGraph(ResearchState)

builder.add_node("plan_topics", plan_topics)
builder.add_node("research_topic", research_topic)
builder.add_node("synthesize_report", synthesize_report)

builder.add_edge(START, "plan_topics")
builder.add_conditional_edges("plan_topics", fan_out_topics, ["research_topic"])
# Fan-in: LangGraph waits for all active research_topic workers in that superstep
builder.add_edge("research_topic", "synthesize_report")
builder.add_edge("synthesize_report", END)

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)


# 7. Run and watch the parallel timestamps overlap
if __name__ == "__main__":
    print("=== graph blueprint (mermaid) ===")
    print(graph.get_graph().draw_mermaid())

    config = {"configurable": {"thread_id": "fanout-demo-1"}}
    initial_state: ResearchState = {
        "topic": "deploying a RAG + LangGraph AI app to production",
        "subtopics": [],
        "summaries": [],
        "final_report": "",
    }

    RUN_START = time.perf_counter()
    print(f"\n=== [{elapsed()}] running fan-out / fan-in graph ===")

    for update in graph.stream(initial_state, config=config, stream_mode="updates"):
        for node_name, partial_state in update.items():
            if not partial_state:
                continue
            if node_name == "plan_topics":
                print(
                    f"    [{elapsed()}] [plan_topics] subtopics -> {partial_state['subtopics']}"
                )
            elif node_name == "research_topic":
                preview = partial_state["summaries"][0].splitlines()[0]
                print(f"    [{elapsed()}] [research_topic] merged -> {preview}")
            elif node_name == "synthesize_report":
                print(f"    [{elapsed()}] [synthesize_report] complete.")

    final_state = graph.get_state(config).values

    print("\n=== Worker Notes Collected (via operator.add) ===")
    for note in final_state["summaries"]:
        print(f"\n{note}")

    print(f"\n=== Final Synthesized Report ({elapsed()} total) ===")
    print(final_state["final_report"])
