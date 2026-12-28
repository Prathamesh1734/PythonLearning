import operator
from typing import Annotated, Literal, TypedDict
from google import genai
from google.genai import types
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

client = genai.Client(
    http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(attempts=4, initial_delay=2.0)
    )
)

MODEL = "gemini-3.5-flash-lite"


# 1. Shared Graph State (every key returned by any node must be declared here)
class WriterState(TypedDict):
    topic: str
    draft: str
    feedback: str
    passed: bool
    attempt: int
    max_attempts: int
    # Reducer: appends each node's list onto the previous list instead of overwriting
    history: Annotated[list[str], operator.add]


# 2. Pydantic schema for the evaluator (Day 7 LLM-as-a-Judge pattern)
class EvaluationResult(BaseModel):
    passed: bool = Field(
        description="True ONLY if ALL listed qualitative criteria are clearly met; otherwise False."
    )
    feedback: str = Field(
        description=(
            "Specific, actionable instructions explaining what to fix if passed is False; "
            "one short sentence of confirmation if passed is True."
        )
    )


# 3. Nodes
def generate_draft(state: WriterState) -> dict:
    """Write Attempt 1, or revise the previous draft using evaluator feedback."""
    next_attempt = state["attempt"] + 1

    if not state["feedback"]:
        # Intentionally minimal on Attempt 1 so you can see the evaluator catch missing rules
        prompt = (
            f"Explain this topic briefly for a developer:\n\nTopic: {state['topic']}"
        )
    else:
        prompt = f"""Revise the draft below to fix EVERY issue listed in the feedback.
Output ONLY the revised explanation.

Topic: {state['topic']}

Previous Draft:
{state['draft']}

Feedback to Fix:
{state['feedback']}
"""

    res = client.models.generate_content(model=MODEL, contents=prompt)
    draft = (res.text or "").strip()

    return {
        "draft": draft,
        "attempt": next_attempt,
        "history": [f"attempt {next_attempt} generated ({len(draft.split())} words)"],
    }


def evaluate_draft(state: WriterState) -> dict:
    """Layer 1: free deterministic Python checks. Layer 2: Pydantic LLM judge."""
    draft = state["draft"]
    word_count = len(draft.split())
    issues: list[str] = []

    # Layer 1: Deterministic rules (fast, zero LLM cost)
    if word_count > 65:
        issues.append(f"Too long ({word_count} words). Trim to 65 words or fewer.")
    if not any(line.strip().startswith("TL;DR") for line in draft.splitlines()):
        issues.append("Must include a final line starting with 'TL;DR:'.")

    # Layer 2: Qualitative LLM-as-a-Judge check (bundled in the same pass)
    judge_prompt = f"""Audit this draft strictly against ALL three criteria:
1. Explains the topic accurately for a beginner JavaScript developer.
2. Uses at least one concrete JavaScript or web-dev analogy (e.g., array, JSON, SQL LIKE, .includes()).
3. Plain, approachable English with no unexplained AI buzzwords.

Draft:
{draft}
"""
    res = client.models.generate_content(
        model=MODEL,
        contents=judge_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=EvaluationResult
        ),
    )
    verdict = EvaluationResult.model_validate_json(res.text)

    if not verdict.passed:
        issues.append(verdict.feedback)

    passed = len(issues) == 0
    feedback = "all criteria met!" if passed else " ".join(issues)
    status = "PASSED" if passed else "REJECTED"

    return {
        "passed": passed,
        "feedback": feedback,
        "history": [f"attempt {state["attempt"]} {state}: {feedback}"],
    }


# 4. Conditional Router (decides: loop back to 'generate' or exit at END)
def route_after_eval(state: WriterState) -> Literal["generate", "__end__"]:
    if state["passed"]:
        return END
    if state["attempt"] >= state["max_attempts"]:
        print(
            f"    [Guard] Reached max_attempts ({state['max_attempts']}). Exiting loop."
        )
        return END
    return "generate"


# 5. Wire the cyclic StateGraph and compile
builder = StateGraph(WriterState)

builder.add_node("generate", generate_draft)
builder.add_node("evaluate", evaluate_draft)

builder.add_edge(START, "generate")
builder.add_edge("generate", "evaluate")
builder.add_conditional_edges("evaluate", route_after_eval, ["generate", END])

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

# 6. Run the loop and inspect the full accumulated history
if __name__ == "__main__":
    print("=== graph blueprint (mermaid) ===")
    print(graph.get_graph().draw_mermaid())

    config = {
        "configurable": {"thread_id": "loop-demo-1"},
        "recursion_limit": 10,  # Hard safety cap (default is 25 supersteps)
    }

    initial_state: WriterState = {
        "topic": "How embeddings and RAG differ from keyword search",
        "draft": "",
        "feedback": "",
        "passed": False,
        "attempt": 0,
        "max_attempts": 3,
        "history": [],
    }

    print("\n=== Running Evaluator-Optimizer Loop ===")
    for update in graph.stream(initial_state, config=config, stream_mode="updates"):
        for node_name, partial_state in update.items():
            if not partial_state:
                continue
            print(f"    [{node_name}] -> {partial_state}")

    final_state = graph.get_state(config).values

    print("\n=== Accumulated History (via operator.add reducer) ===")
    for entry in final_state["history"]:
        print(f"    - {entry}")

    print(
        f"\n=== Final Output (Attempt {final_state['attempt']} | Passed: {final_state['passed']}) ==="
    )
    print(final_state["draft"])
