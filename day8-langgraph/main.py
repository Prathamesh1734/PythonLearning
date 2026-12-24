from typing import Literal, TypedDict
from google import genai
from google.genai import types
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

# Reuse Day 4/5 retry options for transient 503/429 spikes
client = genai.Client(
    http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(attempts=4, initial_delay=2.0)
    )
)

MODEL = "gemini-3.5-flash-lite"


# 1. Shared Graph State (every node reads this and returns partial updates)
class AssistantState(TypedDict):
    user_input: str
    intent: str
    route_reason: str
    response: str


# 2. Pydantic schema so the classifier outputs strict JSON
class RouteDecision(BaseModel):
    intent: Literal["question", "command"] = Field(
        description=(
            "Use 'question' if the user is asking for information or an explanation. "
            "Use 'command' if the user is requesting an action or change."
        )
    )
    reason: str = Field(description="One short sentence explaining the classification.")


# 3. Nodes (plain Python functions: state -> partial state dict)
def classify_input(state: AssistantState) -> dict:
    """Classify the user's message as a question or an action command."""
    prompt = f"""Classify the following user message:

Message: "{state['user_input']}"
"""
    res = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=RouteDecision
        ),
    )
    decision = RouteDecision.model_validate_json(res.text)
    return {"intent": decision.intent, "route_reason": decision.reason}


def answer_question(state: AssistantState) -> dict:
    """Handle informational questions directly."""
    prompt = f"""Answer this question clearly in 2-3 concise sentences:

Question: {state['user_input']}
"""
    res = client.models.generate_content(model=MODEL, contents=prompt)
    return {"response": res.text or ""}


def confirm_command(state: AssistantState) -> dict:
    """Draft a confirmation prompt before executing an action."""

    prompt = f"""The user wants to run an action: "{state['user_input']}".
Do NOT pretend the action is already done.
Briefly summarize the action you are about to take and ask the user to reply YES to confirm.
"""
    res = client.models.generate_content(model=MODEL, contents=prompt)
    return {"response": res.text or ""}


# 4. Conditional Router (decides the next node; never mutates state)
def route_by_intent(
    state: AssistantState,
) -> Literal["answer_question", "confirm_command"]:
    if state["intent"] == "command":
        return "confirm_command"
    return "answer_question"


# 5. Wire the StateGraph and compile it into an executable app
builder = StateGraph(AssistantState)

builder.add_node("classify", classify_input)
builder.add_node("answer_question", answer_question)
builder.add_node("confirm_command", confirm_command)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify", route_by_intent, ["answer_question", "confirm_command"]
)
builder.add_edge("answer_question", END)
builder.add_edge("confirm_command", END)

graph = builder.compile()  # StateGraph must be compiled before running

# 6. Test both branches and watch each node update live
if __name__ == "__main__":
    test_messages = [
        "Why do we normalize vectors before measuring cosine similarity?",
        "Cancel my Pro subscription and delete my saved PDFs.",
        "how to eat chicken soup and go order me a chicken soup",
    ]
    for msg in test_messages:
        print(f"\n=== User: {msg} ===")
        initial_state: AssistantState = {
            "user_input": msg,
            "intent": "",
            "route_reason": "",
            "response": "",
        }

        final_reply = ""
        for update in graph.stream(initial_state, stream_mode="updates"):
            for node_name, partial_state in update.items():
                print(f"  [{node_name}] updated -> {partial_state}")
                if "response" in partial_state:
                    final_reply = partial_state["response"]

        print(f"\nAI:\n{final_reply}")
