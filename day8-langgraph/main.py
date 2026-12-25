from typing import Literal, TypedDict
from google import genai
from google.genai import types
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver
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
    confirmation_prompt: str
    approved: bool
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


def draft_confirmation(state: AssistantState) -> dict:
    """Call Gemini ONCE to summarize the requested action before pausing."""
    prompt = f"""The user wants to run an action: "{state['user_input']}".
Do NOT pretend the action is already done.
Write 1-2 short sentences clearly describing what is about to happen so they can approve or cancel it.
"""
    res = client.models.generate_content(model=MODEL, contents=prompt)
    return {"confirmation_prompt": res.text or f"Confirm action: {state['user_input']}"}


def approval_gate(state: AssistantState) -> dict:
    """Pause for human YES/NO. No LLM call here, so resuming restarts cleanly."""
    decision = interrupt(
        {
            "question": state["confirmation_prompt"],
            "action": state["user_input"],
        }
    )
    normalized = str(decision).strip().lower()
    if normalized in {"yes", "y"}:
        # Put real side-effect code (API call / DB delete / billing change) here
        return {
            "approved": True,
            "response": f"[executed] confirmed and processed: {state['user_input']}",
        }
    # Fail-closed default: anything other than YES/Y safely cancels
    return {
        "approved": False,
        "response": f"[cancelled] no changes made for: {state['user_input']}",
    }


# def confirm_command(state: AssistantState) -> dict:
#     """Draft a confirmation prompt before executing an action."""

#     prompt = f"""The user wants to run an action: "{state['user_input']}".
# Do NOT pretend the action is already done.
# Briefly summarize the action you are about to take and ask the user to reply YES to confirm.
# """
#     res = client.models.generate_content(model=MODEL, contents=prompt)
#     return {"response": res.text or ""}


# 4. Conditional Router (decides the next node; never mutates state)
def route_by_intent(
    state: AssistantState,
) -> Literal["answer_question", "draft_confirmation"]:
    if state["intent"] == "command":
        return "draft_confirmation"
    return "answer_question"


# 5. Wire the StateGraph and compile it into an executable app
builder = StateGraph(AssistantState)

builder.add_node("classify", classify_input)
builder.add_node("answer_question", answer_question)
builder.add_node("draft_confirmation", draft_confirmation)
builder.add_node("approval_gate", approval_gate)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify", route_by_intent, ["answer_question", "draft_confirmation"]
)
builder.add_edge("answer_question", END)
builder.add_edge("draft_confirmation", "approval_gate")
builder.add_edge("approval_gate", END)

checkpointer = InMemorySaver()
graph = builder.compile(
    checkpointer=checkpointer
)  # StateGraph must be compiled before running


# 7. Helper loop that catches interrupts, prompts in terminal, and resumes
def run_with_approval(initial_input: AssistantState, thread_id: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}
    current_input: AssistantState | Command = initial_input
    final_reply = ""

    while True:
        interrupt_payload = None

        for update in graph.stream(current_input, config=config, stream_mode="updates"):
            if "__interrupt__" in update:
                # "__interrupt__" holds a tuple of Interrupt objects
                interrupt_payload = update["__interrupt__"][0].value
                print(f"    [PAUSED at checkpoint] | thread_id={thread_id}")
                continue

            for node_name, partial_state in update.items():
                print(f"    [{node_name}] updated -> {partial_state}")
                if "response" in partial_state:
                    final_reply = partial_state["response"]

        if interrupt_payload is None:
            break  # graph reached end cleanly

        print(f"\nAI (awaiting approval):\n{interrupt_payload["question"]}")
        user_decision = input("\nApprove this action? (YES/NO): ").strip()
        current_input = Command(resume=user_decision)

    return final_reply


# 6. Test both branches and watch each node update live
if __name__ == "__main__":
    test_messages = [
        "Why do we normalize vectors before measuring cosine similarity?",
        "Cancel my Pro subscription and delete my saved PDFs.",
        "how to eat chicken soup and go order me a chicken soup",
    ]
    for i, msg in enumerate(test_messages, start=1):
        print(f"\n=== User: {msg} ===")
        initial_state: AssistantState = {
            "user_input": msg,
            "intent": "",
            "route_reason": "",
            "confirmation_prompt": "",
            "approved": False,
            "response": "",
        }

        # Distinct thread_id per run so InMemorySaver keeps checkpoints isolated
        reply = run_with_approval(initial_state, thread_id=f"demo-{i}")
        print(f"\nAI:\n{reply}")
