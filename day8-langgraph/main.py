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
    question_part: str
    command_part: str
    answer_text: str
    confirmation_prompt: str
    approved: bool
    response: str


# 2. Pydantic schema so the classifier outputs strict JSON with a third 'both' intent + split text fields
class RouteDecision(BaseModel):
    intent: Literal["question", "command", "both"] = Field(
        description=(
            "Use 'question' if the user is asking for information or an explanation. "
            "Use 'command' if the user is requesting an action or change. "
            "Use 'both' if the message contains BOTH an informational question AND an action request."
        )
    )
    reason: str = Field(description="One short sentence explaining the classification.")
    question_part: str = Field(
        description=(
            "The extracted question portion when intent is 'question' or 'both'; "
            "otherwise an empty string."
        )
    )
    command_part: str = Field(
        description=(
            "The extracted action/command portion when intent is 'command' or 'both'; "
            "otherwise an empty string."
        )
    )


# 3. Nodes (plain Python functions: state -> partial state dict)
def classify_input(state: AssistantState) -> dict:
    """Classify the message as question, command, or both, and split the parts."""

    prompt = f"""Classify the following user message into 'question', 'command', or 'both'.
If it contains both, put the question into question_part and the action into command_part.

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
    return {
        "intent": decision.intent,
        "route_reason": decision.reason,
        "question_part": decision.question_part.strip(),
        "command_part": decision.command_part.strip(),
    }


def answer_question(state: AssistantState) -> dict:
    """Answer only the question portion without commenting on any action request."""
    question_to_answer = state["question_part"] or state["user_input"]
    prompt = f"""Answer only this question clearly in 2-3 concise sentences.
Do not execute or comment on any separate action requests.

Question: {question_to_answer}
"""
    res = client.models.generate_content(model=MODEL, contents=prompt)
    answer = res.text or ""
    # Store separately in answer_text so approval_gate cannot overwrite it later
    return {"answer_text": answer, "response": answer}


def draft_confirmation(state: AssistantState) -> dict:
    """Call Gemini ONCE to summarize the requested action before pausing."""
    command_to_run = state["command_part"] or state["user_input"]
    prompt = f"""The user wants to run this action: "{command_to_run}".
Do NOT pretend the action is already done.
Write 1-2 short sentences clearly describing what is about to happen so they can approve or cancel it.
"""
    res = client.models.generate_content(model=MODEL, contents=prompt)
    return {"confirmation_prompt": res.text or f"Confirm action: {command_to_run}"}


def approval_gate(state: AssistantState) -> dict:
    """Pause for human YES/NO. No LLM call here, so resuming restarts cleanly."""
    command_to_run = state["command_part"] or state["user_input"]
    decision = interrupt(
        {
            "question": state["confirmation_prompt"],
            "action": command_to_run,
            "answer_first": state["answer_text"],
        }
    )
    normalized = str(decision).strip().lower()
    if normalized in {"yes", "y"}:
        # Put real side-effect code (API call / DB delete / billing change) here
        action_result = f"[executed] confirmed and processed: {command_to_run}"
        approved = True
    else:
        # Fail-closed default: anything other than YES/Y safely cancels
        action_result = f"[cancelled] no changes made for: {command_to_run}"
        approved = False

    combined = (
        f"{state["answer_text"]}\n\n{action_result}"
        if state["answer_text"]
        else action_result
    )
    return {
        "approved": approved,
        "response": combined,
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
    if state["intent"] in {"question", "both"}:
        return "answer_question"
    return "draft_confirmation"


def route_after_answer(
    state: AssistantState,
) -> Literal["draft_confirmation", "__end__"]:
    if state["intent"] == "both":
        return "draft_confirmation"
    return END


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
builder.add_conditional_edges(
    "answer_question", route_after_answer, ["draft_confirmation", END]
)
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
                if partial_state and "response" in partial_state:
                    final_reply = partial_state["response"]

        if interrupt_payload is None:
            break  # graph reached end cleanly

        if interrupt_payload.get("answer_first"):
            print(f"\nAI (answer_first):\n{interrupt_payload['answer_first']}")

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
            "question_part": "",
            "command_part": "",
            "answer_text": "",
            "confirmation_prompt": "",
            "approved": False,
            "response": "",
        }

        # Distinct thread_id per run so InMemorySaver keeps checkpoints isolated
        reply = run_with_approval(initial_state, thread_id=f"demo-{i}")
        print(f"\nAI:\n{reply}")
