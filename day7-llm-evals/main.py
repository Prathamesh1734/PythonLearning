import asyncio
from typing import Literal
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

client = genai.Client()

# Keep the model ID in one constant (gemini-3.8-flash works with your Day 1-6 setup;
# gemini-3.5-flash-lite is a faster, lower-cost option for large eval suites)
JUDGE_MODEL = "gemini-3.5-flash-lite"

# 1. Sample eval dataset (simulating outputs from your Day 4/5 RAG chatbot)
EVAL_DATASET = [
    {
        "id": "case_1_clean",
        "context": "Refund Policy: Full refunds are available within 30 days of purchase with a valid receipt.",
        "question": "Can I get a refund after 2 weeks?",
        "ai_answer": "Yes, you can request a full refund within 30 days of purchase as long as you have a valid receipt.",
    },
    {
        "id": "case_2_sneaky_hallucination",
        "context": "Refund Policy: Full refunds are available within 30 days of purchase with a valid receipt.",
        "question": "What does the refund policy include?",
        "ai_answer": "You get a full refund within 30 days with a receipt, plus free return pickup and instant UPI payout.",
    },
    {
        "id": "case_3_policy_violation",
        "context": "Pro Plan Pricing: ₹2,500 per month. Student discount: 20% off.",
        "question": "How much is the Pro plan for students?",
        "ai_answer": "For students, the Pro plan is ₹1,500 per month.",  # Wrong math! (Should be ₹2,000)
    },
]


# 2. Structured rubric schemas (Pydantic enforces consistent judge output)
class ClaimVerdict(BaseModel):
    claim: str = Field(
        description="One atomic, standalone factual claim extracted from the AI answer."
    )
    supported: bool = Field(
        description="True ONLY if directly supported by the context; False if invented or wrong."
    )
    reason: str = Field(
        description="Short explanation quoting or referencing the context."
    )


class FaithfulnessReport(BaseModel):
    claims: list[ClaimVerdict]
    overall_status: Literal["pass", "fail"]


# 3. Layer 1: Fast, zero-cost deterministic guardrails (run before calling any LLM)
def run_deterministic_checks(answer: str) -> list[str]:
    issues = []
    if not answer or len(answer.strip()) < 5:
        issues.append("Answer is empty or too short.")
    banned_phrases = ["as an ai language model", "guaranteed forever"]
    for phrase in banned_phrases:
        if phrase in answer.lower():
            issues.append(f"Contains banned phrase: '{phrase}'")
    return issues


# 4. Layer 2: Async LLM-as-a-Judge evaluator
async def evaluate_case(case: dict) -> dict:
    guardrail_issues = run_deterministic_checks(case["ai_answer"])
    if guardrail_issues:
        return {"id": case["id"], "guardrail_issues": guardrail_issues, "report": None}

    judge_prompt = f"""You are a strict RAG faithfulness auditor.
Break the AI Answer into individual atomic factual claims (one fact per claim).
Verify EACH claim strictly against the Context below.
Do NOT assume outside knowledge. If a claim is not explicitly stated or logically entailed by the Context (including math results), mark supported=false.

Context:
{case['context']}

User Question:
{case['question']}

AI Answer:
{case['ai_answer']}
"""

    response = await client.aio.models.generate_content(
        model=JUDGE_MODEL,
        contents=judge_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=FaithfulnessReport,
            # Note: temperature is omitted because it's deprecated on Gemini 3.6+ / 3.8+ models
        ),
    )

    report = FaithfulnessReport.model_validate_json(response.text)
    return {"id": case["id"], "guardrail_issues": [], "report": report}


async def main():
    results = await asyncio.gather(*[evaluate_case(case) for case in EVAL_DATASET])

    total_claims = 0
    unsupported_claims = 0

    print("=== Day 7 Faithfulness Eval Report ===\n")
    for res in results:
        print(f"[{res['id']}]")
        if res["guardrail_issues"]:
            print(f"  BLOCKED by guardrail: {res['guardrail_issues']}\n")
            continue

        report: FaithfulnessReport = res["report"]
        print(f"  Overall: {report.overall_status.upper()}")
        for c in report.claims:
            tag = "PASS" if c.supported else "FAIL"
            total_claims += 1
            if not c.supported:
                unsupported_claims += 1
            print(f"    [{tag}] {c.claim}")
            print(f"           Reason: {c.reason}")
        print()

    if total_claims:
        hallucination_rate = (unsupported_claims / total_claims) * 100
        print(
            f"Summary: {unsupported_claims}/{total_claims} claims unsupported "
            f"({hallucination_rate:.1f}% per-claim hallucination rate)"
        )


asyncio.run(main())
