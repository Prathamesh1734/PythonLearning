from typing import Literal
from fastapi import FastAPI, HTTPException
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

app = FastAPI(title="review analyzer API")

# Create one shared client (reads GEMINI_API_KEY from your environment)
client = genai.Client()


# 1. Input schema (validates the incoming POST body)
class ReviewRequest(BaseModel):
    text: str = Field(min_length=3, description="the customerr review to analyze")


# 2. Output schema (enforces LLM JSON + shapes the API response)
class ReviewResponse(BaseModel):
    sentiment: Literal["positive", "neutral", "negative"]
    summary: str = Field(description="one sentence summary of the review")


# 3. Async POST endpoint
@app.post("/analyze", response_model=ReviewResponse)
async def analyze_review(payload: ReviewRequest):
    try:
        response = await client.aio.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=f"analyze this review: {payload.text}",
            config=types.GenerateContentConfig(
                response_mime_type="application/json", response_schema=ReviewResponse
            ),
        )
        return ReviewResponse.model_validate_json(response.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
