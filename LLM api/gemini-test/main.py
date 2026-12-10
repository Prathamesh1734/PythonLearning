# Putting Both Together (Async LLM Call + Pydantic)
import asyncio
from typing import Literal
from google import genai
from google.genai import types
from pydantic import BaseModel, Field


class Review(BaseModel):
    sentiment: Literal["positive", "neutral", "negative"]
    summary: str = Field(description="one sentence summary of the review")


async def analyze_review(aclient, text: str) -> Review:
    response = await aclient.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"analyze this review: {text}",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Review,  # pass the pydantic class directly
        ),
    )
    return Review.model_validate_json(response.text)


async def main():
    reviews = [
        "loved the dark mode",
        "crashes when i export the pdf",
        "website is too slow",
    ]

    # async with closes the HTTP connection cleanly when done
    async with genai.Client().aio as aclient:
        results = await asyncio.gather(*[analyze_review(aclient, r) for r in reviews])
        for res in results:
            print(f"[{res.sentiment}] {res.summary}")


asyncio.run(main())
