# JAVASCRIPT CODE
# import { z } from "zod";

# const ReviewSchema = z.object({
#   sentiment: z.enum(["positive", "neutral", "negative"]),
#   score: z.number().min(1).max(10).describe("Rating from 1 to 10"),
#   tags: z.array(z.string()),
# });

# // Validate raw JSON from an LLM
# const parsed = ReviewSchema.parse(JSON.parse(rawText));

# PYTHON CODE
from typing import Literal
from pydantic import BaseModel, Field


class Review(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    score: int = Field(ge=1, le=10, description="rating from 1 to 10")
    tags: list[str]


raw_text = "example"
# Validate raw JSON string directly from an LLM
parsed = Review.model_validate_json(raw_text)
print(parsed.sentiment)  # Dot notation works on Pydantic objects!
