from collections.abc import AsyncIterable
from fastapi import FastAPI
from fastapi.sse import EventSourceResponse, ServerSentEvent
from google import genai
from pydantic import BaseModel

app = FastAPI(title="day 6 steaming ai api")
client = genai.Client()


class ChatRequest(BaseModel):
    prompt: str


@app.post("/chat/stream", response_class=EventSourceResponse)
async def stream_chat(payload: ChatRequest) -> AsyncIterable[ServerSentEvent]:
    stream = await client.aio.models.generate_content_stream(
        model="gemini-3.5-flash-lite", contents=payload.prompt
    )

    async for chunk in stream:
        if chunk.text:
            yield ServerSentEvent(data=chunk.text, event="token")

    # Signal to the frontend that generation is complete\
    yield ServerSentEvent(raw_data="[DONE]", event="done")
