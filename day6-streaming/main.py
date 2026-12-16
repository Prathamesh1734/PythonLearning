import asyncio
from collections.abc import AsyncIterable
from fastapi import FastAPI, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from google import genai
from pydantic import BaseModel

app = FastAPI(title="day 6 steaming ai api")
client = genai.Client()


class ChatRequest(BaseModel):
    prompt: str


@app.post("/chat/stream", response_class=EventSourceResponse)
async def stream_chat(
    payload: ChatRequest, request: Request
) -> AsyncIterable[ServerSentEvent]:
    stream = await client.aio.models.generate_content_stream(
        model="gemini-3.5-flash-lite", contents=payload.prompt
    )

    try:
        async for chunk in stream:
            if await request.is_disconnected():
                break
            if chunk.text:
                yield ServerSentEvent(data=chunk.text, event="token")

        # Signal to the frontend that generation is complete\
        yield ServerSentEvent(raw_data="[DONE]", event="done")

    except asyncio.CancelledError:
        # Triggered automatically when the browser tab closes or fetch aborts
        print("[disconnect] client closed the connection mid-stream")
        raise  # Re-raise so FastAPI finishes tearing down the request cleanly

    finally:
        # Always close the async generator & underlying HTTP stream to Gemini
        await stream.aclose()
        print("[cleanup] upstream gemini stream closed")
