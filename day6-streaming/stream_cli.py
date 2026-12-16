import asyncio
from google import genai

client = genai.Client()


async def main():
    prompt = "explain how server sent events work in 4 short bullet points"
    print("AI: ", end="", flush=True)

    stream = await client.aio.models.generate_content_stream(
        model="gemini-3.8-flash", contents=prompt
    )

    async for chunk in stream:
        if chunk.text:
            print(chunk.text, end="", flush=True)
    print()  # Final newline


asyncio.run(main())
