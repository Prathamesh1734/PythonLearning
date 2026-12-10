import asyncio


def call_llm(t: str):
    return t


async def analyze_all(reviews: list[str]):
    # List comprehension creates a list of async tasks
    tasks = [call_llm(text) for text in reviews]
    results = await asyncio.gather(*tasks)  # * unpacks the list (like ...tasks)
    return results


# Explicitly boot the event loop
asyncio.run(analyze_all(["good job", "too slow"]))
