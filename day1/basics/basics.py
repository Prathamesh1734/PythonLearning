# scores = [0.2, 0.85, 0.91, 0.4]
# high_scores = [s * 100 for s in scores if s > 0.5]


# config = {"model": "gemini-2.5-flash", "temperature": 0.7}
# model = config["model"]
# temp = config.get("temperature", 0)
# update = {**config, "max_tokens": 500}

# print(config, model, temp, update)


# def write_this(name:str,age:int,year:int = 1999) -> str:
#     return f"hi my name is {name}, my age is {age}, and i born in {year}"

# print(write_this("goku","500"))


# with open("context.txt", "r") as f:
#     content = f.read()


# 1. Filtering RAG Search Results
# results = [
#     {"text": "python is great for ai", "score": 0.92},
#     {"text": "cats like boxes", "score": 0.15},
#     {"text": "fastapi is fast", "score": 0.81},
# ]

# top_text = [r["text"] for r in results if r["score"] > 0.7]

# 2. Building an LLM Request Payload
# base_config = {"model": "gemini-2.5-flash", "temperature": 0.7}


# def build_payload(user_prompt: str, temp: float = 0.2, max_tokens: int = 300) -> dict:
#     return {
#         **base_config,
#         "temperature": temp,
#         "max_tokens": max_tokens,
#         "prompt": f"answer concisely: {user_prompt}",
#     }


# 3. Safe Fallbacks & Chunk Slicing
# response = {"usage": {"total_tokens": 500}}
# chunks = ["intro", "body 1", "body 2", "conclusion"]

# prompt_tokens = response.get("usage", {}).get("prompt_tokens", 0)
# preview = chunks[:2]
# last_chunk = chunks[-1]
