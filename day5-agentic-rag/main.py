import chromadb
from chromadb.utils import embedding_functions
from google import genai
from google.genai import types

# 1. Initialize Gemini client with automatic retries for transient 503/429 spikes
client = genai.Client(
    http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(attempts=4, initial_delay=2.0)
    )
)

# 2. Set up persistent ChromaDB (reads GEMINI_API_KEY from your terminal)
gemini_ef = embedding_functions.GoogleGeminiEmbeddingFunction(
    model_name="gemini-embedding-001"
)
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="company_kb", embedding_function=gemini_ef
)

# Seed sample company policies once if the database is empty
if collection.count() == 0:
    docs = [
        "Refund Policy: Customers can request a full refund within 30 days of purchase.",
        "Student Discount: Verified students receive a 20% discount on any Pro subscription.",
        "Pro Plan Pricing: The Pro subscription costs ₹2,500 per month.",
        "Support Hours: Live chat support is available Monday to Friday, 9 AM to 6 PM IST.",
    ]
    collection.add(documents=docs, ids=[f"doc_{i}" for i in range(len(docs))])


# 3. Define Tools (docstrings + type hints tell Gemini when and how to call them)
def search_docs(query: str) -> str:
    """Search the internal company knowledge base for policies, pricing, and support info.

    Args:
        query: The search query describing what information is needed.
    """
    print(f"[tool executed] search_docs('{query}')")
    results = collection.query(query_texts=[query], n_results=2)
    return "\n".join(results["documents"][0])


def calculate_final_price(base_price: float, discount_percentage: float) -> float:
    """Calculate the final price after applying a percentage discount.

    Args:
        base_price: Original price before discount.
        discount_percent: Discount percentage (e.g., 20 for 20%).
    """
    final = round(base_price * (1 - discount_percentage / 100), 2)
    print(
        f"[tool executed] calculate_final_price({base_price}, {discount_percentage}%) -> {final}"
    )
    return final


# 4. Create a stateful multi-turn chat session with tools enabled
chat = client.chats.create(
    model="gemini-3.5-flash-lite",
    config=types.GenerateContentConfig(
        system_instruction=(
            "You are a helpful support assistant. Use search_docs whenever the user "
            "asks about company policies, pricing, or discounts. Use calculate_final_price "
            "for discount math. For casual greetings, reply directly without calling tools."
        ),
        tools=[search_docs, calculate_final_price],
    ),
)

# 5. Interactive terminal loop
print("agentic RAG chatbot ready! type 'exit' to quit\n")
while True:
    user_input = input("You: ").strip()
    if user_input.lower() in ("exit", "quit"):
        break
    if not user_input:
        continue

    response = chat.send_message(user_input)
    print(f"\nMister Bot: {response.text}\n")
