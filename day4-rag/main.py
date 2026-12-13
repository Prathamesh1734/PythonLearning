import numpy as np
from google import genai
from dotenv import load_dotenv

client = genai.Client()

# 1. Your private knowledge base (chunks)
documents = [
    "Our refund policy allows full refunds within 30 days of purchase with a receipt.",
    "Standard shipping takes 3 to 5 business days across India.",
    "Support hours are Monday to Friday, 9 AM to 6 PM IST.",
    "Pro plan users get priority email support and 100 GB of cloud storage.",
]


def get_embedding(text: str) -> np.ndarray:
    """Convert text into a numerical vector using Gemini."""
    result = client.models.embed_content(model="gemini-embedding-2", contents=text)
    return np.array(result.embeddings[0].values)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Measure how similar two vectors are (closer to 1.0 = stronger match)."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# 2. INGESTION: Embed all documents once
print("embedding documents...")
doc_embeddings = [get_embedding(doc) for doc in documents]

# 3. RETRIEVAL: Embed the user's question and find the best match
question = "i am a pro user what is my storage limit?"
query_embedding = get_embedding(question)

scores = [cosine_similarity(query_embedding, emb) for emb in doc_embeddings]
best_idx = int(np.argmax(scores))
best_chunk = documents[best_idx]

print(f"\ntop match (score {scores[best_idx]:.3f}):\n{best_chunk}")

# 4. GENERATION: Answer using ONLY the retrieved context
prompt = f"""Answer the user's question using ONLY the context below.
If the context doesn't contain the answer, say "I don't know."

Context: {best_chunk}
Question: {question}
"""
response = client.models.generate_content(
    model="gemini-3.5-flash-lite", contents=prompt
)

print(f"\nfinal answer: \n{response.text}")
