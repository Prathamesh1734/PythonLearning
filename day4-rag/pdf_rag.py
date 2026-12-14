import os
import chromadb
from chromadb.utils import embedding_functions
from google import genai
from pypdf import PdfReader

client = genai.Client()


# 1. Extract text from a real PDF
def load_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


# 2. Split text into overlapping chunks
def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# 3. Set up persistent ChromaDB with Gemini embeddings
gemini_ef = embedding_functions.GoogleGeminiEmbeddingFunction(
    model_name="gemini-embedding-001"
)

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="pdf_docs", embedding_function=gemini_ef
)

# 4. INGESTION: Only embed the PDF if the collection is empty
if collection.count() == 0:
    print("reading and indexing sample.pdf...")
    raw_text = load_pdf("sample.pdf")
    chunks = chunk_text(raw_text)

    if not chunks:
        raise ValueError(
            "no text extracted from sample.pdf. It may be a scanned/image-only PDF."
        )

    collection.add(documents=chunks, ids=[f"chunk_{i}" for i in range(len(chunks))])
    print(f"stored {len(chunks)} chunks in ./chroma_db")
else:
    print(f"loaded existing database with {collection.count()} chunks")

# 5. RETRIEVAL: Query ChromaDB for the top 3 matching chunks
question = input("\nask a question about sample.pdf: ")

results = collection.query(query_texts=[question], n_results=3)

retrieved_chunks = results["documents"][0]
context = "\n\n---\n\n".join(retrieved_chunks)

# 6. GENERATION: Ground Gemini's answer in the retrieved chunks
prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}
"""

response = client.models.generate_content(
    model="gemini-3.5-flash-lite", contents=prompt
)

print(f"\nanswer:\n{response.text}")
