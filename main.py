import os
from config import COLLECTION_NAME, EMBEDDING_MODEL, EMBEDDING_SIZE, QDRANT_URL, QDRANT_API_KEY, GROQ_API_KEY, GROQ_MODEL
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue, MatchAny, PayloadSchemaType
import json

client = QdrantClient(
    url = QDRANT_URL,
    api_key = QDRANT_API_KEY
)

model = SentenceTransformer(EMBEDDING_MODEL)


def search(query, top_k=3):

    # Convert the question into an embedding
    query_vector = model.encode(query).tolist()

    # Search Qdrant for similar vectors
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    ).points

    return results


query = "Can the government take away someone's liberty without a law?"

# ============================================================
# PART 10 — CONNECT TO GROQ
# ============================================================

groq_client = Groq(
    api_key=GROQ_API_KEY
)

# ============================================================
# PART 11 — ASK THE LLM
# ============================================================

def ask_llm(question, context):

    prompt = f"""
Answer the question using only the information provided below.

Context:
{context}

Question:
{question}
Elaborate your answer and explain it like a lawyer. Explain the rights of people to them professionally.

If the answer is not present in the context, say:
"I don't know based on the provided information."
"""

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content


# ============================================================
# PART 12 — COMPLETE RAG PIPELINE
# ============================================================

results = search(query, top_k=3)


# Extract text from the search results
context = "\n\n".join(
    f"Article: {result.payload.get('article', 'N/A')}\n"
    f"Title: {result.payload.get('title', 'N/A')}\n"
    f"Description: {result.payload.get('description', 'N/A')}"
    for result in results
)

answer = ask_llm(query, context)


print("\nFinal Answer:")
print(answer)