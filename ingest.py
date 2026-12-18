import os
from config import COLLECTION_NAME, EMBEDDING_MODEL, EMBEDDING_SIZE, QDRANT_URL, QDRANT_API_KEY
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue, MatchAny, PayloadSchemaType
import json



client = QdrantClient(
    url = QDRANT_URL,
    api_key = QDRANT_API_KEY
)

print("Connected to Qdrant Cloud")

COLLECTION_NAME = "constitution_ai"
EMBEDDING_SIZE = 384

if client.collection_exists(COLLECTION_NAME):
    print(f"Deleting existing collection: {COLLECTION_NAME}")

    client.delete_collection(COLLECTION_NAME)

client.create_collection(
    collection_name = COLLECTION_NAME,
    vectors_config = VectorParams(
        size = EMBEDDING_SIZE,
        distance = Distance.COSINE,
    ),
)

print(f"Created Collection: {COLLECTION_NAME}")
print(f"Vector size: {EMBEDDING_SIZE}")
print(f"Distance: COSINE")

client.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="article",
    field_schema = PayloadSchemaType.KEYWORD,
)

with open("constitution_of_india.json", "r", encoding="utf-8") as f:
    documents = json.load(f)

print("Loading Embedding Model...")

model = SentenceTransformer(EMBEDDING_MODEL)

print("Embedding Model Ready!")
texts = [document["description"] for document in documents]

embeddings = model.encode(texts)

print(f"Generated {len(embeddings)} embeddings")
print(f"Embedding size: {len(embeddings[0])}")

#=======================================================

points = []

for i, embedding in enumerate(embeddings):
    
    point = PointStruct(
        id = i + 1,
        vector = embedding.tolist(),
        payload = documents[i]
    )

    points.append(point)

client.upsert(
    collection_name = COLLECTION_NAME,
    points = points
)